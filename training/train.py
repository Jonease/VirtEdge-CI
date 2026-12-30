"""训练 + INT8 量化 + 跨负载/跨轴承与加噪压力评估 + 固件产物导出。

评估协议（严格无泄漏、100% 无监督）：
  - CWRU（默认仓库固件与 CI 目标）：
      * 先按时间顺序严格切分 0/1/2 hp 正常信号：前 75% 训练 / 75–88% 早停验证 / 后 12% 同域测试；
      * 加噪参考基线 ref_rms 仅基于训练段 [0:75%] 计算（修复原版本用整段计算的泄漏）；
      * 3 折 Leave-One-Load-Out (LOLO) 阈值标定仅使用 [0:88%]（每折训练用另两负载 [0:75%]、
        早停用另两负载 [75%:88%]、留出打分用留出负载 [0:88%]），绝不触碰后 12% 同域测试段与 3 hp；
      * 3 hp 正常（100.mat）与全部 9 类 3 hp 故障完全留出作未见工况测试。
  - UORED-VAFCLS / XJTU-SY（扩展多数据集导出，用于跨轴承虚拟 HIL 实测）：
      * 严格按独立轴承整只划分（训练轴承 / 验证轴承 / 留出测试轴承两两零交集）；
      * 4 折 Leave-One-Bearing-Out (LOBO) 标定无监督 INT8 阈值；
      * 支持 --out-art / --out-fw 导出到独立目录，避免无正式许可证数据集波形误入库。

用法：
    python training/train.py --data ~/data/cwru [--download]
    python training/train.py --dataset uored --data ~/data/uored --out-art /tmp/hil_uored/art --out-fw /tmp/hil_uored/fw
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

_TRAINING_DIR = pathlib.Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import baselines as B  # noqa: E402
import cwru  # noqa: E402
import features as F  # noqa: E402
import metrics_util as M  # noqa: E402
import threshold as TH  # noqa: E402
from datasets import base as ds_base, cwru_ds, uored as uored_ds, xjtu as xjtu_ds  # noqa: E402

ROOT = _TRAINING_DIR.parent
DEFAULT_ART = ROOT / "training" / "artifacts"
DEFAULT_FW_MODEL = ROOT / "firmware" / "model"

SEED = 20261225
Z_CLAMP = B.Z_CLAMP
THRESHOLD_QUANTILE = 0.99
TRAIN_LOADS = cwru_ds.TRAIN_LOADS
TEST_LOAD = cwru_ds.TEST_LOAD
AUG_SNRS = (15, 10, 5)
AUG_GAIN_JITTER = 0.12
EVAL_SNRS: tuple[int | None, ...] = (None, 15, 10, 5, 0, -3, -6, -9)
LUT_SNRS_CWRU: tuple[int | None, ...] = (None, 10, 5, 0, -3, -6)
LUT_SNRS_CROSS_BEARING: tuple[int | None, ...] = (None, 10, 5, 0)

# 嵌入虚拟 MCU 的多场景测试套件：5 场景 × 60 条（正常 30 + 故障 30）= 300 条
MCU_SCENARIOS = [
    {"id": 0, "name": "in_domain_clean",        "domain": "0-2hp", "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
    {"id": 1, "name": "cross_load_3hp_clean",   "domain": "3hp",   "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
    {"id": 2, "name": "cross_load_3hp_snr5db",  "domain": "3hp",   "snr_db": 5,    "min_f1": 0.90, "min_auc": 0.95},
    {"id": 3, "name": "cross_load_3hp_snr0db",  "domain": "3hp",   "snr_db": 0,    "min_f1": 0.85, "min_auc": 0.95},
    {"id": 4, "name": "cross_load_3hp_snr-3db", "domain": "3hp",   "snr_db": -3,   "min_f1": None, "min_auc": 0.95},
]
N_PER_CLASS_PER_SCENARIO = 30

# 复用 baselines 中的量化/推理核心以保持全局唯一事实源
build_model = B.build_ae
quantize = B.quantize_ae
Int8Runner = B.Int8Runner
float_scores = B.ae_float_scores
compute_metrics = M.compute_metrics


# ----------------------------------------------------------------------------- 噪声增强与特征提取
def apply_env(
    w_f: np.ndarray,
    ref_rms: float,
    snr_db: int | None,
    rng: np.random.Generator | None = None,
    gain_jitter: float = 0.0,
    adc_range: float = 16.0,
) -> np.ndarray:
    """在浮点振动窗口上施加幅值扰动与固定底噪（以训练正常基线 RMS 为参考），再模拟 ADC 量化到 int16。"""
    w = w_f.copy()
    if gain_jitter > 0.0:
        assert rng is not None
        g = rng.uniform(1.0 - gain_jitter, 1.0 + gain_jitter, size=(len(w), 1)).astype(np.float32)
        w = w * g
    if snr_db is not None:
        assert rng is not None
        sigma = ref_rms * (10.0 ** (-snr_db / 20.0))
        w = w + rng.normal(0.0, sigma, size=w.shape).astype(np.float32)
    return F.to_int16(w, adc_range=adc_range)


def featurize_int16(w_q: np.ndarray) -> np.ndarray:
    return np.stack([F.extract(x) for x in w_q]).astype(np.float32)


def make_augmented_features(
    w_f: np.ndarray,
    ref_rms: float,
    rng: np.random.Generator,
    *,
    aug_snrs: tuple[int, ...] = AUG_SNRS,
    gain_jitter: float = AUG_GAIN_JITTER,
    adc_range: float = 16.0,
) -> np.ndarray:
    """仅用于正常训练/验证窗口：干净 + 轻度幅值扰动 + 多档环境噪声。"""
    parts = [featurize_int16(apply_env(w_f, ref_rms, None, adc_range=adc_range))]
    if gain_jitter > 0.0:
        parts.append(featurize_int16(apply_env(w_f, ref_rms, None, rng, gain_jitter, adc_range=adc_range)))
    for snr in aug_snrs:
        parts.append(featurize_int16(apply_env(w_f, ref_rms, snr, rng, gain_jitter, adc_range=adc_range)))
    return np.concatenate(parts)


# ----------------------------------------------------------------------------- 无泄漏 LOLO 阈值标定（CWRU）
def calibrate_lolo_thresholds(
    norm_train: dict[int, np.ndarray],
    norm_val: dict[int, np.ndarray],
    epochs: int,
    *,
    adc_range: float = 16.0,
    lut_snrs: tuple[int | None, ...] = LUT_SNRS_CWRU,
) -> tuple[float, float, dict, TH.ThresholdConfig]:
    """严格无泄漏 3 折 LOLO 交叉验证（绝不触碰后 12% 同域测试段与 3 hp）：

    每折留出负载 hold ∈ {0, 1, 2}：
      - 仅用其余两负载的 [0:75%] 计算该折 ref_rms_fold、归一化统计量、代表集并训练；
      - 用其余两负载的 [75%:88%] 做该折早停验证；
      - 在留出负载 hold 的 [0:88%]（训练+验证段，严格排除 [88%:100%] 同域测试段）上打分，
        同时按 lut_snrs 分档记录无监督估计 SNR 与跨负载 q99，用于构建片上 SNR LUT。
    """
    rng = np.random.default_rng(SEED + 101)
    int8_all, float_all = [], []
    bin_scores: dict[int | None, list[np.ndarray]] = {s: [] for s in lut_snrs}
    bin_est_snrs: dict[int | None, list[float]] = {s: [] for s in lut_snrs}
    folds = {}
    lolo_epochs = min(epochs, 120)

    ref_rms_global = float(
        np.mean([np.sqrt(np.mean(norm_train[l].astype(np.float64) ** 2)) for l in TRAIN_LOADS])
    )
    ref_floor_global = TH.ref_noise_band_log10(ref_rms_global, adc_range)

    for hold in TRAIN_LOADS:
        other_loads = [l for l in TRAIN_LOADS if l != hold]
        ref_rms_fold = float(
            np.mean([np.sqrt(np.mean(norm_train[l].astype(np.float64) ** 2)) for l in other_loads])
        )
        ref_floor_fold = TH.ref_noise_band_log10(ref_rms_fold, adc_range)
        tr_w = np.concatenate([F.windows(norm_train[l], 256) for l in other_loads])
        va_w = np.concatenate([F.windows(norm_val[l], 512) for l in other_loads])
        # 留出折仅用 [0:75%] 与 [75%:88%]（分别开窗，避免拼接边界），绝不使用 [88%:100%]
        ho_w = np.concatenate([F.windows(norm_train[hold], 512), F.windows(norm_val[hold], 512)])

        X_tr = make_augmented_features(tr_w, ref_rms_fold, rng, adc_range=adc_range)
        X_va = make_augmented_features(va_w, ref_rms_fold, rng, adc_range=adc_range)
        mu_f = X_tr.mean(axis=0).astype(np.float32)
        inv_f = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
        Z_tr = ((X_tr - mu_f) * inv_f).astype(np.float32)
        Z_va = ((X_va - mu_f) * inv_f).astype(np.float32)

        X_ho = np.concatenate(
            [featurize_int16(apply_env(ho_w, ref_rms_fold, None, adc_range=adc_range))]
            + [featurize_int16(apply_env(ho_w, ref_rms_fold, snr, rng, adc_range=adc_range)) for snr in AUG_SNRS]
        )
        Z_ho = ((X_ho - mu_f) * inv_f).astype(np.float32)

        m = build_model()
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        m.fit(
            Z_tr, Z_tr,
            validation_data=(Z_va, Z_va),
            epochs=lolo_epochs, batch_size=64, verbose=0, shuffle=True,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
        )

        runner_f = Int8Runner(quantize(m, Z_tr))
        sc_f = float_scores(m, Z_ho)
        sc_q = runner_f.scores(Z_ho)
        float_all.append(sc_f)
        int8_all.append(sc_q)

        # 按 SNR 档位分别统计无泄漏留出折分数与片上无监督估算 SNR
        for s in lut_snrs:
            X_s = featurize_int16(apply_env(ho_w, ref_rms_fold, s, rng, adc_range=adc_range))
            Z_s = ((X_s - mu_f) * inv_f).astype(np.float32)
            bin_scores[s].append(runner_f.scores(Z_s))
            bin_est_snrs[s].extend(TH.estimate_snr_db(feat, ref_floor_fold) for feat in X_s)

        folds[f"hold_{hold}hp"] = {
            "ref_rms_fold_g": ref_rms_fold,
            "n_hold_windows": int(len(ho_w)),
            "int8_p50": float(np.median(sc_q)),
            "int8_p95": float(np.quantile(sc_q, 0.95)),
            "int8_p99": float(np.quantile(sc_q, 0.99)),
        }
        print(f"LOLO hold={hold}hp (leak-free [:88%]): int8 p50={folds[f'hold_{hold}hp']['int8_p50']:.3f} "
              f"p99={folds[f'hold_{hold}hp']['int8_p99']:.3f}")

    thr_int8 = float(np.quantile(np.concatenate(int8_all), THRESHOLD_QUANTILE))
    thr_float = float(np.quantile(np.concatenate(float_all), THRESHOLD_QUANTILE))
    bin_thrs = [float(np.quantile(np.concatenate(bin_scores[s]), THRESHOLD_QUANTILE)) for s in lut_snrs]
    thr_cfg = TH.build_snr_lut_from_calibration(
        lut_snrs,
        [bin_est_snrs[s] for s in lut_snrs],
        bin_thrs,
        thr_int8,
        ref_floor_global,
    )
    print(f"LOLO q{int(THRESHOLD_QUANTILE*100)} thresholds -> int8={thr_int8:.4f}, float={thr_float:.4f}")
    print("LOLO SNR LUT ->", [(lbl, round(mdb, 2), round(t, 4))
                              for lbl, mdb, t in zip(thr_cfg.lut_labels, thr_cfg.lut_min_db, thr_cfg.lut_thr)])
    return thr_int8, thr_float, {
        "method": "leave_one_load_out_leak_free",
        "excludes_in_domain_test_tail": True,
        "folds": folds,
        "threshold_int8": thr_int8,
        "threshold_float": thr_float,
        "snr_lut": thr_cfg.to_dict(),
    }, thr_cfg


def stratified_fault_indices(meta: list[tuple], n_total: int, rng: np.random.Generator) -> np.ndarray:
    """按故障类型（IR/B/OR × 7/14/21）分层抽样，保证 9 类故障均衡覆盖。"""
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, (_, cls, dia, _) in enumerate(meta):
        groups.setdefault((cls, dia), []).append(idx)
    keys = sorted(groups.keys())
    base_n, rem = divmod(n_total, len(keys))
    picked = []
    for k_i, k in enumerate(keys):
        take = base_n + (1 if k_i < rem else 0)
        pool = groups[k]
        picked.extend(rng.choice(pool, size=min(take, len(pool)), replace=False).tolist())
    return np.sort(np.array(picked, dtype=int))


# ----------------------------------------------------------------------------- 导出 C 代码
def c_array(data, per_line: int = 16, fmt: str = "{}") -> str:
    items = [fmt.format(v) for v in data]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "  " + ",\n  ".join(lines)


def f32(v) -> str:
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def export_c(
    fw_model_dir: pathlib.Path,
    tflite: bytes,
    mu,
    inv_sigma,
    runner: Int8Runner,
    thr: float,
    vecs: np.ndarray,
    labels: np.ndarray,
    scenarios: np.ndarray,
    n_scenarios: int,
    thr_cfg: TH.ThresholdConfig | None = None,
):
    fw_model_dir.mkdir(parents=True, exist_ok=True)
    hdr = "/* 由 training/train.py 自动生成，请勿手改。 */\n"
    (fw_model_dir / "model_data.h").write_text(
        hdr + "#pragma once\n\nextern const unsigned char g_model_data[];\nextern const unsigned int g_model_data_len;\n")
    (fw_model_dir / "model_data.cc").write_text(
        hdr + '#include "model_data.h"\n\n'
        f"alignas(16) const unsigned char g_model_data[] = {{\n{c_array(tflite, 16, '0x{:02x}')}\n}};\n"
        f"const unsigned int g_model_data_len = {len(tflite)};\n")

    lut_block = ""
    if thr_cfg is not None and thr_cfg.lut_thr:
        lut_n = len(thr_cfg.lut_thr)
        lut_block = (
            "\n/* 无监督频谱底噪 SNR 分档阈值查找表（由无泄漏跨折健康窗自动标定） */\n"
            f"#define VE_REF_NOISE_BAND_LOG10 {f32(thr_cfg.ref_noise_band_log10)}\n"
            f"#define VE_SNR_LUT_N {lut_n}\n"
            f"static const float VE_SNR_LUT_MIN_DB[VE_SNR_LUT_N] = {{\n"
            f"{c_array([f32(v) for v in thr_cfg.lut_min_db], 6)}\n}};\n"
            f"static const float VE_SNR_LUT_THR[VE_SNR_LUT_N] = {{\n"
            f"{c_array([f32(v) for v in thr_cfg.lut_thr], 6)}\n}};\n"
        )

    (fw_model_dir / "model_config.h").write_text(
        hdr + "#pragma once\n\n"
        f"#define VE_N_FEATURES {F.N_FEATURES}\n"
        f"#define VE_INPUT_SCALE {f32(runner.in_scale)}\n#define VE_INPUT_ZP {runner.in_zp}\n"
        f"#define VE_OUTPUT_SCALE {f32(runner.out_scale)}\n#define VE_OUTPUT_ZP {runner.out_zp}\n"
        f"#define VE_THRESHOLD {f32(thr)}\n#define VE_Z_CLAMP {f32(Z_CLAMP)}\n\n"
        f"static const float VE_FEAT_MEAN[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in mu], 6)}\n}};\n"
        f"static const float VE_FEAT_INV_STD[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in inv_sigma], 6)}\n}};\n"
        + lut_block)

    (fw_model_dir / "test_vectors.h").write_text(
        hdr + "#pragma once\n#include <stdint.h>\n\n"
        f"#define VE_N_TEST_VECTORS {len(vecs)}\n#define VE_WINDOW {F.N}\n"
        f"#define VE_N_SCENARIOS {n_scenarios}\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW];\n"
        "extern const uint8_t g_test_labels[VE_N_TEST_VECTORS];\n"
        "extern const uint8_t g_test_scenarios[VE_N_TEST_VECTORS];\n"
        "#ifdef __cplusplus\n}\n#endif\n")
    rows = ",\n".join("  {" + ",".join(str(int(v)) for v in w) + "}" for w in vecs)
    (fw_model_dir / "test_vectors.c").write_text(
        hdr + '#include "test_vectors.h"\n\n'
        f"const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW] = {{\n{rows}\n}};\n"
        f"const uint8_t g_test_labels[VE_N_TEST_VECTORS] = {{\n{c_array(labels, 32)}\n}};\n"
        f"const uint8_t g_test_scenarios[VE_N_TEST_VECTORS] = {{\n{c_array(scenarios, 32)}\n}};\n")


def _metrics_from_preds(y: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict:
    base = compute_metrics(y, scores, float(np.median(scores)))
    tp = int((preds & (y == 1)).sum())
    fp = int((preds & (y == 0)).sum())
    tn = int((~preds & (y == 0)).sum())
    fn = int((~preds & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    base.update({"f1": f1, "precision": prec, "recall": rec, "fpr": fpr})
    return base


# ----------------------------------------------------------------------------- CWRU 完整流程
def run_cwru(data_dir: pathlib.Path, art_dir: pathlib.Path, fw_dir: pathlib.Path, epochs: int, download: bool) -> None:
    splits = cwru_ds.load_leak_free_splits(data_dir, download=download)
    norm_train = splits["norm_train"]
    norm_val = splits["norm_val"]
    norm_id_test = splits["norm_id_test"]
    norm_cl_test = splits["norm_cl_test"]
    ref_rms = splits["ref_rms"]

    id_faults_l, id_meta = [], []
    for sig, meta in splits["id_fault_sigs"]:
        w = F.windows(sig, 1024)
        id_faults_l.append(w)
        id_meta.extend([meta] * len(w))
    id_faults = np.concatenate(id_faults_l)

    cl_faults_l, cl_meta = [], []
    for sig, meta in splits["cl_fault_sigs"]:
        w = F.windows(sig, 1024)
        cl_faults_l.append(w)
        cl_meta.extend([meta] * len(w))
    cl_faults = np.concatenate(cl_faults_l)

    print(
        f"[cwru] max |signal|={splits['adc_audit']['max_abs']:.2f} g (ADC ±16 g), "
        f"ref_normal_rms(0-2hp train[:75%])={ref_rms:.4f} g"
    )

    # 1. 严格无泄漏 LOLO 阈值与 SNR LUT 标定（仅用 0/1/2 hp [0:88%]，绝不触碰 [88%:100%] 同域测试与 3 hp）
    thr_int8, thr_float, lolo_info, thr_cfg = calibrate_lolo_thresholds(norm_train, norm_val, epochs)

    # 2. 最终模型：训练用 [0:75%]，早停用 [75%:88%]，同域测试用 [88%:100%]，3 hp 完整留出
    tr_n = np.concatenate([F.windows(norm_train[l], 256) for l in TRAIN_LOADS])
    va_n = np.concatenate([F.windows(norm_val[l], 512) for l in TRAIN_LOADS])
    id_n = np.concatenate([F.windows(norm_id_test[l], 512) for l in TRAIN_LOADS])
    cl_n = F.windows(norm_cl_test, 512)

    rng = np.random.default_rng(SEED)
    X_tr = make_augmented_features(tr_n, ref_rms, rng)
    X_va = make_augmented_features(va_n, ref_rms, rng)
    mu = X_tr.mean(axis=0).astype(np.float32)
    inv_sigma = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
    Z_tr = ((X_tr - mu) * inv_sigma).astype(np.float32)
    Z_va = ((X_va - mu) * inv_sigma).astype(np.float32)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(
        Z_tr, Z_tr, validation_data=(Z_va, Z_va),
        epochs=epochs, batch_size=64, verbose=0, shuffle=True,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)],
    )

    tflite = quantize(model, Z_tr)
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "model.tflite").write_bytes(tflite)
    runner = Int8Runner(tflite)

    # 3. 全量评估：同域 clean + 跨负载 3 hp 多档 SNR 压力曲线（float32 vs INT8 静态 vs INT8 SNR LUT）
    def eval_regime(wn_f: np.ndarray, wf_f: np.ndarray, snr_db: int | None, meta: list[tuple] | None = None):
        r = np.random.default_rng(SEED + 500 + (0 if snr_db is None else int((snr_db + 30) * 10)))
        Xn = featurize_int16(apply_env(wn_f, ref_rms, snr_db, r))
        Xf = featurize_int16(apply_env(wf_f, ref_rms, snr_db, r))
        X_all = np.concatenate([Xn, Xf])
        Z = ((X_all - mu) * inv_sigma).astype(np.float32)
        y = np.concatenate([np.zeros(len(Xn)), np.ones(len(Xf))]).astype(int)
        sf = float_scores(model, Z)
        sq = runner.scores(Z)
        ctrl = TH.AdaptiveThresholdController(thr_cfg, TH.THR_MODE_SNR_LUT)
        lut_preds = np.array([ctrl.evaluate(feat, float(sc)).anomaly for feat, sc in zip(X_all, sq)], dtype=bool)
        res = {
            "float": compute_metrics(y, sf, thr_float),
            "int8": compute_metrics(y, sq, thr_int8),
            "int8_snr_lut": _metrics_from_preds(y, sq, lut_preds),
        }
        if meta is not None:
            pf = sq[len(Xn):] > thr_int8
            res["int8_recall_per_fault"] = {
                f"{cls}{dia:03d}": float(pf[np.array([c == cls and d == dia for _, c, d, _ in meta])].mean())
                for cls in ("IR", "B", "OR") for dia in (7, 14, 21)
            }
        return res

    in_domain_eval = eval_regime(id_n, id_faults, None, id_meta)
    snr_sweep = {}
    for snr in EVAL_SNRS:
        key = "clean" if snr is None else f"{snr}dB"
        snr_sweep[key] = eval_regime(cl_n, cl_faults, snr, cl_meta)

    # 4. 构建嵌入固件的多场景测试套件（5 场景 × 60 条 = 300 条，按故障类型分层抽样）
    vec_parts, lab_parts, sc_parts = [], [], []
    mcu_rng = np.random.default_rng(SEED + 900)
    for sc in MCU_SCENARIOS:
        if sc["domain"] == "0-2hp":
            wn_pool, wf_pool, wf_meta = id_n, id_faults, id_meta
        else:
            wn_pool, wf_pool, wf_meta = cl_n, cl_faults, cl_meta
        ni = np.linspace(0, len(wn_pool) - 1, N_PER_CLASS_PER_SCENARIO).round().astype(int)
        fi = stratified_fault_indices(wf_meta, N_PER_CLASS_PER_SCENARIO, mcu_rng)
        qn = apply_env(wn_pool[ni], ref_rms, sc["snr_db"], mcu_rng)
        qf = apply_env(wf_pool[fi], ref_rms, sc["snr_db"], mcu_rng)
        vec_parts.append(np.concatenate([qn, qf]))
        lab_parts.append(np.array([0] * len(qn) + [1] * len(qf), dtype=np.uint8))
        sc_parts.append(np.full(len(qn) + len(qf), sc["id"], dtype=np.uint8))

    vecs = np.concatenate(vec_parts)
    labels = np.concatenate(lab_parts)
    scenarios = np.concatenate(sc_parts)
    order = mcu_rng.permutation(len(vecs))
    vecs, labels, scenarios = vecs[order], labels[order], scenarios[order]

    lut_ctrl = TH.AdaptiveThresholdController(thr_cfg, TH.THR_MODE_SNR_LUT)
    golden = []
    for i, (w, lab, sc_id) in enumerate(zip(vecs, labels, scenarios)):
        f = F.extract(w)
        z = ((f - mu) * inv_sigma).astype(np.float32)
        q_in, q_out, score = runner.run(z)
        dec = lut_ctrl.evaluate(f, float(score))
        golden.append({
            "seq": i,
            "scenario_id": int(sc_id),
            "scenario": MCU_SCENARIOS[int(sc_id)]["name"],
            "label": int(lab),
            "features": [float(v) for v in f],
            "q_in": q_in.tolist(),
            "q_out": q_out.tolist(),
            "score": float(score),
            "snr_db": round(float(dec.snr_db), 2),
            "snr_bin": int(dec.snr_bin),
            "threshold": float(dec.threshold),
            "anomaly": bool(dec.anomaly),
        })

    g_scores = np.array([g["score"] for g in golden])
    g_preds = np.array([g["anomaly"] for g in golden], dtype=bool)
    mcu_by_scenario = {}
    for sc in MCU_SCENARIOS:
        idx = [g["seq"] for g in golden if g["scenario_id"] == sc["id"]]
        mcu_by_scenario[sc["name"]] = _metrics_from_preds(labels[idx].astype(int), g_scores[idx], g_preds[idx])

    out = {
        "dataset": "cwru",
        "seed": SEED,
        "protocol": {
            "train_loads_hp": list(TRAIN_LOADS),
            "held_out_test_load_hp": TEST_LOAD,
            "ref_normal_rms_g": ref_rms,
            "ref_rms_source": "0-2hp_train_first_75pct_only",
            "lolo_leak_free": True,
            "aug_snrs_db": list(AUG_SNRS),
            "aug_gain_jitter": AUG_GAIN_JITTER,
            "threshold_quantile": THRESHOLD_QUANTILE,
        },
        "lolo_calibration": lolo_info,
        "threshold": thr_int8,
        "snr_lut": thr_cfg.to_dict(),
        "counts": {
            "train_normal_raw": len(tr_n),
            "train_normal_aug": len(Z_tr),
            "val_normal_aug": len(Z_va),
            "in_domain_test_normal": len(id_n),
            "in_domain_test_fault": len(id_faults),
            "cross_load_3hp_normal": len(cl_n),
            "cross_load_3hp_fault": len(cl_faults),
            "mcu_vectors": len(vecs),
        },
        "model_bytes": len(tflite),
        "params": int(model.count_params()),
        "in_domain_0_2hp_clean": in_domain_eval,
        "cross_load_3hp_snr_sweep": snr_sweep,
        "mcu_vectors_overall": _metrics_from_preds(labels.astype(int), g_scores, g_preds),
        "mcu_vectors_by_scenario": mcu_by_scenario,
        "quant": {
            "in_scale": float(runner.in_scale), "in_zp": runner.in_zp,
            "out_scale": float(runner.out_scale), "out_zp": runner.out_zp,
        },
    }
    (art_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (art_dir / "golden.json").write_text(json.dumps({
        "threshold": thr_int8,
        "snr_lut": thr_cfg.to_dict(),
        "scenarios": MCU_SCENARIOS,
        "vectors": golden,
    }))
    export_c(
        fw_dir, tflite, mu, inv_sigma, runner, thr_int8, vecs, labels, scenarios,
        len(MCU_SCENARIOS), thr_cfg=thr_cfg,
    )

    print("\n=== Cross-load 3 hp SNR sweep (INT8 static vs SNR LUT, leak-free) ===")
    for k, v in snr_sweep.items():
        m = v["int8"]
        ml = v["int8_snr_lut"]
        print(f"  {k:6s} | AUC={m['auc']:.4f} | Static F1={m['f1']:.4f} FPR={m['fpr']:.4f} | "
              f"LUT F1={ml['f1']:.4f} R={ml['recall']:.4f} FPR={ml['fpr']:.4f}")
    print("\n=== MCU 300-vector suite (INT8 SNR LUT) ===")
    for name, m in mcu_by_scenario.items():
        print(f"  {name:24s} | AUC={m['auc']:.4f} F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} FPR={m['fpr']:.4f}")


# ----------------------------------------------------------------------------- 跨轴承数据集导出（用于 STM32 虚拟 HIL 验证）
def run_cross_bearing_hil_export(
    dataset: str,
    data_dir: pathlib.Path,
    art_dir: pathlib.Path,
    fw_dir: pathlib.Path,
    epochs: int,
    fold_idx: int = 0,
    adc_range: float | None = None,
) -> None:
    """为 XJTU-SY 或 UORED-VAFCLS 导出跨轴承 INT8 模型、无监督 SNR LUT 与 120 窗虚拟 HIL 验证向量。"""
    rng = np.random.default_rng(SEED)
    if dataset == "xjtu":
        adc_r = adc_range or 64.0
        folds = xjtu_ds.build_cross_bearing_folds()
        fold = folds[fold_idx]
        b_dirs = xjtu_ds.find_bearing_dirs(data_dir)
        sigs_h: dict[str, list[np.ndarray]] = {}
        sigs_f: dict[str, list[np.ndarray]] = {}
        for info in xjtu_ds.BEARINGS:
            d = b_dirs[info.bearing_id]
            h_idx = xjtu_ds.healthy_file_indices(info.expected_files, rule="fixed15")
            sigs_h[info.bearing_id] = [xjtu_ds.load_csv_12k(d / f"{i}.csv") for i in h_idx]
            if info.bearing_id in fold["test_bearings"]:
                f_idx = xjtu_ds.fault_file_indices(info.expected_files)
                sigs_f[info.bearing_id] = [xjtu_ds.load_csv_12k(d / f"{i}.csv") for i in f_idx]
        scenarios_spec = [
            {"id": 0, "name": "xjtu_cross_bearing_clean", "domain": fold["fold_id"], "snr_db": None, "min_f1": 0.70, "min_auc": 0.85},
            {"id": 1, "name": "xjtu_cross_bearing_snr5db", "domain": fold["fold_id"], "snr_db": 5, "min_f1": None, "min_auc": 0.80},
        ]
    elif dataset == "uored":
        adc_r = adc_range or 256.0
        folds = uored_ds.build_cross_bearing_folds()
        fold = folds[fold_idx]
        fmap = uored_ds.find_files(data_dir)
        sigs_h = {}
        sigs_f = {}
        for b in uored_ds.BEARINGS:
            sigs_h[b.bearing_id] = [uored_ds.load_signal_12k(fmap[b.healthy_stem])]
            if b.bearing_id in fold["test_bearings"]:
                sigs_f[b.bearing_id] = [
                    uored_ds.load_signal_12k(fmap[b.developing_stem]),
                    uored_ds.load_signal_12k(fmap[b.faulty_stem]),
                ]
        scenarios_spec = [
            {"id": 0, "name": "uored_cross_bearing_clean", "domain": fold["fold_id"], "snr_db": None, "min_f1": None, "min_auc": 0.75},
            {"id": 1, "name": "uored_cross_bearing_snr5db", "domain": fold["fold_id"], "snr_db": 5, "min_f1": None, "min_auc": 0.70},
        ]
    else:
        raise ValueError(f"unsupported HIL export dataset: {dataset}")

    def collect_w(bearing_ids: list[str], src: dict[str, list[np.ndarray]], hop: int) -> np.ndarray:
        parts = [F.windows(s, hop) for b in bearing_ids for s in src[b]]
        return np.concatenate([p for p in parts if len(p) > 0])

    # 4 折稳健分折中位 LOBO q95 无监督阈值 + 分档 SNR LUT 标定（仅用训练+验证轴承，抵御跨轴承基线漂移与噪声压缩）
    lobo_bin_scores: dict[int | None, list[np.ndarray]] = {s: [] for s in LUT_SNRS_CROSS_BEARING}
    lobo_bin_snrs: dict[int | None, list[float]] = {s: [] for s in LUT_SNRS_CROSS_BEARING}
    cal_epochs = min(epochs, 70)
    for g_idx, hold_grp in enumerate(fold["lobo_groups"]):
        other_b = [b for j, grp in enumerate(fold["lobo_groups"]) if j != g_idx for b in grp]
        tr_w = collect_w(other_b, sigs_h, 1024)
        ho_w = collect_w(hold_grp, sigs_h, 1024)
        ref_f = float(np.sqrt(np.mean(tr_w.astype(np.float64) ** 2)))
        ref_floor_f = TH.ref_noise_band_log10(ref_f, adc_r)
        X_tr = make_augmented_features(tr_w, ref_f, rng, adc_range=adc_r)
        mu_f = X_tr.mean(axis=0).astype(np.float32)
        inv_f = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
        Z_tr = ((X_tr - mu_f) * inv_f).astype(np.float32)
        m = build_model()
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", steps_per_execution=16)
        m.fit(Z_tr, Z_tr, epochs=cal_epochs, batch_size=256, verbose=0, shuffle=True)
        runner_f = Int8Runner(quantize(m, Z_tr))
        for s in LUT_SNRS_CROSS_BEARING:
            X_ho = featurize_int16(apply_env(ho_w, ref_f, s, rng, adc_range=adc_r))
            Z_ho = ((X_ho - mu_f) * inv_f).astype(np.float32)
            lobo_bin_scores[s].append(runner_f.scores(Z_ho))
            lobo_bin_snrs[s].extend(TH.estimate_snr_db(feat, ref_floor_f) for feat in X_ho)
        tf.keras.backend.clear_session()

    bin_thrs = [
        float(np.median([np.quantile(sc, 0.95) for sc in lobo_bin_scores[s]]))
        for s in LUT_SNRS_CROSS_BEARING
    ]
    thr_int8 = bin_thrs[0]  # clean 档作为静态回退阈值

    tr_w = collect_w(fold["train_bearings"], sigs_h, 1024)
    va_w = collect_w(fold["val_bearings"], sigs_h, 1024)
    ref_rms = float(np.sqrt(np.mean(tr_w.astype(np.float64) ** 2)))
    ref_floor = TH.ref_noise_band_log10(ref_rms, adc_r)
    thr_cfg = TH.build_snr_lut_from_calibration(
        LUT_SNRS_CROSS_BEARING,
        [lobo_bin_snrs[s] for s in LUT_SNRS_CROSS_BEARING],
        bin_thrs,
        thr_int8,
        ref_floor,
    )
    X_tr = make_augmented_features(tr_w, ref_rms, rng, adc_range=adc_r)
    X_va = make_augmented_features(va_w, ref_rms, rng, adc_range=adc_r)
    mu = X_tr.mean(axis=0).astype(np.float32)
    inv_sigma = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
    Z_tr = ((X_tr - mu) * inv_sigma).astype(np.float32)
    Z_va = ((X_va - mu) * inv_sigma).astype(np.float32)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", steps_per_execution=16)
    model.fit(
        Z_tr, Z_tr, validation_data=(Z_va, Z_va),
        epochs=epochs, batch_size=256, verbose=0, shuffle=True,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
    )
    tflite = quantize(model, Z_tr)
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "model.tflite").write_bytes(tflite)
    runner = Int8Runner(tflite)

    te_n = collect_w(fold["test_bearings"], sigs_h, 512)
    te_f = collect_w(fold["test_bearings"], sigs_f, 512)

    vec_parts, lab_parts, sc_parts = [], [], []
    n_per = 30
    for sc in scenarios_spec:
        ni = np.linspace(0, len(te_n) - 1, n_per).round().astype(int)
        fi = np.linspace(0, len(te_f) - 1, n_per).round().astype(int)
        qn = apply_env(te_n[ni], ref_rms, sc["snr_db"], rng, adc_range=adc_r)
        qf = apply_env(te_f[fi], ref_rms, sc["snr_db"], rng, adc_range=adc_r)
        vec_parts.append(np.concatenate([qn, qf]))
        lab_parts.append(np.array([0] * len(qn) + [1] * len(qf), dtype=np.uint8))
        sc_parts.append(np.full(len(qn) + len(qf), sc["id"], dtype=np.uint8))

    vecs = np.concatenate(vec_parts)
    labels = np.concatenate(lab_parts)
    scenarios = np.concatenate(sc_parts)
    order = rng.permutation(len(vecs))
    vecs, labels, scenarios = vecs[order], labels[order], scenarios[order]

    lut_ctrl = TH.AdaptiveThresholdController(thr_cfg, TH.THR_MODE_SNR_LUT)
    golden = []
    for i, (w, lab, sc_id) in enumerate(zip(vecs, labels, scenarios)):
        f = F.extract(w)
        z = ((f - mu) * inv_sigma).astype(np.float32)
        q_in, q_out, score = runner.run(z)
        dec = lut_ctrl.evaluate(f, float(score))
        golden.append({
            "seq": i,
            "scenario_id": int(sc_id),
            "scenario": scenarios_spec[int(sc_id)]["name"],
            "label": int(lab),
            "features": [float(v) for v in f],
            "q_in": q_in.tolist(),
            "q_out": q_out.tolist(),
            "score": float(score),
            "snr_db": round(float(dec.snr_db), 2),
            "snr_bin": int(dec.snr_bin),
            "threshold": float(dec.threshold),
            "anomaly": bool(dec.anomaly),
        })

    (art_dir / "golden.json").write_text(json.dumps({
        "dataset": dataset,
        "adc_range": adc_r,
        "threshold": thr_int8,
        "snr_lut": thr_cfg.to_dict(),
        "scenarios": scenarios_spec,
        "vectors": golden,
    }))
    export_c(
        fw_dir, tflite, mu, inv_sigma, runner, thr_int8, vecs, labels, scenarios,
        len(scenarios_spec), thr_cfg=thr_cfg,
    )
    g_scores = np.array([g["score"] for g in golden])
    g_preds = np.array([g["anomaly"] for g in golden], dtype=bool)
    ov = _metrics_from_preds(labels.astype(int), g_scores, g_preds)
    print(f"[{dataset}] HIL export ready -> {fw_dir} | thr={thr_int8:.4f} | "
          f"LUT={[(l, round(t, 4)) for l, t in zip(thr_cfg.lut_labels, thr_cfg.lut_thr)]} | "
          f"AUC={ov['auc']:.4f} F1={ov['f1']:.4f} R={ov['recall']:.4f} FPR={ov['fpr']:.4f}")


# ----------------------------------------------------------------------------- 主入口
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("cwru", "xjtu", "uored"), default="cwru")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("~/data/cwru").expanduser())
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--fold", type=int, default=0, help="跨轴承 HIL 导出折号（仅 xjtu / uored）")
    ap.add_argument("--adc-range", type=float, default=None, help="覆盖 ADC 满量程（默认 CWRU=16, XJTU=64, UORED=256）")
    ap.add_argument("--out-art", type=pathlib.Path, default=DEFAULT_ART)
    ap.add_argument("--out-fw", type=pathlib.Path, default=DEFAULT_FW_MODEL)
    ap.add_argument("--allow-unlicensed-export", action="store_true",
                    help="允许将未查明开源许可证的数据集波形写入默认 firmware/model/ 目录")
    args = ap.parse_args()

    if (
        args.dataset == "xjtu"
        and args.out_fw.resolve() == DEFAULT_FW_MODEL.resolve()
        and not args.allow_unlicensed_export
    ):
        raise SystemExit(
            "安全拦截：XJTU-SY 未查到正式开源许可证，禁止直接覆盖仓库 firmware/model/test_vectors.c；"
            "请通过 --out-fw /tmp/... 导出到临时目录，或显式传入 --allow-unlicensed-export。"
        )

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    if args.dataset == "cwru":
        run_cwru(args.data, args.out_art, args.out_fw, args.epochs, args.download)
    else:
        run_cross_bearing_hil_export(
            args.dataset, args.data, args.out_art, args.out_fw, args.epochs,
            fold_idx=args.fold, adc_range=args.adc_range,
        )


if __name__ == "__main__":
    main()
