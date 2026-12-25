"""训练 + INT8 量化 + 跨负载与加噪压力评估 + 固件产物导出。

评估协议（严格无泄漏、100% 无监督）：
  - 训练与归一化：仅使用 0/1/2 hp 正常数据（按时间顺序切分前 75% 训练、中间 13% 早停验证、
    后 12% 同域测试），并对训练正常窗口做环境噪声（15/10/5 dB）与 ±12% 幅值扰动增强。
  - 阈值标定：在训练负载 {0, 1, 2} hp 上做 3 折 Leave-One-Load-Out (LOLO) INT8 交叉验证，
    取未见训练负载正常样本 INT8 重构误差的 99 分位作为部署阈值（全程不接触 3 hp 及任何故障标签）。
  - 跨工况测试：3 hp 正常（100.mat）与全部 9 类 3 hp 故障完全留出，在 clean 以及
    15 / 10 / 5 / 0 / -3 / -6 / -9 dB 环境白噪声下对比 float32 与 INT8 指标。
    （环境噪声功率以 0–2 hp 正常基线 RMS 为基准，正常与故障窗口叠加同一底噪，避免作弊。）

用法：
    python training/train.py --data ~/data/cwru [--download]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import cwru
import features as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "training" / "artifacts"
FW_MODEL = ROOT / "firmware" / "model"

SEED = 20261225
Z_CLAMP = np.float32(16.0)
THRESHOLD_QUANTILE = 0.99
TRAIN_LOADS = (0, 1, 2)
TEST_LOAD = 3
AUG_SNRS = (15, 10, 5)
AUG_GAIN_JITTER = 0.12
EVAL_SNRS: tuple[int | None, ...] = (None, 15, 10, 5, 0, -3, -6, -9)

# 嵌入虚拟 MCU 的多场景测试套件：5 场景 × 60 条（正常 30 + 故障 30）= 300 条
MCU_SCENARIOS = [
    {"id": 0, "name": "in_domain_clean",       "domain": "0-2hp", "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
    {"id": 1, "name": "cross_load_3hp_clean",  "domain": "3hp",   "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
    {"id": 2, "name": "cross_load_3hp_snr5db", "domain": "3hp",   "snr_db": 5,    "min_f1": 0.90, "min_auc": 0.95},
    {"id": 3, "name": "cross_load_3hp_snr0db", "domain": "3hp",   "snr_db": 0,    "min_f1": 0.85, "min_auc": 0.95},
    {"id": 4, "name": "cross_load_3hp_snr-3db","domain": "3hp",   "snr_db": -3,   "min_f1": None, "min_auc": 0.95},
]
N_PER_CLASS_PER_SCENARIO = 30


# ----------------------------------------------------------------------------- 数据与噪声
def load_splits(data_dir: pathlib.Path):
    norm_by_load: dict[int, np.ndarray] = {}
    id_faults, id_meta = [], []
    cl_faults, cl_meta = [], []
    max_abs = 0.0

    for num, (cls, dia, load) in sorted(cwru.FILES.items()):
        sig = cwru.load_signal(data_dir, num)
        max_abs = max(max_abs, float(np.abs(sig).max()))
        if cls == "normal":
            norm_by_load[load] = sig
        else:
            w = F.windows(sig, 1024)
            meta = [(num, cls, dia, load)] * len(w)
            if load == TEST_LOAD:
                cl_faults.append(w)
                cl_meta.extend(meta)
            else:
                id_faults.append(w)
                id_meta.extend(meta)

    ref_rms = float(np.mean([np.sqrt(np.mean(norm_by_load[l].astype(np.float64) ** 2)) for l in TRAIN_LOADS]))
    print(f"max |signal|={max_abs:.2f} g (ADC ±16 g), ref_normal_rms(0-2hp)={ref_rms:.4f} g")
    return norm_by_load, np.concatenate(id_faults), id_meta, np.concatenate(cl_faults), cl_meta, ref_rms


def apply_env(w_f: np.ndarray, ref_rms: float, snr_db: int | None,
              rng: np.random.Generator | None = None, gain_jitter: float = 0.0) -> np.ndarray:
    """在浮点振动窗口上施加幅值扰动与固定底噪（以正常基线 RMS 为参考），再模拟 ADC 量化到 int16。"""
    w = w_f.copy()
    if gain_jitter > 0.0:
        assert rng is not None
        g = rng.uniform(1.0 - gain_jitter, 1.0 + gain_jitter, size=(len(w), 1)).astype(np.float32)
        w = w * g
    if snr_db is not None:
        assert rng is not None
        sigma = ref_rms * (10.0 ** (-snr_db / 20.0))
        w = w + rng.normal(0.0, sigma, size=w.shape).astype(np.float32)
    return F.to_int16(w)


def featurize_int16(w_q: np.ndarray) -> np.ndarray:
    return np.stack([F.extract(x) for x in w_q]).astype(np.float32)


def make_augmented_features(w_f: np.ndarray, ref_rms: float, rng: np.random.Generator) -> np.ndarray:
    """仅用于正常训练/验证窗口：干净 + 轻度幅值扰动 + 多档环境噪声。"""
    parts = [
        featurize_int16(apply_env(w_f, ref_rms, None)),
        featurize_int16(apply_env(w_f, ref_rms, None, rng, AUG_GAIN_JITTER)),
    ]
    for snr in AUG_SNRS:
        parts.append(featurize_int16(apply_env(w_f, ref_rms, snr, rng, AUG_GAIN_JITTER)))
    return np.concatenate(parts)


# ----------------------------------------------------------------------------- 模型与量化
def build_model() -> tf.keras.Model:
    inp = tf.keras.Input(shape=(F.N_FEATURES,), name="features")
    x = tf.keras.layers.Dense(24, activation="relu")(inp)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(6, activation="relu", name="bottleneck")(x)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(24, activation="relu")(x)
    out = tf.keras.layers.Dense(F.N_FEATURES, name="recon")(x)
    return tf.keras.Model(inp, out, name="bearing_ae")


def quantize(model: tf.keras.Model, rep: np.ndarray) -> bytes:
    # 代表数据集抽样最多 1000 条以保持转换速度且覆盖各增强分布
    step = max(1, len(rep) // 1000)
    sub = rep[::step]

    def rep_ds():
        for row in sub:
            yield [row[None, :].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_ds
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Runner:
    """严格复现固件中的量化与打分流程。"""

    def __init__(self, tflite: bytes):
        self.it = tf.lite.Interpreter(model_content=tflite)
        self.it.allocate_tensors()
        i, o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.i_idx, self.o_idx = i["index"], o["index"]
        self.in_scale, self.in_zp = np.float32(i["quantization"][0]), int(i["quantization"][1])
        self.out_scale, self.out_zp = np.float32(o["quantization"][0]), int(o["quantization"][1])

    def quantize_input(self, z: np.ndarray) -> np.ndarray:
        v = z / self.in_scale
        r = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))  # 与 C lroundf 一致
        return np.clip(r + self.in_zp, -128, 127).astype(np.int8)

    def run(self, z: np.ndarray):
        q_in = self.quantize_input(z)
        self.it.set_tensor(self.i_idx, q_in[None, :])
        self.it.invoke()
        q_out = self.it.get_tensor(self.o_idx)[0].copy()
        y = (q_out.astype(np.float32) - np.float32(self.out_zp)) * self.out_scale
        zc = np.clip(z, -Z_CLAMP, Z_CLAMP)
        d = zc - y
        score = np.float32(np.mean(d * d, dtype=np.float32))
        return q_in, q_out, score

    def scores(self, Z: np.ndarray) -> np.ndarray:
        return np.array([self.run(z)[2] for z in Z], dtype=np.float32)


def float_scores(model: tf.keras.Model, Z: np.ndarray) -> np.ndarray:
    rec = model.predict(Z, verbose=0)
    return np.mean((np.clip(Z, -Z_CLAMP, Z_CLAMP) - rec) ** 2, axis=1).astype(np.float32)


def compute_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    p = (s > thr).astype(int)
    n_neg = max(1, int((y == 0).sum()))
    return {
        "auc": float(roc_auc_score(y, s)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "fpr": float(((p == 1) & (y == 0)).sum() / n_neg),
        "norm_p50": float(np.median(s[y == 0])),
        "norm_p99": float(np.quantile(s[y == 0], 0.99)),
        "fault_p05": float(np.quantile(s[y == 1], 0.05)),
        "n": int(len(y)),
    }


def calibrate_lolo_thresholds(norm_by_load: dict[int, np.ndarray], ref_rms: float, epochs: int) -> tuple[float, float, dict]:
    """在训练负载 {0, 1, 2} hp 上做 3 折 LOLO 交叉验证，无监督标定跨负载 INT8 与 float 阈值。"""
    rng = np.random.default_rng(SEED + 101)
    int8_all, float_all = [], []
    folds = {}
    lolo_epochs = min(epochs, 120)

    for hold in TRAIN_LOADS:
        tr_w = np.concatenate([F.windows(norm_by_load[l], 256) for l in TRAIN_LOADS if l != hold])
        ho_w = F.windows(norm_by_load[hold], 512)
        X_tr = make_augmented_features(tr_w, ref_rms, rng)
        mu_f = X_tr.mean(axis=0).astype(np.float32)
        inv_f = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
        Z_tr = ((X_tr - mu_f) * inv_f).astype(np.float32)

        X_ho = np.concatenate(
            [featurize_int16(apply_env(ho_w, ref_rms, None))]
            + [featurize_int16(apply_env(ho_w, ref_rms, snr, rng)) for snr in AUG_SNRS]
        )
        Z_ho = ((X_ho - mu_f) * inv_f).astype(np.float32)

        m = build_model()
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        m.fit(Z_tr, Z_tr, epochs=lolo_epochs, batch_size=64, verbose=0, shuffle=True)

        sc_f = float_scores(m, Z_ho)
        sc_q = Int8Runner(quantize(m, Z_tr)).scores(Z_ho)
        float_all.append(sc_f)
        int8_all.append(sc_q)
        folds[f"hold_{hold}hp"] = {
            "int8_p50": float(np.median(sc_q)),
            "int8_p95": float(np.quantile(sc_q, 0.95)),
            "int8_p99": float(np.quantile(sc_q, 0.99)),
        }
        print(f"LOLO hold={hold}hp: int8 p50={folds[f'hold_{hold}hp']['int8_p50']:.3f} "
              f"p99={folds[f'hold_{hold}hp']['int8_p99']:.3f}")

    thr_int8 = float(np.quantile(np.concatenate(int8_all), THRESHOLD_QUANTILE))
    thr_float = float(np.quantile(np.concatenate(float_all), THRESHOLD_QUANTILE))
    print(f"LOLO q{int(THRESHOLD_QUANTILE*100)} thresholds -> int8={thr_int8:.4f}, float={thr_float:.4f}")
    return thr_int8, thr_float, {"method": "leave_one_load_out", "folds": folds,
                                 "threshold_int8": thr_int8, "threshold_float": thr_float}


def stratified_fault_indices(meta: list[tuple], n_total: int, rng: np.random.Generator) -> np.ndarray:
    """按故障类型（IR/B/OR × 7/14/21）分层抽样，保证 9 类故障均衡覆盖。"""
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, (_, cls, dia, _) in enumerate(meta):
        groups.setdefault((cls, dia), []).append(idx)
    keys = sorted(groups.keys())
    base, rem = divmod(n_total, len(keys))
    picked = []
    for k_i, k in enumerate(keys):
        take = base + (1 if k_i < rem else 0)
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


def export_c(tflite: bytes, mu, inv_sigma, runner: Int8Runner, thr: float,
             vecs: np.ndarray, labels: np.ndarray, scenarios: np.ndarray):
    FW_MODEL.mkdir(parents=True, exist_ok=True)
    hdr = "/* 由 training/train.py 自动生成，请勿手改。 */\n"
    (FW_MODEL / "model_data.h").write_text(
        hdr + "#pragma once\n\nextern const unsigned char g_model_data[];\nextern const unsigned int g_model_data_len;\n")
    (FW_MODEL / "model_data.cc").write_text(
        hdr + '#include "model_data.h"\n\n'
        f"alignas(16) const unsigned char g_model_data[] = {{\n{c_array(tflite, 16, '0x{:02x}')}\n}};\n"
        f"const unsigned int g_model_data_len = {len(tflite)};\n")

    (FW_MODEL / "model_config.h").write_text(
        hdr + "#pragma once\n\n"
        f"#define VE_N_FEATURES {F.N_FEATURES}\n"
        f"#define VE_INPUT_SCALE {f32(runner.in_scale)}\n#define VE_INPUT_ZP {runner.in_zp}\n"
        f"#define VE_OUTPUT_SCALE {f32(runner.out_scale)}\n#define VE_OUTPUT_ZP {runner.out_zp}\n"
        f"#define VE_THRESHOLD {f32(thr)}\n#define VE_Z_CLAMP {f32(Z_CLAMP)}\n\n"
        f"static const float VE_FEAT_MEAN[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in mu], 6)}\n}};\n"
        f"static const float VE_FEAT_INV_STD[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in inv_sigma], 6)}\n}};\n")

    (FW_MODEL / "test_vectors.h").write_text(
        hdr + "#pragma once\n#include <stdint.h>\n\n"
        f"#define VE_N_TEST_VECTORS {len(vecs)}\n#define VE_WINDOW {F.N}\n"
        f"#define VE_N_SCENARIOS {len(MCU_SCENARIOS)}\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW];\n"
        "extern const uint8_t g_test_labels[VE_N_TEST_VECTORS];\n"
        "extern const uint8_t g_test_scenarios[VE_N_TEST_VECTORS];\n"
        "#ifdef __cplusplus\n}\n#endif\n")
    rows = ",\n".join("  {" + ",".join(str(int(v)) for v in w) + "}" for w in vecs)
    (FW_MODEL / "test_vectors.c").write_text(
        hdr + '#include "test_vectors.h"\n\n'
        f"const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW] = {{\n{rows}\n}};\n"
        f"const uint8_t g_test_labels[VE_N_TEST_VECTORS] = {{\n{c_array(labels, 32)}\n}};\n"
        f"const uint8_t g_test_scenarios[VE_N_TEST_VECTORS] = {{\n{c_array(scenarios, 32)}\n}};\n")


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("~/data/cwru").expanduser())
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--epochs", type=int, default=250)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    if args.download:
        cwru.download(args.data)

    norm_by_load, id_faults, id_meta, cl_faults, cl_meta, ref_rms = load_splits(args.data)

    # 1. LOLO 阈值标定（仅用 0/1/2 hp 正常数据）
    thr_int8, thr_float, lolo_info = calibrate_lolo_thresholds(norm_by_load, ref_rms, args.epochs)

    # 2. 按时间顺序切分 0/1/2 hp 正常数据（75% 训练 / 13% 早停验证 / 12% 同域测试）；3 hp 完整留出
    tr_n = np.concatenate([F.windows(norm_by_load[l][:int(len(norm_by_load[l]) * 0.75)], 256) for l in TRAIN_LOADS])
    va_n = np.concatenate([F.windows(norm_by_load[l][int(len(norm_by_load[l]) * 0.75):int(len(norm_by_load[l]) * 0.88)], 512) for l in TRAIN_LOADS])
    id_n = np.concatenate([F.windows(norm_by_load[l][int(len(norm_by_load[l]) * 0.88):], 512) for l in TRAIN_LOADS])
    cl_n = F.windows(norm_by_load[TEST_LOAD], 512)

    rng = np.random.default_rng(SEED)
    X_tr = make_augmented_features(tr_n, ref_rms, rng)
    X_va = make_augmented_features(va_n, ref_rms, rng)
    mu = X_tr.mean(axis=0).astype(np.float32)
    inv_sigma = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
    Z_tr = ((X_tr - mu) * inv_sigma).astype(np.float32)
    Z_va = ((X_va - mu) * inv_sigma).astype(np.float32)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(Z_tr, Z_tr, validation_data=(Z_va, Z_va),
              epochs=args.epochs, batch_size=64, verbose=0, shuffle=True,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])

    tflite = quantize(model, Z_tr)
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "model.tflite").write_bytes(tflite)
    runner = Int8Runner(tflite)

    # 3. 全量评估：同域 clean + 跨负载 3 hp 多档 SNR 压力曲线（float32 vs INT8）
    def eval_regime(wn_f: np.ndarray, wf_f: np.ndarray, snr_db: int | None, meta: list[tuple] | None = None):
        r = np.random.default_rng(SEED + 500 + (0 if snr_db is None else int((snr_db + 30) * 10)))
        Zn = ((featurize_int16(apply_env(wn_f, ref_rms, snr_db, r)) - mu) * inv_sigma).astype(np.float32)
        Zf = ((featurize_int16(apply_env(wf_f, ref_rms, snr_db, r)) - mu) * inv_sigma).astype(np.float32)
        Z = np.concatenate([Zn, Zf])
        y = np.concatenate([np.zeros(len(Zn)), np.ones(len(Zf))]).astype(int)
        sf = float_scores(model, Z)
        sq = runner.scores(Z)
        res = {"float": compute_metrics(y, sf, thr_float), "int8": compute_metrics(y, sq, thr_int8)}
        if meta is not None:
            pf = sq[len(Zn):] > thr_int8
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

    golden = []
    for i, (w, lab, sc_id) in enumerate(zip(vecs, labels, scenarios)):
        f = F.extract(w)
        z = ((f - mu) * inv_sigma).astype(np.float32)
        q_in, q_out, score = runner.run(z)
        golden.append({
            "seq": i,
            "scenario_id": int(sc_id),
            "scenario": MCU_SCENARIOS[int(sc_id)]["name"],
            "label": int(lab),
            "features": [float(v) for v in f],
            "q_in": q_in.tolist(),
            "q_out": q_out.tolist(),
            "score": float(score),
            "anomaly": bool(score > thr_int8),
        })

    g_scores = np.array([g["score"] for g in golden])
    mcu_by_scenario = {}
    for sc in MCU_SCENARIOS:
        idx = [g["seq"] for g in golden if g["scenario_id"] == sc["id"]]
        mcu_by_scenario[sc["name"]] = compute_metrics(labels[idx].astype(int), g_scores[idx], thr_int8)

    out = {
        "seed": SEED,
        "protocol": {
            "train_loads_hp": list(TRAIN_LOADS),
            "held_out_test_load_hp": TEST_LOAD,
            "ref_normal_rms_g": ref_rms,
            "aug_snrs_db": list(AUG_SNRS),
            "aug_gain_jitter": AUG_GAIN_JITTER,
            "threshold_quantile": THRESHOLD_QUANTILE,
        },
        "lolo_calibration": lolo_info,
        "threshold": thr_int8,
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
        "mcu_vectors_overall": compute_metrics(labels.astype(int), g_scores, thr_int8),
        "mcu_vectors_by_scenario": mcu_by_scenario,
        "quant": {
            "in_scale": float(runner.in_scale), "in_zp": runner.in_zp,
            "out_scale": float(runner.out_scale), "out_zp": runner.out_zp,
        },
    }
    (ART / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (ART / "golden.json").write_text(json.dumps({
        "threshold": thr_int8,
        "scenarios": MCU_SCENARIOS,
        "vectors": golden,
    }))
    export_c(tflite, mu, inv_sigma, runner, thr_int8, vecs, labels, scenarios)

    print("\n=== Cross-load 3 hp SNR sweep (INT8) ===")
    for k, v in snr_sweep.items():
        m = v["int8"]
        print(f"  {k:6s} | AUC={m['auc']:.4f} F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} FPR={m['fpr']:.4f}")
    print("\n=== MCU 300-vector suite (INT8) ===")
    for name, m in mcu_by_scenario.items():
        print(f"  {name:24s} | AUC={m['auc']:.4f} F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} FPR={m['fpr']:.4f}")


if __name__ == "__main__":
    main()
