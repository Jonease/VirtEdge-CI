"""VirtEdge-CI 多数据集多模型对比实验与消融基准套件。

覆盖 4 个公开滚动轴承数据集、5 类无泄漏评估协议、7 种无监督异常检测方法及 5 维消融实验：
  数据集与协议：
    1. CWRU          : 0-2 hp -> 未见 3 hp 跨负载 + 多档底噪 SNR 压力扫描（已修复同域泄漏）
    2. UORED-VAFCLS  : 20 只独立轴承 5 折跨轴承轮换（区分发展中/成熟故障 + 400 N 载荷对齐子集）
    3. XJTU-SY       : 15 只全寿命真实退化轴承 5 折跨轴承轮换 + 3 折留一工况 (LOCO) + 全寿命追踪
    4. NASA IMS      : 3 组自然非加速失效试验 3 折留一试验 (LORO) + 全寿命预警提前量追踪

  对比模型（同一无泄漏特征 + 同一跨折无监督 q99 阈值标定）：
    Time-4D, PCA-6, Mahalanobis-36, IForest-100, OC-SVM(RBF), AE-FP32, AE-INT8

  消融与敏感性实验：
    1. 训练与阈值标定流水线消融（A0 干净+同域q99 -> A1 +幅值扰动 -> A2 +噪声增强 -> A3 +跨折LOLO/LOBO）
    2. 特征模态与 6 kHz 截断敏感性（Time-4D / FFT-32 / Full-36 / Full-36+HF-Env-2）
    3. ADC 满量程动态范围敏感性（固定 ±16 vs 适配满量程）
    4. 自编码器瓶颈容量与资源权衡（bottleneck = 3 / 6 / 12）
    5. XJTU-SY 正常段事前规则敏感性（fixed15 vs pct10）

用法：
    python3 training/benchmark.py \
      --cwru ~/data/cwru --uored ~/data/uored --xjtu ~/data/xjtu --ims ~/data/ims \
      --out training/artifacts/benchmark_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import scipy.stats
import tensorflow as tf

_TRAINING_DIR = pathlib.Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import baselines as B  # noqa: E402
import features as F  # noqa: E402
import metrics_util as M  # noqa: E402
import train as T  # noqa: E402
from datasets import base as ds_base, cwru_ds, ims as ims_ds, uored as uored_ds, xjtu as xjtu_ds  # noqa: E402

SEED = 20261225
MODEL_ORDER = ("Time-4D", "PCA-6", "Mahalanobis-36", "IForest-100", "OC-SVM(RBF)", "AE-FP32", "AE-INT8")


# ----------------------------------------------------------------------------- 通用拟合/评估引擎
def _fit_all_models(
    Z_tr: np.ndarray,
    Z_va: np.ndarray | None,
    *,
    ae_epochs: int,
    seed: int,
    bottleneck: int = 6,
) -> dict[str, Any]:
    """在统一标准化训练集 Z_tr 上拟合全部 7 个模型，返回打分函数与资源画像。"""
    n_feat = Z_tr.shape[1]
    t4 = B.Time4DMahalanobis().fit(Z_tr)
    pca = B.PCA6Detector(n_components=min(6, n_feat)).fit(Z_tr)
    maha = B.Mahalanobis36Detector().fit(Z_tr)
    ifo = B.IsolationForestDetector(seed=seed).fit(Z_tr)
    svm = B.OCSVMDetector(seed=seed).fit(Z_tr)
    ae = B.AutoencoderPair(
        n_features=n_feat, bottleneck=bottleneck, epochs=ae_epochs, batch_size=256, seed=seed, patience=15
    ).fit(Z_tr, Z_va)
    return {
        "Time-4D":        (t4.score,        t4.mcu_footprint(n_feat)),
        "PCA-6":          (pca.score,       pca.mcu_footprint(n_feat)),
        "Mahalanobis-36": (maha.score,      maha.mcu_footprint(n_feat)),
        "IForest-100":    (ifo.score,       ifo.mcu_footprint(n_feat)),
        "OC-SVM(RBF)":    (svm.score,       svm.mcu_footprint(n_feat)),
        "AE-FP32":        (ae.score_fp32,   ae.footprint_fp32()),
        "AE-INT8":        (ae.score_int8,   ae.footprint_int8()),
    }


def _standardize(X_tr: np.ndarray, *others: np.ndarray):
    mu = X_tr.mean(axis=0).astype(np.float32)
    inv = (1.0 / (X_tr.std(axis=0) + 1e-6)).astype(np.float32)
    out = [((X_tr - mu) * inv).astype(np.float32)]
    for arr in others:
        out.append(((arr - mu) * inv).astype(np.float32) if len(arr) else arr.astype(np.float32))
    return mu, inv, out


def _calibrate_and_train_models(
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    cal_groups_windows: list[np.ndarray],
    *,
    adc_range: float,
    ae_epochs: int,
    cal_epochs: int,
    seed: int,
    aug_snrs: tuple[int, ...] = T.AUG_SNRS,
    gain_jitter: float = T.AUG_GAIN_JITTER,
    include_noisy_in_cal: bool = True,
) -> tuple[dict[str, Any], dict[str, float], np.ndarray, np.ndarray, float]:
    """用完全一致的跨折无监督 q99 规则标定全部 7 个模型并训练最终模型。"""
    rng = np.random.default_rng(seed)
    cal_scores: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_ORDER}

    for g_idx, ho_w in enumerate(cal_groups_windows):
        other_parts = [w for j, w in enumerate(cal_groups_windows) if j != g_idx and len(w) > 0]
        if not other_parts or len(ho_w) == 0:
            continue
        tr_g = np.concatenate(other_parts)
        ref_g = float(np.sqrt(np.mean(tr_g.astype(np.float64) ** 2)))
        X_tr_g = T.make_augmented_features(tr_g, ref_g, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range)
        ho_parts = [T.featurize_int16(T.apply_env(ho_w, ref_g, None, adc_range=adc_range))]
        if include_noisy_in_cal and aug_snrs:
            for snr in aug_snrs:
                ho_parts.append(T.featurize_int16(T.apply_env(ho_w, ref_g, snr, rng, adc_range=adc_range)))
        X_ho_g = np.concatenate(ho_parts)
        _, _, (Z_tr_g, Z_ho_g) = _standardize(X_tr_g, X_ho_g)

        # 用 15% 训练集子采样仅做该折 AE 早停，绝不使用留出折 ho_w
        n_val_g = max(32, int(len(Z_tr_g) * 0.15))
        perm = rng.permutation(len(Z_tr_g))
        Z_tr_sub, Z_va_sub = Z_tr_g[perm[n_val_g:]], Z_tr_g[perm[:n_val_g]]

        models_g = _fit_all_models(Z_tr_sub, Z_va_sub, ae_epochs=cal_epochs, seed=seed + 100 + g_idx)
        for mname, (score_fn, _) in models_g.items():
            cal_scores[mname].append(score_fn(Z_ho_g))

    thresholds = {}
    thresholds_robust = {}
    cal_scales = {}
    for mname in MODEL_ORDER:
        fold_arrs = cal_scores[mname]
        arr = np.concatenate(fold_arrs)
        thresholds[mname] = float(np.quantile(arr, T.THRESHOLD_QUANTILE))
        # 稳健跨折阈值：各留出折分别取 q95 再取中位数，防止单只离群/早退化标定轴承撑爆阈值（仍 100% 无监督）
        thresholds_robust[mname] = float(np.median([np.quantile(fa, 0.95) for fa in fold_arrs]))
        iqr = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))
        cal_scales[mname] = max(iqr, float(np.std(arr)), 1e-6)

    ref_rms = float(np.sqrt(np.mean(train_windows.astype(np.float64) ** 2)))
    X_tr = T.make_augmented_features(train_windows, ref_rms, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range)
    X_va = T.make_augmented_features(val_windows, ref_rms, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range) if len(val_windows) else np.empty((0, F.N_FEATURES), dtype=np.float32)
    mu, inv, (Z_tr, Z_va) = _standardize(X_tr, X_va)
    models = _fit_all_models(Z_tr, Z_va if len(Z_va) else None, ae_epochs=ae_epochs, seed=seed + 999)
    return models, thresholds, thresholds_robust, cal_scales, mu, inv, ref_rms


# ----------------------------------------------------------------------------- Benchmark 1: CWRU 跨负载与 SNR 扫描
def run_cwru_benchmark(data_dir: pathlib.Path, *, ae_epochs: int, cal_epochs: int) -> dict[str, Any]:
    print("\n[Benchmark 1/5] CWRU Cross-Load (0-2 hp -> 3 hp, leak-free) & SNR Sweep...")
    t0 = time.time()
    sp = cwru_ds.load_leak_free_splits(data_dir)
    norm_train, norm_val, norm_id_test = sp["norm_train"], sp["norm_val"], sp["norm_id_test"]
    norm_cl_test = sp["norm_cl_test"]

    tr_w = np.concatenate([F.windows(norm_train[l], 256) for l in cwru_ds.TRAIN_LOADS])
    va_w = np.concatenate([F.windows(norm_val[l], 512) for l in cwru_ds.TRAIN_LOADS])
    id_n = np.concatenate([F.windows(norm_id_test[l], 512) for l in cwru_ds.TRAIN_LOADS])
    cl_n = F.windows(norm_cl_test, 512)
    cl_f = np.concatenate([F.windows(sig, 1024) for sig, _ in sp["cl_fault_sigs"]])

    # 3 折 LOLO 标定组：每负载仅用 [0:88%]（严格排除 [88%:100%] 同域测试段）
    cal_groups = [
        np.concatenate([F.windows(norm_train[l], 512), F.windows(norm_val[l], 512)])
        for l in cwru_ds.TRAIN_LOADS
    ]

    models, thresholds, _, _, mu, inv, ref_rms = _calibrate_and_train_models(
        tr_w, va_w, cal_groups,
        adc_range=16.0, ae_epochs=ae_epochs, cal_epochs=cal_epochs, seed=SEED,
    )

    snr_results: dict[str, dict[str, Any]] = {}
    for snr in T.EVAL_SNRS:
        key = "clean" if snr is None else f"{snr}dB"
        r = np.random.default_rng(SEED + 500 + (0 if snr is None else int((snr + 30) * 10)))
        Zn = ((T.featurize_int16(T.apply_env(cl_n, ref_rms, snr, r, adc_range=16.0)) - mu) * inv).astype(np.float32)
        Zf = ((T.featurize_int16(T.apply_env(cl_f, ref_rms, snr, r, adc_range=16.0)) - mu) * inv).astype(np.float32)
        Z = np.concatenate([Zn, Zf])
        y = np.concatenate([np.zeros(len(Zn)), np.ones(len(Zf))]).astype(int)
        snr_results[key] = {}
        for mname in MODEL_ORDER:
            score_fn, _ = models[mname]
            sc = score_fn(Z)
            snr_results[key][mname] = M.compute_metrics(y, sc, thresholds[mname])

    # 同域 clean（零泄漏 [88%:100%]）
    id_f = np.concatenate([F.windows(sig, 1024) for sig, _ in sp["id_fault_sigs"]])
    Z_id = np.concatenate([
        ((T.featurize_int16(T.apply_env(id_n, ref_rms, None, adc_range=16.0)) - mu) * inv).astype(np.float32),
        ((T.featurize_int16(T.apply_env(id_f, ref_rms, None, adc_range=16.0)) - mu) * inv).astype(np.float32),
    ])
    y_id = np.concatenate([np.zeros(len(id_n)), np.ones(len(id_f))]).astype(int)
    in_domain = {m: M.compute_metrics(y_id, models[m][0](Z_id), thresholds[m]) for m in MODEL_ORDER}

    hf_stats = cwru_ds.highfreq_power_stats(data_dir)
    footprints = {m: models[m][1] for m in MODEL_ORDER}

    print(f"  done in {time.time() - t0:.1f}s | 3hp clean AE-INT8 AUC={snr_results['clean']['AE-INT8']['auc']:.4f} "
          f"F1={snr_results['clean']['AE-INT8']['f1']:.4f} FPR={snr_results['clean']['AE-INT8']['fpr']:.4f} | "
          f"0dB F1={snr_results['0dB']['AE-INT8']['f1']:.4f} | -3dB F1={snr_results['-3dB']['AE-INT8']['f1']:.4f}")
    return {
        "protocol": "cross_load_0-2hp_to_3hp_leak_free",
        "ref_rms_g": ref_rms,
        "adc_audit": sp["adc_audit"],
        "highfreq_gt6k": hf_stats,
        "thresholds": thresholds,
        "footprints": footprints,
        "in_domain_clean": in_domain,
        "snr_sweep": snr_results,
    }


# ----------------------------------------------------------------------------- Benchmark 2: UORED-VAFCLS 5 折跨轴承
def run_uored_benchmark(data_dir: pathlib.Path, *, ae_epochs: int, cal_epochs: int, adc_range: float = 256.0) -> dict[str, Any]:
    print(f"\n[Benchmark 2/5] UORED-VAFCLS 5-Fold Cross-Bearing (20 independent bearings, ADC ±{adc_range:.0f})...")
    t0 = time.time()
    fmap = uored_ds.find_files(data_dir)
    manifest = uored_ds.audit_manifest(data_dir)
    assert manifest["complete"], f"incomplete UORED dataset: {manifest}"

    # 一次性读取并重采样至 12 kHz，同时统计 >6 kHz 功率占比与 ADC 动态范围
    sigs_h: dict[str, np.ndarray] = {}
    sigs_dev: dict[str, np.ndarray] = {}
    sigs_flt: dict[str, np.ndarray] = {}
    hf_norm, hf_fault = [], []
    all_raw_h, all_raw_f = [], []

    for b in uored_ds.BEARINGS:
        rh = uored_ds.load_raw_accel(fmap[b.healthy_stem])
        rd = uored_ds.load_raw_accel(fmap[b.developing_stem])
        rf = uored_ds.load_raw_accel(fmap[b.faulty_stem])
        all_raw_h.append(rh)
        all_raw_f.extend([rd, rf])
        hf_norm.append(ds_base.spectral_power_above_cutoff(rh, fs=uored_ds.FS_RAW))
        hf_fault.append(ds_base.spectral_power_above_cutoff(rf, fs=uored_ds.FS_RAW))
        sigs_h[b.bearing_id] = ds_base.resample_to_12k(rh, uored_ds.RESAMPLE_UP, uored_ds.RESAMPLE_DOWN, trim_windows=uored_ds.TRIM_WINDOWS)
        sigs_dev[b.bearing_id] = ds_base.resample_to_12k(rd, uored_ds.RESAMPLE_UP, uored_ds.RESAMPLE_DOWN, trim_windows=uored_ds.TRIM_WINDOWS)
        sigs_flt[b.bearing_id] = ds_base.resample_to_12k(rf, uored_ds.RESAMPLE_UP, uored_ds.RESAMPLE_DOWN, trim_windows=uored_ds.TRIM_WINDOWS)

    folds = uored_ds.build_cross_bearing_folds()
    fold_win_all: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_robust: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_file_all: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_dev: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_flt: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_400n: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}

    # 汇总跨折归一化预测以计算按轴承 Bootstrap 95% CI 与各故障类型召回
    pooled_scores: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_ORDER}
    pooled_preds: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_ORDER}
    pooled_labels: list[np.ndarray] = []
    pooled_bearings: list[str] = []
    pooled_files: list[str] = []
    pooled_groups: list[str] = []
    pooled_is_400n: list[bool] = []
    pooled_stage: list[str] = []

    snr_list: tuple[int | None, ...] = (None, 10, 5, 0)
    snr_fold_metrics: dict[str, dict[str, list[dict]]] = {
        ("clean" if s is None else f"{s}dB"): {m: [] for m in MODEL_ORDER} for s in snr_list
    }

    for f_i, fold in enumerate(folds):
        tr_w = np.concatenate([F.windows(sigs_h[b], 1024) for b in fold["train_bearings"]])
        va_w = np.concatenate([F.windows(sigs_h[b], 1024) for b in fold["val_bearings"]])
        cal_groups = [np.concatenate([F.windows(sigs_h[b], 1024) for b in grp]) for grp in fold["lobo_groups"]]

        models, thresholds, thresholds_robust, cal_scales, mu, inv, ref_rms = _calibrate_and_train_models(
            tr_w, va_w, cal_groups,
            adc_range=adc_range, ae_epochs=ae_epochs, cal_epochs=cal_epochs, seed=SEED + 1000 * f_i,
            include_noisy_in_cal=False,  # clean 跨轴承标定，避免噪声拉高跨轴承阈值
        )

        # 构建测试轴承全部窗口（健康 + 发展中 + 成熟故障，不重叠 1024 点窗）
        te_w_list, te_y_list, te_b_list, te_f_list, te_g_list, te_400_list, te_st_list = [], [], [], [], [], [], []
        for bid in fold["test_bearings"]:
            info = uored_ds.BEARING_MAP[bid]
            for st_name, sig, lab in [
                ("healthy", sigs_h[bid], 0),
                ("developing", sigs_dev[bid], 1),
                ("faulty", sigs_flt[bid], 1),
            ]:
                w = F.windows(sig, 1024)
                te_w_list.append(w)
                te_y_list.append(np.full(len(w), lab, dtype=int))
                te_b_list.extend([bid] * len(w))
                te_f_list.extend([f"{bid}_{st_name}"] * len(w))
                te_g_list.extend([f"{st_name}_{info.fault_type}" if lab else "healthy"] * len(w))
                # 论文注明 Ball 故障（U11-U15）在 0 N 下采集，其余（IR/OR/C）均 400 N
                is_400 = (lab == 0) or (info.fault_type != "B")
                te_400_list.extend([is_400] * len(w))
                te_st_list.extend([st_name] * len(w))

        te_w = np.concatenate(te_w_list)
        te_y = np.concatenate(te_y_list)
        te_400_mask = np.array(te_400_list, dtype=bool)
        te_dev_mask = np.array([s in ("healthy", "developing") for s in te_st_list], dtype=bool)
        te_flt_mask = np.array([s in ("healthy", "faulty") for s in te_st_list], dtype=bool)

        pooled_labels.append(te_y)
        pooled_bearings.extend(te_b_list)
        pooled_files.extend(te_f_list)
        pooled_groups.extend(te_g_list)
        pooled_is_400n.extend(te_400_list)
        pooled_stage.extend(te_st_list)

        for snr in snr_list:
            skey = "clean" if snr is None else f"{snr}dB"
            r = np.random.default_rng(SEED + 2000 + f_i * 50 + (0 if snr is None else int((snr + 30) * 10)))
            Z_te = ((T.featurize_int16(T.apply_env(te_w, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
            for mname in MODEL_ORDER:
                sc = models[mname][0](Z_te)
                thr = thresholds[mname]
                thr_r = thresholds_robust[mname]
                m_win = M.compute_metrics(te_y, sc, thr)
                snr_fold_metrics[skey][mname].append(m_win)
                if snr is None:
                    fold_win_all[mname].append(m_win)
                    fold_win_robust[mname].append(M.compute_metrics(te_y, sc, thr_r))
                    fold_file_all[mname].append(
                        M.aggregate_file_level(te_f_list, te_y, sc, thr_r, te_b_list, te_g_list)
                    )
                    fold_win_dev[mname].append(M.compute_metrics(te_y[te_dev_mask], sc[te_dev_mask], thr_r))
                    fold_win_flt[mname].append(M.compute_metrics(te_y[te_flt_mask], sc[te_flt_mask], thr_r))
                    fold_win_400n[mname].append(M.compute_metrics(te_y[te_400_mask], sc[te_400_mask], thr_r))
                    pooled_scores[mname].append((sc - thr_r) / cal_scales[mname])
                    pooled_preds[mname].append((sc > thr_r).astype(int))
        print(f"    [uored] fold {f_i+1}/5 done (AE-INT8 AUC={fold_win_all['AE-INT8'][-1]['auc']:.4f} "
              f"q99_F1={fold_win_all['AE-INT8'][-1]['f1']:.3f} robQ95_F1={fold_win_robust['AE-INT8'][-1]['f1']:.3f} "
              f"robQ95_FPR={fold_win_robust['AE-INT8'][-1]['fpr']:.3f})")

    y_pool = np.concatenate(pooled_labels)
    summary_models = {}
    for mname in MODEL_ORDER:
        sp_arr = np.concatenate(pooled_scores[mname])
        summary_models[mname] = {
            "window_5fold": M.summarize_folds(fold_win_robust[mname]),
            "window_5fold_pooled_q99": M.summarize_folds(fold_win_all[mname]),
            "file_5fold": M.summarize_folds(fold_file_all[mname]),
            "developing_5fold": M.summarize_folds(fold_win_dev[mname]),
            "faulty_5fold": M.summarize_folds(fold_win_flt[mname]),
            "load_matched_400N_5fold": M.summarize_folds(fold_win_400n[mname]),
            "pooled_file_level": M.aggregate_file_level(pooled_files, y_pool, sp_arr, 0.0, pooled_bearings, pooled_groups),
            "bootstrap_ci_by_bearing": M.bootstrap_ci_by_bearing(pooled_bearings, y_pool, sp_arr, 0.0, n_boot=300),
            "snr_sweep_mean": {
                skey: M.summarize_folds(snr_fold_metrics[skey][mname], keys=("auc", "pauc_01", "f1", "recall", "fpr"))
                for skey in snr_fold_metrics
            },
        }

    ae_m = summary_models["AE-INT8"]["window_5fold"]
    ae_f = summary_models["AE-INT8"]["file_5fold"]
    print(f"  done in {time.time() - t0:.1f}s | AE-INT8 5-fold win AUC={ae_m['auc_mean']:.4f}±{ae_m['auc_std']:.4f} "
          f"F1={ae_m['f1_mean']:.4f} FPR={ae_m['fpr_mean']:.4f} | file AUC={ae_f['auc_mean']:.4f}")
    return {
        "protocol": "5fold_cross_bearing_20_independent_bearings",
        "adc_range": adc_range,
        "adc_audit_at_16": ds_base.adc_saturation_report(all_raw_h + all_raw_f, adc_range=16.0),
        "adc_audit_at_configured": ds_base.adc_saturation_report(all_raw_h + all_raw_f, adc_range=adc_range),
        "highfreq_gt6k": {
            "healthy_mean_gt6k": float(np.mean(hf_norm)),
            "faulty_mean_gt6k": float(np.mean(hf_fault)),
        },
        "models": summary_models,
    }


# ----------------------------------------------------------------------------- Benchmark 3 & 4: XJTU-SY 跨轴承 / 跨工况 / 全寿命
def _load_xjtu_segments(data_dir: pathlib.Path, *, healthy_rule: str = "fixed15", channel: str = "horizontal"):
    b_dirs = xjtu_ds.find_bearing_dirs(data_dir)
    sigs_h: dict[str, list[tuple[str, np.ndarray]]] = {}
    sigs_f: dict[str, list[tuple[str, np.ndarray]]] = {}
    raw_h, raw_f = [], []
    hf_h, hf_f = [], []

    for info in xjtu_ds.BEARINGS:
        d = b_dirs[info.bearing_id]
        h_idx = xjtu_ds.healthy_file_indices(info.expected_files, rule=healthy_rule)
        f_idx = xjtu_ds.fault_file_indices(info.expected_files)
        sigs_h[info.bearing_id] = []
        sigs_f[info.bearing_id] = []
        for idx in h_idx:
            raw = xjtu_ds.load_csv_raw(d / f"{idx}.csv", channel=channel)
            if idx == h_idx[0]:
                hf_h.append(ds_base.spectral_power_above_cutoff(raw, fs=xjtu_ds.FS_RAW))
            raw_h.append(raw)
            sigs_h[info.bearing_id].append((f"{info.bearing_id}_h{idx}", ds_base.resample_to_12k(raw, xjtu_ds.RESAMPLE_UP, xjtu_ds.RESAMPLE_DOWN)))
        for idx in f_idx:
            raw = xjtu_ds.load_csv_raw(d / f"{idx}.csv", channel=channel)
            if idx == f_idx[-1]:
                hf_f.append(ds_base.spectral_power_above_cutoff(raw, fs=xjtu_ds.FS_RAW))
            raw_f.append(raw)
            sigs_f[info.bearing_id].append((f"{info.bearing_id}_f{idx}", ds_base.resample_to_12k(raw, xjtu_ds.RESAMPLE_UP, xjtu_ds.RESAMPLE_DOWN)))
    return sigs_h, sigs_f, raw_h, raw_f, hf_h, hf_f


def _run_xjtu_protocol(
    protocol_name: str,
    folds: list[dict[str, Any]],
    sigs_h: dict[str, list[tuple[str, np.ndarray]]],
    sigs_f: dict[str, list[tuple[str, np.ndarray]]],
    *,
    adc_range: float,
    ae_epochs: int,
    cal_epochs: int,
    run_snr: bool = False,
    data_dir: pathlib.Path | None = None,
    track_r2f: bool = False,
) -> dict[str, Any]:
    fold_win: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_robust: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_file: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    pooled_scores: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_ORDER}
    pooled_labels, pooled_bearings, pooled_files, pooled_groups = [], [], [], []
    snr_list: tuple[int | None, ...] = (None, 10, 5, 0) if run_snr else (None,)
    snr_fold_metrics: dict[str, dict[str, list[dict]]] = {
        ("clean" if s is None else f"{s}dB"): {m: [] for m in MODEL_ORDER} for s in snr_list
    }
    r2f_trajectories: dict[str, Any] = {}
    b_dirs = xjtu_ds.find_bearing_dirs(data_dir) if (track_r2f and data_dir is not None) else {}

    def _collect(bids: list[str], src: dict[str, list[tuple[str, np.ndarray]]], hop: int) -> np.ndarray:
        parts = [F.windows(sig, hop) for b in bids for _, sig in src[b]]
        return np.concatenate([p for p in parts if len(p) > 0])

    for f_i, fold in enumerate(folds):
        tr_w = _collect(fold["train_bearings"], sigs_h, 1024)
        va_w = _collect(fold["val_bearings"], sigs_h, 1024)
        cal_groups = [_collect(grp, sigs_h, 1024) for grp in fold["lobo_groups"]]

        models, thresholds, thresholds_robust, cal_scales, mu, inv, ref_rms = _calibrate_and_train_models(
            tr_w, va_w, cal_groups,
            adc_range=adc_range, ae_epochs=ae_epochs, cal_epochs=cal_epochs, seed=SEED + 3000 + f_i * 100,
            include_noisy_in_cal=False,
        )

        te_w_l, te_y_l, te_b_l, te_f_l, te_g_l = [], [], [], [], []
        for bid in fold["test_bearings"]:
            info = xjtu_ds.BEARING_MAP[bid]
            for fid, sig in sigs_h[bid]:
                w = F.windows(sig, 1024)
                te_w_l.append(w)
                te_y_l.append(np.zeros(len(w), dtype=int))
                te_b_l.extend([bid] * len(w))
                te_f_l.extend([fid] * len(w))
                te_g_l.extend(["healthy"] * len(w))
            for fid, sig in sigs_f[bid]:
                w = F.windows(sig, 1024)
                te_w_l.append(w)
                te_y_l.append(np.ones(len(w), dtype=int))
                te_b_l.extend([bid] * len(w))
                te_f_l.extend([fid] * len(w))
                te_g_l.extend([info.fault_element] * len(w))

        te_w = np.concatenate(te_w_l)
        te_y = np.concatenate(te_y_l)
        pooled_labels.append(te_y)
        pooled_bearings.extend(te_b_l)
        pooled_files.extend(te_f_l)
        pooled_groups.extend(te_g_l)

        for snr in snr_list:
            skey = "clean" if snr is None else f"{snr}dB"
            r = np.random.default_rng(SEED + 4000 + f_i * 50 + (0 if snr is None else int((snr + 30) * 10)))
            Z_te = ((T.featurize_int16(T.apply_env(te_w, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
            for mname in MODEL_ORDER:
                sc = models[mname][0](Z_te)
                thr = thresholds[mname]
                thr_r = thresholds_robust[mname]
                m_win_r = M.compute_metrics(te_y, sc, thr_r)
                snr_fold_metrics[skey][mname].append(m_win_r)
                if snr is None:
                    fold_win[mname].append(M.compute_metrics(te_y, sc, thr))
                    fold_win_robust[mname].append(m_win_r)
                    fold_file[mname].append(M.aggregate_file_level(te_f_l, te_y, sc, thr_r, te_b_l, te_g_l))
                    pooled_scores[mname].append((sc - thr_r) / cal_scales[mname])
        print(f"    [{protocol_name}] fold {f_i+1}/{len(folds)} done "
              f"(AE-INT8 AUC={fold_win['AE-INT8'][-1]['auc']:.4f} "
              f"q99_F1={fold_win['AE-INT8'][-1]['f1']:.3f} robQ95_F1={fold_win_robust['AE-INT8'][-1]['f1']:.3f} "
              f"robQ95_FPR={fold_win_robust['AE-INT8'][-1]['fpr']:.3f})")

        # 全寿命退化轨迹追踪（仅使用未见过该轴承的跨轴承模型，采用稳健无监督阈值 robQ95！）
        if track_r2f and b_dirs:
            for bid in fold["test_bearings"]:
                info = xjtu_ds.BEARING_MAP[bid]
                d = b_dirs[bid]
                n_tot = info.expected_files
                if n_tot <= 60:
                    snap_idx = list(range(1, n_tot + 1))
                else:
                    snap_idx = sorted(set(np.linspace(1, n_tot, 60).round().astype(int).tolist()))
                t_pct = [float((idx - 1) / max(1, n_tot - 1)) for idx in snap_idx]
                curves: dict[str, list[float]] = {m: [] for m in ("AE-INT8", "PCA-6", "Time-4D")}
                for idx in snap_idx:
                    sig12 = xjtu_ds.load_csv_12k(d / f"{idx}.csv")
                    w = F.windows(sig12, 1024)
                    Z_s = ((T.featurize_int16(T.apply_env(w, ref_rms, None, adc_range=adc_range)) - mu) * inv).astype(np.float32)
                    for m in curves:
                        curves[m].append(float(np.median(models[m][0](Z_s))))
                summary_r2f = {}
                for m, vals in curves.items():
                    thr_m = thresholds_robust[m]
                    arr = np.array(vals)
                    above = arr > thr_m
                    trig_i = None
                    for k in range(len(above) - 2):
                        if above[k] and above[k + 1] and above[k + 2]:
                            trig_i = k
                            break
                    if trig_i is None and np.any(above):
                        trig_i = int(np.argmax(above))
                    lead_min = float(n_tot - snap_idx[trig_i]) if trig_i is not None else 0.0
                    lead_pct = float(1.0 - t_pct[trig_i]) if trig_i is not None else 0.0
                    early_mask = np.array(t_pct) <= 0.10
                    early_fpr = float(above[early_mask].mean()) if np.any(early_mask) else 0.0
                    rho, _ = scipy.stats.spearmanr(t_pct, arr)
                    summary_r2f[m] = {
                        "threshold": thr_m,
                        "threshold_pooled_q99": thresholds[m],
                        "trigger_file": int(snap_idx[trig_i]) if trig_i is not None else None,
                        "lead_time_min": lead_min,
                        "lead_time_pct": lead_pct,
                        "early_10pct_fpr": early_fpr,
                        "spearman_rho": float(rho) if not np.isnan(rho) else 0.0,
                        "scores": vals,
                    }
                r2f_trajectories[bid] = {
                    "condition": info.condition,
                    "fault_element": info.fault_element,
                    "total_files_min": n_tot,
                    "snap_indices": snap_idx,
                    "life_pct": t_pct,
                    "models": summary_r2f,
                }

    y_pool = np.concatenate(pooled_labels)
    models_out = {}
    for mname in MODEL_ORDER:
        sp_arr = np.concatenate(pooled_scores[mname])
        entry = {
            "window_folds": M.summarize_folds(fold_win_robust[mname]),
            "window_folds_pooled_q99": M.summarize_folds(fold_win[mname]),
            "file_folds": M.summarize_folds(fold_file[mname]),
            "pooled_file_level": M.aggregate_file_level(pooled_files, y_pool, sp_arr, 0.0, pooled_bearings, pooled_groups),
            "bootstrap_ci_by_bearing": M.bootstrap_ci_by_bearing(pooled_bearings, y_pool, sp_arr, 0.0, n_boot=300),
        }
        if run_snr:
            entry["snr_sweep_mean"] = {
                skey: M.summarize_folds(snr_fold_metrics[skey][mname], keys=("auc", "pauc_01", "f1", "recall", "fpr"))
                for skey in snr_fold_metrics
            }
        models_out[mname] = entry

    res: dict[str, Any] = {"protocol": protocol_name, "models": models_out}
    if r2f_trajectories:
        res["run_to_failure"] = r2f_trajectories
    return res


def run_xjtu_benchmarks(data_dir: pathlib.Path, *, ae_epochs: int, cal_epochs: int, adc_range: float = 64.0) -> dict[str, Any]:
    print(f"\n[Benchmark 3 & 4/5] XJTU-SY Cross-Bearing (5-fold) + Cross-Condition (3-fold LOCO) + R2F (ADC ±{adc_range:.0f})...")
    t0 = time.time()
    sigs_h, sigs_f, raw_h, raw_f, hf_h, hf_f = _load_xjtu_segments(data_dir, healthy_rule="fixed15")

    cb = _run_xjtu_protocol(
        "5fold_cross_bearing_15_bearings", xjtu_ds.build_cross_bearing_folds(),
        sigs_h, sigs_f, adc_range=adc_range, ae_epochs=ae_epochs, cal_epochs=cal_epochs,
        run_snr=True, data_dir=data_dir, track_r2f=True,
    )
    cc = _run_xjtu_protocol(
        "3fold_leave_one_condition_out", xjtu_ds.build_cross_condition_folds(),
        sigs_h, sigs_f, adc_range=adc_range, ae_epochs=ae_epochs, cal_epochs=cal_epochs,
        run_snr=False,
    )

    cb_ae = cb["models"]["AE-INT8"]["window_folds"]
    cc_ae = cc["models"]["AE-INT8"]["window_folds"]
    print(f"  done in {time.time() - t0:.1f}s | Cross-Bearing AE-INT8 AUC={cb_ae['auc_mean']:.4f}±{cb_ae['auc_std']:.4f} "
          f"F1={cb_ae['f1_mean']:.4f} FPR={cb_ae['fpr_mean']:.4f} | "
          f"Cross-Cond AUC={cc_ae['auc_mean']:.4f}±{cc_ae['auc_std']:.4f} FPR={cc_ae['fpr_mean']:.4f}")
    return {
        "adc_range": adc_range,
        "adc_audit_at_16": ds_base.adc_saturation_report(raw_h + raw_f, adc_range=16.0),
        "adc_audit_at_configured": ds_base.adc_saturation_report(raw_h + raw_f, adc_range=adc_range),
        "highfreq_gt6k": {
            "healthy_mean_gt6k": float(np.mean(hf_h)),
            "fault_mean_gt6k": float(np.mean(hf_f)),
        },
        "cross_bearing": cb,
        "cross_condition": cc,
    }


# ----------------------------------------------------------------------------- Benchmark 5: NASA IMS 3 折留一试验 + 全寿命追踪
def run_ims_benchmark(data_dir: pathlib.Path, *, ae_epochs: int, cal_epochs: int, adc_range: float = 16.0) -> dict[str, Any]:
    print(f"\n[Benchmark 5/5] NASA IMS 3-Fold Leave-One-Run-Out Natural Failure & R2F Tracking (ADC ±{adc_range:.0f})...")
    t0 = time.time()
    rdirs = ims_ds.find_run_dirs(data_dir)
    manifest = ims_ds.audit_manifest(data_dir)
    assert manifest["complete"], f"incomplete IMS dataset: {manifest}"

    snaps_by_run = {rid: ims_ds.list_snapshots(rdirs[rid]) for rid in ims_ds.RUN_MAP}

    # 加载每组试验的健康早期快照（全部 4 只轴承）与失效轴承末段快照
    run_h_sigs: dict[str, list[tuple[str, str, np.ndarray]]] = {}  # (bearing, fid, sig12)
    run_f_sigs: dict[str, list[tuple[str, str, str, np.ndarray]]] = {}  # (bearing, fid, ftype, sig12)
    raw_h_sample, raw_f_sample, hf_h, hf_f = [], [], [], []

    for spec in ims_ds.RUNS:
        snaps = snaps_by_run[spec.run_id]
        h_idxs = ims_ds.healthy_snapshot_indices(len(snaps))
        f_idxs = ims_ds.fault_snapshot_indices(len(snaps))
        # 每组试验正常段取 30 个均匀快照 × 4 轴承 = 120 文件（1440 个 1024 点窗），兼顾速度与覆盖度
        h_sub = h_idxs[::max(1, len(h_idxs) // 30)][:30]
        f_sub = f_idxs[::max(1, len(f_idxs) // 40)][:40]

        run_h_sigs[spec.run_id] = []
        run_f_sigs[spec.run_id] = []
        for idx in h_sub:
            mat = np.loadtxt(snaps[idx], dtype=np.float64)
            for btag, col in spec.healthy_channels:
                raw = mat[:, col]
                if idx == h_sub[0]:
                    hf_h.append(ds_base.spectral_power_above_cutoff(raw, fs=ims_ds.FS_RAW))
                raw_h_sample.append(raw)
                run_h_sigs[spec.run_id].append((btag, f"{btag}_h{idx}", ds_base.resample_to_12k(raw, ims_ds.RESAMPLE_UP, ims_ds.RESAMPLE_DOWN)))
        for idx in f_sub:
            mat = np.loadtxt(snaps[idx], dtype=np.float64)
            for btag, col, ftype in spec.failing_channels:
                raw = mat[:, col]
                if idx == f_sub[-1]:
                    hf_f.append(ds_base.spectral_power_above_cutoff(raw, fs=ims_ds.FS_RAW))
                raw_f_sample.append(raw)
                run_f_sigs[spec.run_id].append((btag, f"{btag}_f{idx}", ftype, ds_base.resample_to_12k(raw, ims_ds.RESAMPLE_UP, ims_ds.RESAMPLE_DOWN)))

    folds = ims_ds.build_cross_run_folds()
    fold_win: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_win_robust: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    fold_file: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    pooled_scores: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_ORDER}
    pooled_labels, pooled_bearings, pooled_files, pooled_groups = [], [], [], []
    r2f_trajectories: dict[str, Any] = {}

    for f_i, fold in enumerate(folds):
        # 每折从另两组训练试验中按轴承分训练(前3轴承)/早停(第4轴承)与 2 折跨试验标定
        tr_parts, va_parts = [], []
        cal_groups = []
        for tr_rid in fold["train_runs"]:
            spec_tr = ims_ds.RUN_MAP[tr_rid]
            val_btag = spec_tr.healthy_channels[-1][0]
            grp_w = []
            for btag, _, sig in run_h_sigs[tr_rid]:
                w = F.windows(sig, 1024)
                grp_w.append(w)
                if btag == val_btag:
                    va_parts.append(w)
                else:
                    tr_parts.append(w)
            cal_groups.append(np.concatenate(grp_w))

        tr_w = np.concatenate(tr_parts)
        va_w = np.concatenate(va_parts)
        models, thresholds, thresholds_robust, cal_scales, mu, inv, ref_rms = _calibrate_and_train_models(
            tr_w, va_w, cal_groups,
            adc_range=adc_range, ae_epochs=ae_epochs, cal_epochs=cal_epochs, seed=SEED + 5000 + f_i * 100,
            include_noisy_in_cal=False,
        )

        # 测试留出试验：早期健康（全部 4 只轴承） vs 末段失效（失效轴承）
        te_rid = fold["test_run"]
        te_w_l, te_y_l, te_b_l, te_f_l, te_g_l = [], [], [], [], []
        for btag, fid, sig in run_h_sigs[te_rid]:
            w = F.windows(sig, 1024)
            te_w_l.append(w)
            te_y_l.append(np.zeros(len(w), dtype=int))
            te_b_l.extend([btag] * len(w))
            te_f_l.extend([fid] * len(w))
            te_g_l.extend(["healthy"] * len(w))
        for btag, fid, ftype, sig in run_f_sigs[te_rid]:
            w = F.windows(sig, 1024)
            te_w_l.append(w)
            te_y_l.append(np.ones(len(w), dtype=int))
            te_b_l.extend([btag] * len(w))
            te_f_l.extend([fid] * len(w))
            te_g_l.extend([ftype] * len(w))

        te_w = np.concatenate(te_w_l)
        te_y = np.concatenate(te_y_l)
        Z_te = ((T.featurize_int16(T.apply_env(te_w, ref_rms, None, adc_range=adc_range)) - mu) * inv).astype(np.float32)

        pooled_labels.append(te_y)
        pooled_bearings.extend(te_b_l)
        pooled_files.extend(te_f_l)
        pooled_groups.extend(te_g_l)

        for mname in MODEL_ORDER:
            sc = models[mname][0](Z_te)
            thr = thresholds[mname]
            thr_r = thresholds_robust[mname]
            fold_win[mname].append(M.compute_metrics(te_y, sc, thr))
            fold_win_robust[mname].append(M.compute_metrics(te_y, sc, thr_r))
            fold_file[mname].append(M.aggregate_file_level(te_f_l, te_y, sc, thr, te_b_l, te_g_l))
            pooled_scores[mname].append((sc - thr) / cal_scales[mname])

        # 留出试验的失效轴承全寿命追踪（60 个均匀采样点）
        spec_te = ims_ds.RUN_MAP[te_rid]
        snaps_te = snaps_by_run[te_rid]
        n_tot = len(snaps_te)
        snap_idx = sorted(set(np.linspace(0, n_tot - 1, 60).round().astype(int).tolist()))
        t_pct = [float(i / max(1, n_tot - 1)) for i in snap_idx]
        # 一次性读取这 60 个快照以覆盖该试验的所有失效轴承
        snap_mats = [np.loadtxt(snaps_te[i], dtype=np.float64) for i in snap_idx]
        for btag, col, ftype in spec_te.failing_channels:
            curves: dict[str, list[float]] = {m: [] for m in ("AE-INT8", "PCA-6", "Time-4D")}
            for mat in snap_mats:
                sig12 = ds_base.resample_to_12k(mat[:, col], ims_ds.RESAMPLE_UP, ims_ds.RESAMPLE_DOWN)
                w = F.windows(sig12, 1024)
                Z_s = ((T.featurize_int16(T.apply_env(w, ref_rms, None, adc_range=adc_range)) - mu) * inv).astype(np.float32)
                for m in curves:
                    curves[m].append(float(np.median(models[m][0](Z_s))))
            summary_r2f = {}
            for m, vals in curves.items():
                thr_m = thresholds[m]
                arr = np.array(vals)
                above = arr > thr_m
                trig_i = None
                for k in range(len(above) - 2):
                    if above[k] and above[k + 1] and above[k + 2]:
                        trig_i = k
                        break
                if trig_i is None and np.any(above):
                    trig_i = int(np.argmax(above))
                # IMS 每 10 分钟 1 个快照（Set 1 前 43 文件为 5 分钟，整体近似 10 min/snap）
                lead_snaps = int(n_tot - 1 - snap_idx[trig_i]) if trig_i is not None else 0
                lead_pct = float(1.0 - t_pct[trig_i]) if trig_i is not None else 0.0
                early_mask = np.array(t_pct) <= 0.10
                early_fpr = float(above[early_mask].mean()) if np.any(early_mask) else 0.0
                rho, _ = scipy.stats.spearmanr(t_pct, arr)
                summary_r2f[m] = {
                    "threshold": thr_m,
                    "trigger_snapshot": int(snap_idx[trig_i]) if trig_i is not None else None,
                    "lead_snapshots": lead_snaps,
                    "lead_hours_est": round(lead_snaps * 10.0 / 60.0, 1),
                    "lead_time_pct": lead_pct,
                    "early_10pct_fpr": early_fpr,
                    "spearman_rho": float(rho) if not np.isnan(rho) else 0.0,
                    "scores": vals,
                }
            r2f_trajectories[btag] = {
                "run_id": te_rid,
                "fault_type": ftype,
                "total_snapshots": n_tot,
                "snap_indices": snap_idx,
                "life_pct": t_pct,
                "models": summary_r2f,
            }

    y_pool = np.concatenate(pooled_labels)
    models_out = {}
    for mname in MODEL_ORDER:
        sp_arr = np.concatenate(pooled_scores[mname])
        models_out[mname] = {
            "window_3fold": M.summarize_folds(fold_win[mname]),
            "window_3fold_robust": M.summarize_folds(fold_win_robust[mname]),
            "file_3fold": M.summarize_folds(fold_file[mname]),
            "pooled_file_level": M.aggregate_file_level(pooled_files, y_pool, sp_arr, 0.0, pooled_bearings, pooled_groups),
        }

    ae_m = models_out["AE-INT8"]["window_3fold"]
    print(f"  done in {time.time() - t0:.1f}s | AE-INT8 3-fold LORO win AUC={ae_m['auc_mean']:.4f}±{ae_m['auc_std']:.4f} "
          f"F1={ae_m['f1_mean']:.4f} FPR={ae_m['fpr_mean']:.4f}")
    return {
        "protocol": "3fold_leave_one_run_out_natural_failure",
        "adc_range": adc_range,
        "adc_audit": ds_base.adc_saturation_report(raw_h_sample + raw_f_sample, adc_range=adc_range),
        "highfreq_gt6k": {
            "healthy_mean_gt6k": float(np.mean(hf_h)),
            "fault_mean_gt6k": float(np.mean(hf_f)),
        },
        "models": models_out,
        "run_to_failure": r2f_trajectories,
    }


# ----------------------------------------------------------------------------- 5 维消融与敏感性实验
def run_ablations(
    cwru_dir: pathlib.Path,
    uored_dir: pathlib.Path,
    xjtu_dir: pathlib.Path,
    *,
    ae_epochs: int,
    cal_epochs: int,
    part: str = "all",
) -> dict[str, Any]:
    print(f"\n[Ablations:{part}] Running ablation & sensitivity suite...")
    t0 = time.time()
    out: dict[str, Any] = {}

    # --- 准备数据 ---
    cw = cwru_ds.load_leak_free_splits(cwru_dir)
    cw_tr = np.concatenate([F.windows(cw["norm_train"][l], 256) for l in cwru_ds.TRAIN_LOADS])
    cw_va = np.concatenate([F.windows(cw["norm_val"][l], 512) for l in cwru_ds.TRAIN_LOADS])
    cw_cal = [np.concatenate([F.windows(cw["norm_train"][l], 512), F.windows(cw["norm_val"][l], 512)]) for l in cwru_ds.TRAIN_LOADS]
    cw_cl_n = F.windows(cw["norm_cl_test"], 512)
    cw_cl_f = np.concatenate([F.windows(sig, 1024) for sig, _ in cw["cl_fault_sigs"]])

    xj_h, xj_f, _, _, _, _ = _load_xjtu_segments(xjtu_dir, healthy_rule="fixed15")
    xj_fold0 = xjtu_ds.build_cross_bearing_folds()[0]
    xj_tr = np.concatenate([F.windows(s, 1024) for b in xj_fold0["train_bearings"] for _, s in xj_h[b]])
    xj_va = np.concatenate([F.windows(s, 1024) for b in xj_fold0["val_bearings"] for _, s in xj_h[b]])
    xj_cal = [np.concatenate([F.windows(s, 1024) for b in grp for _, s in xj_h[b]]) for grp in xj_fold0["lobo_groups"]]
    xj_te_n = np.concatenate([F.windows(s, 1024) for b in xj_fold0["test_bearings"] for _, s in xj_h[b]])
    xj_te_f = np.concatenate([F.windows(s, 1024) for b in xj_fold0["test_bearings"] for _, s in xj_f[b]])

    uo_fmap = uored_ds.find_files(uored_dir)
    uo_fold0 = uored_ds.build_cross_bearing_folds()[0]
    uo_h_12 = {b.bearing_id: uored_ds.load_signal_12k(uo_fmap[b.healthy_stem]) for b in uored_ds.BEARINGS}
    uo_f_12 = {
        b.bearing_id: [uored_ds.load_signal_12k(uo_fmap[b.developing_stem]), uored_ds.load_signal_12k(uo_fmap[b.faulty_stem])]
        for b in uored_ds.BEARINGS
    }
    uo_tr = np.concatenate([F.windows(uo_h_12[b], 1024) for b in uo_fold0["train_bearings"]])
    uo_va = np.concatenate([F.windows(uo_h_12[b], 1024) for b in uo_fold0["val_bearings"]])
    uo_cal = [np.concatenate([F.windows(uo_h_12[b], 1024) for b in grp]) for grp in uo_fold0["lobo_groups"]]
    uo_te_n = np.concatenate([F.windows(uo_h_12[b], 1024) for b in uo_fold0["test_bearings"]])
    uo_te_f = np.concatenate([F.windows(s, 1024) for b in uo_fold0["test_bearings"] for s in uo_f_12[b]])

    def _eval_pipeline_variant(
        tr_w, va_w, cal_grps, te_n, te_f, *,
        adc_range: float, gain_jitter: float, aug_snrs: tuple[int, ...],
        thr_mode: str, eval_snrs: tuple[int | None, ...], seed_base: int,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed_base)
        ref_rms = float(np.sqrt(np.mean(tr_w.astype(np.float64) ** 2)))
        X_tr = T.make_augmented_features(tr_w, ref_rms, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range)
        X_va = T.make_augmented_features(va_w, ref_rms, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range)
        mu, inv, (Z_tr, Z_va) = _standardize(X_tr, X_va)
        ae = B.AutoencoderPair(n_features=36, bottleneck=6, epochs=ae_epochs, batch_size=256, seed=seed_base).fit(Z_tr, Z_va)

        if thr_mode in ("cross_fold_q99", "robust_lobo_q95", "cross_fold_both"):
            cal_sc = []
            for g_i, ho_w in enumerate(cal_grps):
                oth = np.concatenate([w for j, w in enumerate(cal_grps) if j != g_i])
                rg = float(np.sqrt(np.mean(oth.astype(np.float64) ** 2)))
                Xg_tr = T.make_augmented_features(oth, rg, rng, aug_snrs=aug_snrs, gain_jitter=gain_jitter, adc_range=adc_range)
                ho_parts = [T.featurize_int16(T.apply_env(ho_w, rg, None, adc_range=adc_range))]
                if aug_snrs and eval_snrs != (None,):
                    for snr in aug_snrs:
                        ho_parts.append(T.featurize_int16(T.apply_env(ho_w, rg, snr, rng, adc_range=adc_range)))
                Xg_ho = np.concatenate(ho_parts)
                _, _, (Zg_tr, Zg_ho) = _standardize(Xg_tr, Xg_ho)
                ae_g = B.AutoencoderPair(n_features=36, bottleneck=6, epochs=cal_epochs, batch_size=256, seed=seed_base + 10 + g_i).fit(Zg_tr)
                cal_sc.append(ae_g.score_int8(Zg_ho))
            thr_q99 = float(np.quantile(np.concatenate(cal_sc), T.THRESHOLD_QUANTILE))
            thr_rob = float(np.median([np.quantile(fa, 0.95) for fa in cal_sc]))
            thr = thr_q99 if thr_mode == "cross_fold_q99" else thr_rob
        else:
            X_va_clean = T.featurize_int16(T.apply_env(va_w, ref_rms, None, adc_range=adc_range))
            Z_va_clean = ((X_va_clean - mu) * inv).astype(np.float32)
            thr = float(np.quantile(ae.score_int8(Z_va_clean), T.THRESHOLD_QUANTILE))
            thr_q99, thr_rob = thr, thr

        if thr_mode == "cross_fold_both":
            res_q99: dict[str, Any] = {"threshold_int8": thr_q99, "eval": {}}
            res_rob: dict[str, Any] = {"threshold_int8": thr_rob, "eval": {}}
            for snr in eval_snrs:
                skey = "clean" if snr is None else f"{snr}dB"
                r = np.random.default_rng(seed_base + 700 + (0 if snr is None else int((snr + 30) * 10)))
                Zn = ((T.featurize_int16(T.apply_env(te_n, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
                Zf = ((T.featurize_int16(T.apply_env(te_f, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
                Z = np.concatenate([Zn, Zf])
                y = np.concatenate([np.zeros(len(Zn)), np.ones(len(Zf))]).astype(int)
                sc = ae.score_int8(Z)
                res_q99["eval"][skey] = M.compute_metrics(y, sc, thr_q99)
                res_rob["eval"][skey] = M.compute_metrics(y, sc, thr_rob)
            return {"q99": res_q99, "rob": res_rob}

        res = {"threshold_int8": thr, "eval": {}}
        for snr in eval_snrs:
            skey = "clean" if snr is None else f"{snr}dB"
            r = np.random.default_rng(seed_base + 700 + (0 if snr is None else int((snr + 30) * 10)))
            Zn = ((T.featurize_int16(T.apply_env(te_n, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
            Zf = ((T.featurize_int16(T.apply_env(te_f, ref_rms, snr, r, adc_range=adc_range)) - mu) * inv).astype(np.float32)
            Z = np.concatenate([Zn, Zf])
            y = np.concatenate([np.zeros(len(Zn)), np.ones(len(Zf))]).astype(int)
            res["eval"][skey] = M.compute_metrics(y, ae.score_int8(Z), thr)
        return res

    if part in ("all", "p1"):
        # =====================================================================
        # 消融 1：训练增强与跨折阈值标定消融（A0 -> A1 -> A2 -> A3 -> A4）
        # A3 与 A4 共享同一批训练好的全量 AE 与跨折标定得分，实现 100% 受控阈值对比
        # =====================================================================
        variants = [
            ("A0_clean_indomain_q99",     0.0,  (),           "indomain_q99"),
            ("A1_gain_jitter_indomain",   0.12, (),           "indomain_q99"),
            ("A2_noise_aug_indomain",     0.12, (15, 10, 5),  "indomain_q99"),
            ("A3_A4_cross_fold",          0.12, (15, 10, 5),  "cross_fold_both"),
        ]
        out["pipeline_ablation"] = {"cwru_3hp": {}, "xjtu_cross_bearing": {}, "uored_cross_bearing": {}}
        for vname, gj, snrs, tmode in variants:
            r_cw = _eval_pipeline_variant(
                cw_tr, cw_va, cw_cal, cw_cl_n, cw_cl_f,
                adc_range=16.0, gain_jitter=gj, aug_snrs=snrs, thr_mode=tmode,
                eval_snrs=(None, 5, 0, -3), seed_base=SEED + 6000,
            )
            r_xj = _eval_pipeline_variant(
                xj_tr, xj_va, xj_cal, xj_te_n, xj_te_f,
                adc_range=64.0, gain_jitter=gj, aug_snrs=snrs, thr_mode=tmode,
                eval_snrs=(None,), seed_base=SEED + 6100,
            )
            r_uo = _eval_pipeline_variant(
                uo_tr, uo_va, uo_cal, uo_te_n, uo_te_f,
                adc_range=256.0, gain_jitter=gj, aug_snrs=snrs, thr_mode=tmode,
                eval_snrs=(None,), seed_base=SEED + 6200,
            )
            if tmode == "cross_fold_both":
                for ds_k, r_pair in (("cwru_3hp", r_cw), ("xjtu_cross_bearing", r_xj), ("uored_cross_bearing", r_uo)):
                    out["pipeline_ablation"][ds_k]["A3_full_cross_fold_q99"] = r_pair["q99"]
                    out["pipeline_ablation"][ds_k]["A4_full_robust_lobo_q95"] = r_pair["rob"]
            else:
                out["pipeline_ablation"]["cwru_3hp"][vname] = r_cw
                out["pipeline_ablation"]["xjtu_cross_bearing"][vname] = r_xj
                out["pipeline_ablation"]["uored_cross_bearing"][vname] = r_uo
            print(f"    [abl_p1] pipeline {vname} done")

    if part in ("all", "adc"):
        # =====================================================================
        # 消融 3：ADC 满量程动态范围敏感性（±16 固定 vs 适配满量程）
        # =====================================================================
        out["adc_range_sensitivity"] = {
            "uored_fold0": {
                "adc_16_fixed": _eval_pipeline_variant(
                    uo_tr, uo_va, uo_cal, uo_te_n, uo_te_f,
                    adc_range=16.0, gain_jitter=0.12, aug_snrs=(15, 10, 5), thr_mode="robust_lobo_q95",
                    eval_snrs=(None,), seed_base=SEED + 7500,
                ),
                "adc_256_calibrated": _eval_pipeline_variant(
                    uo_tr, uo_va, uo_cal, uo_te_n, uo_te_f,
                    adc_range=256.0, gain_jitter=0.12, aug_snrs=(15, 10, 5), thr_mode="robust_lobo_q95",
                    eval_snrs=(None,), seed_base=SEED + 7500,
                ),
            },
            "xjtu_fold0": {
                "adc_16_fixed": _eval_pipeline_variant(
                    xj_tr, xj_va, xj_cal, xj_te_n, xj_te_f,
                    adc_range=16.0, gain_jitter=0.12, aug_snrs=(15, 10, 5), thr_mode="robust_lobo_q95",
                    eval_snrs=(None,), seed_base=SEED + 7600,
                ),
                "adc_64_calibrated": _eval_pipeline_variant(
                    xj_tr, xj_va, xj_cal, xj_te_n, xj_te_f,
                    adc_range=64.0, gain_jitter=0.12, aug_snrs=(15, 10, 5), thr_mode="robust_lobo_q95",
                    eval_snrs=(None,), seed_base=SEED + 7600,
                ),
            },
        }
        print("    [abl_adc] adc_range_sensitivity done")

    if part in ("all", "feat"):
        # =====================================================================
        # 消融 2：特征模态 + >6 kHz 包络敏感性分析（回答调研报告 5.4.5）
        # =====================================================================
        def _eval_feature_subsets(
            X_tr_full: np.ndarray, X_va_full: np.ndarray,
            cal_X_groups: list[np.ndarray],
            X_te_n_full: np.ndarray, X_te_f_full: np.ndarray,
            seed_base: int,
        ) -> dict[str, Any]:
            subsets = {
                "Time-4D":           list(range(0, 4)),
                "FFT-32":            list(range(4, 36)),
                "Full-36 (MCU)":     list(range(0, 36)),
                "Full-36 + HF-Env2": list(range(0, X_tr_full.shape[1])),
            }
            sub_out = {}
            for sname, cols in subsets.items():
                cal_sc = []
                for g_i, Xho in enumerate(cal_X_groups):
                    Xoth = np.concatenate([x[:, cols] for j, x in enumerate(cal_X_groups) if j != g_i])
                    _, _, (Zg_tr, Zg_ho) = _standardize(Xoth, Xho[:, cols])
                    bn = min(6, max(2, len(cols) // 2))
                    ae_g = B.AutoencoderPair(n_features=len(cols), bottleneck=bn, epochs=cal_epochs, batch_size=256, seed=seed_base + g_i).fit(Zg_tr)
                    cal_sc.append(ae_g.score_int8(Zg_ho))
                thr = float(np.median([np.quantile(fa, 0.95) for fa in cal_sc]))
                mu, inv, (Z_tr, Z_va, Z_tn, Z_tf) = _standardize(
                    X_tr_full[:, cols], X_va_full[:, cols], X_te_n_full[:, cols], X_te_f_full[:, cols]
                )
                bn = min(6, max(2, len(cols) // 2))
                ae = B.AutoencoderPair(n_features=len(cols), bottleneck=bn, epochs=ae_epochs, batch_size=256, seed=seed_base + 99).fit(Z_tr, Z_va)
                Z_te = np.concatenate([Z_tn, Z_tf])
                y_te = np.concatenate([np.zeros(len(Z_tn)), np.ones(len(Z_tf))]).astype(int)
                sub_out[sname] = {
                    "n_features": len(cols),
                    "fp32": M.compute_metrics(y_te, ae.score_fp32(Z_te), thr),
                    "int8": M.compute_metrics(y_te, ae.score_int8(Z_te), thr),
                }
            return sub_out

        def _build_38_uored(bids: list[str], state: str) -> np.ndarray:
            rows = []
            for bid in bids:
                b = uored_ds.BEARING_MAP[bid]
                stems = [b.healthy_stem] if state == "healthy" else [b.developing_stem, b.faulty_stem]
                for st in stems:
                    raw = uored_ds.load_raw_accel(uo_fmap[st])
                    s12 = ds_base.resample_to_12k(raw, uored_ds.RESAMPLE_UP, uored_ds.RESAMPLE_DOWN, trim_windows=uored_ds.TRIM_WINDOWS)
                    w = F.windows(s12, 1024)
                    f36 = T.featurize_int16(F.to_int16(w, adc_range=256.0))
                    f2 = ds_base.extract_highfreq_envelope_features(
                        raw, uored_ds.FS_RAW, uored_ds.RESAMPLE_UP, uored_ds.RESAMPLE_DOWN,
                        hop=1024, trim_windows=uored_ds.TRIM_WINDOWS,
                    )
                    n = min(len(f36), len(f2))
                    rows.append(np.concatenate([f36[:n], f2[:n]], axis=1))
            return np.concatenate(rows)

        def _build_38_xjtu(bids: list[str], state: str) -> np.ndarray:
            b_dirs = xjtu_ds.find_bearing_dirs(xjtu_dir)
            rows = []
            for bid in bids:
                info = xjtu_ds.BEARING_MAP[bid]
                d = b_dirs[bid]
                idxs = xjtu_ds.healthy_file_indices(info.expected_files) if state == "healthy" else xjtu_ds.fault_file_indices(info.expected_files)
                for idx in idxs:
                    raw = xjtu_ds.load_csv_raw(d / f"{idx}.csv")
                    s12 = ds_base.resample_to_12k(raw, xjtu_ds.RESAMPLE_UP, xjtu_ds.RESAMPLE_DOWN)
                    w = F.windows(s12, 1024)
                    f36 = T.featurize_int16(F.to_int16(w, adc_range=64.0))
                    f2 = ds_base.extract_highfreq_envelope_features(
                        raw, xjtu_ds.FS_RAW, xjtu_ds.RESAMPLE_UP, xjtu_ds.RESAMPLE_DOWN, hop=1024,
                    )
                    n = min(len(f36), len(f2))
                    rows.append(np.concatenate([f36[:n], f2[:n]], axis=1))
            return np.concatenate(rows)

        out["feature_and_6khz_ablation"] = {
            "uored_cross_bearing_fold0": _eval_feature_subsets(
                _build_38_uored(uo_fold0["train_bearings"], "healthy"),
                _build_38_uored(uo_fold0["val_bearings"], "healthy"),
                [_build_38_uored(grp, "healthy") for grp in uo_fold0["lobo_groups"]],
                _build_38_uored(uo_fold0["test_bearings"], "healthy"),
                _build_38_uored(uo_fold0["test_bearings"], "fault"),
                seed_base=SEED + 7000,
            ),
            "xjtu_cross_bearing_fold0": _eval_feature_subsets(
                _build_38_xjtu(xj_fold0["train_bearings"], "healthy"),
                _build_38_xjtu(xj_fold0["val_bearings"], "healthy"),
                [_build_38_xjtu(grp, "healthy") for grp in xj_fold0["lobo_groups"]],
                _build_38_xjtu(xj_fold0["test_bearings"], "healthy"),
                _build_38_xjtu(xj_fold0["test_bearings"], "fault"),
                seed_base=SEED + 7100,
            ),
        }
        print("    [abl_feat] feature_and_6khz_ablation done")

    if part in ("all", "bn"):
        # =====================================================================
        # 消融 4：自编码器瓶颈容量与模型体积/精度权衡（bottleneck = 3 / 6 / 12）
        # =====================================================================
        out["bottleneck_ablation"] = {}
        for bn in (3, 6, 12):
            bn_res = {}
            for dname, tr_w, va_w, cal_g, te_n, te_f, adc_r, snr_eval in [
                ("cwru_3hp_0dB", cw_tr, cw_va, cw_cal, cw_cl_n, cw_cl_f, 16.0, 0),
                ("xjtu_cb_fold0", xj_tr, xj_va, xj_cal, xj_te_n, xj_te_f, 64.0, None),
                ("uored_cb_fold0", uo_tr, uo_va, uo_cal, uo_te_n, uo_te_f, 256.0, None),
            ]:
                rng = np.random.default_rng(SEED + 8000 + bn)
                cal_sc = []
                for g_i, ho_w in enumerate(cal_g):
                    oth = np.concatenate([w for j, w in enumerate(cal_g) if j != g_i])
                    rg = float(np.sqrt(np.mean(oth.astype(np.float64) ** 2)))
                    Xg_tr = T.make_augmented_features(oth, rg, rng, adc_range=adc_r)
                    ho_p = [T.featurize_int16(T.apply_env(ho_w, rg, None, adc_range=adc_r))]
                    if snr_eval is not None:
                        for s in T.AUG_SNRS:
                            ho_p.append(T.featurize_int16(T.apply_env(ho_w, rg, s, rng, adc_range=adc_r)))
                    Xg_ho = np.concatenate(ho_p)
                    _, _, (Zg_tr, Zg_ho) = _standardize(Xg_tr, Xg_ho)
                    ae_g = B.AutoencoderPair(n_features=36, bottleneck=bn, epochs=cal_epochs, batch_size=256, seed=SEED + 8000 + bn * 10 + g_i).fit(Zg_tr)
                    cal_sc.append(ae_g.score_int8(Zg_ho))
                thr = float(np.median([np.quantile(fa, 0.95) for fa in cal_sc]))

                ref_r = float(np.sqrt(np.mean(tr_w.astype(np.float64) ** 2)))
                X_tr = T.make_augmented_features(tr_w, ref_r, rng, adc_range=adc_r)
                X_va = T.make_augmented_features(va_w, ref_r, rng, adc_range=adc_r)
                mu, inv, (Z_tr, Z_va) = _standardize(X_tr, X_va)
                ae = B.AutoencoderPair(n_features=36, bottleneck=bn, epochs=ae_epochs, batch_size=256, seed=SEED + 8500 + bn).fit(Z_tr, Z_va)
                r_ev = np.random.default_rng(SEED + 8900)
                Zn = ((T.featurize_int16(T.apply_env(te_n, ref_r, snr_eval, r_ev, adc_range=adc_r)) - mu) * inv).astype(np.float32)
                Zf = ((T.featurize_int16(T.apply_env(te_f, ref_r, snr_eval, r_ev, adc_range=adc_r)) - mu) * inv).astype(np.float32)
                Z = np.concatenate([Zn, Zf])
                y = np.concatenate([np.zeros(len(Zn)), np.ones(len(Zf))]).astype(int)
                bn_res[dname] = {
                    "int8": M.compute_metrics(y, ae.score_int8(Z), thr),
                    "footprint": ae.footprint_int8(),
                }
            out["bottleneck_ablation"][f"b{bn}"] = bn_res
        print("    [abl_bn] bottleneck_ablation done")

    if part in ("all", "rule"):
        # =====================================================================
        # 消融 5：XJTU-SY 正常段事前规则敏感性（fixed15 vs pct10）
        # =====================================================================
        xj_h_p10, xj_f_p10, _, _, _, _ = _load_xjtu_segments(xjtu_dir, healthy_rule="pct10")
        cb_p10 = _run_xjtu_protocol(
            "xjtu_pct10_sensitivity", xjtu_ds.build_cross_bearing_folds(),
            xj_h_p10, xj_f_p10, adc_range=64.0, ae_epochs=ae_epochs, cal_epochs=cal_epochs,
            run_snr=False,
        )
        out["xjtu_healthy_rule_sensitivity"] = {
            "pct10_AE_INT8": cb_p10["models"]["AE-INT8"]["window_folds"],
            "pct10_AE_INT8_pooled_q99": cb_p10["models"]["AE-INT8"]["window_folds_pooled_q99"],
            "pct10_AE_INT8_file": cb_p10["models"]["AE-INT8"]["file_folds"],
            "pct10_PCA6": cb_p10["models"]["PCA-6"]["window_folds"],
        }

    print(f"  [Ablations:{part}] done in {time.time() - t0:.1f}s")
    return out


# ----------------------------------------------------------------------------- 主入口
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cwru", type=pathlib.Path, required=True)
    ap.add_argument("--uored", type=pathlib.Path, required=True)
    ap.add_argument("--xjtu", type=pathlib.Path, required=True)
    ap.add_argument("--ims", type=pathlib.Path, required=True)
    ap.add_argument(
        "--stage",
        choices=("all", "cwru", "uored", "xjtu", "xjtu_cb", "xjtu_cc", "ims", "ablations", "abl_p1", "abl_adc", "abl_feat", "abl_bn", "abl_rule", "merge"),
        default="all",
    )
    ap.add_argument("--parts-dir", type=pathlib.Path, default=pathlib.Path("/tmp/virtedge_bench_parts"))
    ap.add_argument("--ae-epochs", type=int, default=90)
    ap.add_argument("--cal-epochs", type=int, default=60)
    ap.add_argument("--out", type=pathlib.Path, default=T.DEFAULT_ART / "benchmark_results.json")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    stages = ("cwru", "uored", "xjtu_cb", "xjtu_cc", "ims", "abl_p1", "abl_adc", "abl_feat", "abl_bn", "abl_rule") if args.stage == "all" else (
        () if args.stage == "merge" else (args.stage,)
    )

    for st in stages:
        t_st = time.time()
        if st == "cwru":
            part = run_cwru_benchmark(args.cwru, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs)
        elif st == "uored":
            part = run_uored_benchmark(args.uored, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs)
        elif st == "xjtu":
            part = run_xjtu_benchmarks(args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs)
        elif st == "xjtu_cb":
            print("\n[Benchmark 3/5] XJTU-SY Cross-Bearing (5-fold) + R2F (ADC ±64)...")
            sigs_h, sigs_f, raw_h, raw_f, hf_h, hf_f = _load_xjtu_segments(args.xjtu, healthy_rule="fixed15")
            cb = _run_xjtu_protocol(
                "5fold_cross_bearing_15_bearings", xjtu_ds.build_cross_bearing_folds(),
                sigs_h, sigs_f, adc_range=64.0, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs,
                run_snr=True, data_dir=args.xjtu, track_r2f=True,
            )
            part = {
                "adc_range": 64.0,
                "adc_audit_at_16": ds_base.adc_saturation_report(raw_h + raw_f, adc_range=16.0),
                "adc_audit_at_configured": ds_base.adc_saturation_report(raw_h + raw_f, adc_range=64.0),
                "highfreq_gt6k": {"healthy_mean_gt6k": float(np.mean(hf_h)), "fault_mean_gt6k": float(np.mean(hf_f))},
                "cross_bearing": cb,
            }
        elif st == "xjtu_cc":
            print("\n[Benchmark 4/5] XJTU-SY Cross-Condition (3-fold LOCO, ADC ±64)...")
            sigs_h, sigs_f, _, _, _, _ = _load_xjtu_segments(args.xjtu, healthy_rule="fixed15")
            part = _run_xjtu_protocol(
                "3fold_leave_one_condition_out", xjtu_ds.build_cross_condition_folds(),
                sigs_h, sigs_f, adc_range=64.0, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs,
                run_snr=False,
            )
        elif st == "ims":
            part = run_ims_benchmark(args.ims, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs)
        elif st == "ablations":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs)
        elif st == "abl_p1":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs, part="p1")
        elif st == "abl_adc":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs, part="adc")
        elif st == "abl_feat":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs, part="feat")
        elif st == "abl_bn":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs, part="bn")
        elif st == "abl_rule":
            part = run_ablations(args.cwru, args.uored, args.xjtu, ae_epochs=args.ae_epochs, cal_epochs=args.cal_epochs, part="rule")
        else:
            raise ValueError(st)
        part["stage_elapsed_sec"] = round(time.time() - t_st, 1)
        p_path = args.parts_dir / f"{st}.json"
        p_path.write_text(json.dumps(part, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  [saved checkpoint] {p_path} ({part['stage_elapsed_sec']:.1f}s)")

    if args.stage in ("all", "merge"):
        stage_secs: dict[str, float] = {}

        def _load(name: str) -> dict:
            p = args.parts_dir / f"{name}.json"
            if not p.exists():
                raise FileNotFoundError(f"missing benchmark stage checkpoint: {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            if "stage_elapsed_sec" in data:
                stage_secs[name] = float(data.pop("stage_elapsed_sec"))
            return data

        if (args.parts_dir / "xjtu.json").exists():
            xjtu_merged = _load("xjtu")
        else:
            xjtu_merged = _load("xjtu_cb")
            xjtu_merged["cross_condition"] = _load("xjtu_cc")

        if (args.parts_dir / "ablations.json").exists():
            abl_merged = _load("ablations")
        else:
            abl_merged = {}
            for sub in ("abl_p1", "abl_adc", "abl_feat", "abl_bn", "abl_rule"):
                abl_merged.update(_load(sub))

        cwru_d = _load("cwru")
        uored_d = _load("uored")
        ims_d = _load("ims")
        total_sec = round(sum(stage_secs.values()), 1) if stage_secs else round(time.time() - t_all, 1)
        results: dict[str, Any] = {
            "seed": SEED,
            "model_order": list(MODEL_ORDER),
            "cwru": cwru_d,
            "uored": uored_d,
            "xjtu": xjtu_merged,
            "ims": ims_d,
            "ablations": abl_merged,
            "stage_elapsed_sec": stage_secs,
            "elapsed_sec": total_sec,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== ALL BENCHMARKS MERGED -> {args.out} (elapsed={total_sec}s) ===")


if __name__ == "__main__":
    main()
