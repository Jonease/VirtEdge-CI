#!/usr/bin/env python3
"""Generate publication-quality comparative benchmark & ablation charts from benchmark_results.json."""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Clean modern engineering palette
PALETTE = {
    "Time-4D":        "#8b949e",
    "PCA-6":          "#58a6ff",
    "Mahalanobis-36": "#d29922",
    "IForest-100":    "#a371f7",
    "OC-SVM(RBF)":    "#f778ba",
    "AE-FP32":        "#3fb950",
    "AE-INT8":        "#ff6b35",
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfc",
    "axes.edgecolor": "#d0d7de",
    "axes.grid": True,
    "grid.color": "#e5e9ef",
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#d0d7de",
})


def plot_fig1_multi_dataset(res: dict, out_dir: pathlib.Path) -> None:
    models = res["model_order"]
    protocols = [
        ("CWRU 3hp\n(0 dB SNR)",      lambda m: (res["cwru"]["snr_sweep"]["0dB"][m]["auc"], 0.0,
                                                 res["cwru"]["snr_sweep"]["0dB"][m]["f1"], 0.0,
                                                 res["cwru"]["snr_sweep"]["0dB"][m]["fpr"])),
        ("UORED-VAFCLS\n(5-Fold CB)", lambda m: (res["uored"]["models"][m]["window_5fold"]["auc_mean"],
                                                 res["uored"]["models"][m]["window_5fold"]["auc_std"],
                                                 res["uored"]["models"][m]["window_5fold"]["f1_mean"],
                                                 res["uored"]["models"][m]["window_5fold"]["f1_std"],
                                                 res["uored"]["models"][m]["window_5fold"]["fpr_mean"])),
        ("XJTU-SY\n(5-Fold CB)",      lambda m: (res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["auc_mean"],
                                                 res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["auc_std"],
                                                 res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["f1_mean"],
                                                 res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["f1_std"],
                                                 res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["fpr_mean"])),
        ("XJTU-SY\n(3-Fold LOCO)",    lambda m: (res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["auc_mean"],
                                                 res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["auc_std"],
                                                 res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["f1_mean"],
                                                 res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["f1_std"],
                                                 res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["fpr_mean"])),
        ("NASA IMS\n(3-Fold LORO)",   lambda m: (res["ims"]["models"][m]["window_3fold"]["auc_mean"],
                                                 res["ims"]["models"][m]["window_3fold"]["auc_std"],
                                                 res["ims"]["models"][m]["window_3fold"]["f1_mean"],
                                                 res["ims"]["models"][m]["window_3fold"]["f1_std"],
                                                 res["ims"]["models"][m]["window_3fold"]["fpr_mean"])),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.2), sharex=True)
    x = np.arange(len(protocols))
    w = 0.115
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2.0) * w

    for m_i, m in enumerate(models):
        vals = [fn(m) for _, fn in protocols]
        aucs = [v[0] for v in vals]
        auc_sd = [v[1] for v in vals]
        f1s = [v[2] for v in vals]
        f1_sd = [v[3] for v in vals]
        fprs = [v[4] * 100.0 for v in vals]
        edge = "#111111" if m == "AE-INT8" else "none"
        lw = 1.4 if m == "AE-INT8" else 0.0

        axes[0].bar(x + offsets[m_i], aucs, width=w, yerr=auc_sd, capsize=2,
                    color=PALETTE[m], edgecolor=edge, linewidth=lw, label=m, error_kw={"lw": 0.9})
        axes[1].bar(x + offsets[m_i], f1s, width=w, yerr=f1_sd, capsize=2,
                    color=PALETTE[m], edgecolor=edge, linewidth=lw, error_kw={"lw": 0.9})
        axes[2].bar(x + offsets[m_i], fprs, width=w,
                    color=PALETTE[m], edgecolor=edge, linewidth=lw)

    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_ylim(0.45, 1.06)
    axes[0].set_title("Multi-Dataset Unsupervised Anomaly Detection Benchmark (Zero-Leakage Cross-Domain / Cross-Bearing Protocols)")
    axes[0].legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.24), fontsize=9)

    axes[1].set_ylabel("F1 Score (Unsupervised Cross-Fold)")
    axes[1].set_ylim(0.0, 1.08)

    axes[2].set_ylabel("False Positive Rate (%)")
    axes[2].set_ylim(0.0, min(105.0, max(25.0, axes[2].get_ylim()[1] * 1.1)))
    axes[2].axhline(5.0, color="#cf222e", linestyle=":", linewidth=1.2, label="5% FPR reference")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([p[0] for p in protocols], fontsize=10, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig1_multi_dataset_comparison.png", dpi=180)
    plt.close(fig)


def plot_fig2_snr_curves(
    res: dict, out_dir: pathlib.Path, metrics: dict | None = None
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    focus_models = ("Time-4D", "PCA-6", "Mahalanobis-36", "IForest-100", "OC-SVM(RBF)", "AE-FP32", "AE-INT8")

    lut_sweep = (metrics or {}).get("cross_load_3hp_snr_sweep", {})
    has_lut = bool(lut_sweep) and all(
        "int8_snr_lut" in lut_sweep.get(s, {})
        for s in ("clean", "15dB", "10dB", "5dB", "0dB", "-3dB", "-6dB", "-9dB")
    )
    lut_color = "#0e7490"

    # Panel 1: CWRU 3hp F1 vs SNR
    cw_snrs = ["clean", "15dB", "10dB", "5dB", "0dB", "-3dB", "-6dB", "-9dB"]
    x_cw = np.arange(len(cw_snrs))
    for m in focus_models:
        ys = [res["cwru"]["snr_sweep"][s][m]["f1"] for s in cw_snrs]
        ls = "-" if "AE" in m else "--"
        lw = 2.4 if m == "AE-INT8" else (1.8 if m == "AE-FP32" else 1.35)
        mk = "o" if m == "AE-INT8" else ("s" if m == "AE-FP32" else "^")
        lbl = "AE-INT8 (static)" if (m == "AE-INT8" and has_lut) else m
        axes[0].plot(x_cw, ys, marker=mk, linestyle=ls, linewidth=lw, color=PALETTE[m], label=lbl, markersize=5)
    if has_lut:
        ys_lut_f1 = [lut_sweep[s]["int8_snr_lut"]["f1"] for s in cw_snrs]
        axes[0].plot(
            x_cw, ys_lut_f1, marker="D", linestyle="-", linewidth=2.6, color=lut_color,
            markeredgecolor="#ffffff", markeredgewidth=0.7, markersize=5.8, zorder=6,
            label="AE-INT8 + SNR LUT",
        )
        axes[0].axvspan(5.5, 6.5, color="#e0f2fe", alpha=0.60, label="SNR LUT ext. (-6 dB)")
        axes[0].axvspan(6.5, 7.3, color="#ffebe9", alpha=0.72, label="INT8 sat. (≤ -9 dB)")
        axes[0].text(
            0.04, 0.10,
            "On-chip SNR LUT @ -6 dB:\nF1: 0.900 → 0.998\n(same INT8 weights)",
            transform=axes[0].transAxes, fontsize=8.4, fontweight="bold", color="#0c4a6e",
            bbox={"boxstyle": "round,pad=0.35", "fc": "#f0f9ff", "ec": lut_color, "alpha": 0.95},
        )
    else:
        axes[0].axvspan(5.5, 7.3, color="#ffebe9", alpha=0.65, label="INT8 input saturation")
    axes[0].set_title("CWRU 3 hp Cross-Load: F1 vs SNR")
    axes[0].set_xticks(x_cw)
    axes[0].set_xticklabels(cw_snrs, rotation=25)
    axes[0].set_ylabel("F1 Score (Unsupervised LOLO q99)")
    axes[0].set_ylim(0.0, 1.06)

    # Panel 2: CWRU 3hp FPR vs SNR
    for m in focus_models:
        ys = [res["cwru"]["snr_sweep"][s][m]["fpr"] * 100.0 for s in cw_snrs]
        ls = "-" if "AE" in m else "--"
        lw = 2.4 if m == "AE-INT8" else (1.8 if m == "AE-FP32" else 1.35)
        mk = "o" if m == "AE-INT8" else ("s" if m == "AE-FP32" else "^")
        axes[1].plot(x_cw, ys, marker=mk, linestyle=ls, linewidth=lw, color=PALETTE[m], markersize=5)
    if has_lut:
        ys_lut_fpr = [lut_sweep[s]["int8_snr_lut"]["fpr"] * 100.0 for s in cw_snrs]
        axes[1].plot(
            x_cw, ys_lut_fpr, marker="D", linestyle="-", linewidth=2.6, color=lut_color,
            markeredgecolor="#ffffff", markeredgewidth=0.7, markersize=5.8, zorder=6,
        )
        axes[1].axvspan(5.5, 6.5, color="#e0f2fe", alpha=0.60)
        axes[1].axvspan(6.5, 7.3, color="#ffebe9", alpha=0.72)
        axes[1].text(
            0.04, 0.56,
            "On-chip SNR LUT @ -6 dB:\nFPR: 100.0% → 0.85%\n(0 extra FFT, 6-bin LUT)",
            transform=axes[1].transAxes, fontsize=8.4, fontweight="bold", color="#0c4a6e",
            bbox={"boxstyle": "round,pad=0.35", "fc": "#f0f9ff", "ec": lut_color, "alpha": 0.95},
        )
    else:
        axes[1].axvspan(5.5, 7.3, color="#ffebe9", alpha=0.65)
    axes[1].set_title("CWRU 3 hp Cross-Load: FPR (%) vs SNR")
    axes[1].set_xticks(x_cw)
    axes[1].set_xticklabels(cw_snrs, rotation=25)
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].set_ylim(-3, 106)

    # Panel 3: XJTU-SY Cross-Bearing AUC vs SNR
    xj_snrs = ["clean", "10dB", "5dB", "0dB"]
    x_xj = np.arange(len(xj_snrs))
    for m in focus_models:
        ys = [res["xjtu"]["cross_bearing"]["models"][m]["snr_sweep_mean"][s]["auc_mean"] for s in xj_snrs]
        ls = "-" if "AE" in m else "--"
        lw = 2.4 if m == "AE-INT8" else (1.8 if m == "AE-FP32" else 1.35)
        mk = "o" if m == "AE-INT8" else ("s" if m == "AE-FP32" else "^")
        axes[2].plot(x_xj, ys, marker=mk, linestyle=ls, linewidth=lw, color=PALETTE[m], markersize=5)
    axes[2].set_title("XJTU-SY 5-Fold Cross-Bearing: AUC vs SNR")
    axes[2].set_xticks(x_xj)
    axes[2].set_xticklabels(xj_snrs)
    axes[2].set_ylabel("Mean ROC-AUC (5-Fold)")
    axes[2].set_ylim(0.50, 1.03)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=(5 if has_lut else 4), loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_dir / "fig2_snr_robustness_and_quant.png", dpi=180)
    plt.close(fig)


def plot_fig3_ablations(res: dict, out_dir: pathlib.Path) -> None:
    abl = res["ablations"]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))

    stages = [
        ("A0_clean_indomain_q99",    "A0: Clean\nIn-dom q99"),
        ("A1_gain_jitter_indomain",  "A1: +Gain\nIn-dom q99"),
        ("A2_noise_aug_indomain",    "A2: +Noise\nIn-dom q99"),
        ("A3_full_cross_fold_q99",   "A3: +Cross\nPooled q99"),
        ("A4_full_robust_lobo_q95",  "A4: +Robust\nLOBO q95"),
    ]
    x = np.arange(len(stages))
    w = 0.25
    ds_specs = [
        ("cwru_3hp",            "CWRU 3 hp (clean)",      "#ff6b35"),
        ("xjtu_cross_bearing",  "XJTU-SY Cross-Bearing",  "#58a6ff"),
        ("uored_cross_bearing", "UORED Cross-Bearing",    "#3fb950"),
    ]

    # (a) Top-left: Pipeline ablation FPR (%)
    ax = axes[0, 0]
    for i, (key, label, col) in enumerate(ds_specs):
        fprs = [abl["pipeline_ablation"][key][sk]["eval"]["clean"]["fpr"] * 100.0 for sk, _ in stages]
        ax.bar(x + (i - 1) * w, fprs, width=w, color=col, label=label)
        for xi, val in zip(x + (i - 1) * w, fprs):
            ax.text(xi, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_title("(a) Pipeline & Threshold Ablation: FPR (%) Under Shift")
    ax.set_ylabel("FPR (%) — Lower is Better")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in stages], fontsize=8.5)
    ax.set_ylim(0, 116)
    ax.legend(loc="upper right", fontsize=8.5)

    # (b) Top-right: Pipeline ablation F1
    ax = axes[0, 1]
    for i, (key, label, col) in enumerate(ds_specs):
        f1s = [abl["pipeline_ablation"][key][sk]["eval"]["clean"]["f1"] for sk, _ in stages]
        ax.bar(x + (i - 1) * w, f1s, width=w, color=col, label=label)
        for xi, val in zip(x + (i - 1) * w, f1s):
            ax.text(xi, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_title("(b) Pipeline & Threshold Ablation: F1 Score (A3 vs A4 Controlled)")
    ax.set_ylabel("F1 Score — Higher is Better")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in stages], fontsize=8.5)
    ax.set_ylim(0, 1.14)
    ax.legend(loc="lower left", fontsize=8.5)

    # (c) Bottom-left: Feature Modality + >6 kHz Envelope Sensitivity
    ax = axes[1, 0]
    fkeys = ["Time-4D", "FFT-32", "Full-36 (MCU)", "Full-36 + HF-Env2"]
    xf = np.arange(len(fkeys))
    w2 = 0.34
    uo_auc = [abl["feature_and_6khz_ablation"]["uored_cross_bearing_fold0"][k]["int8"]["auc"] for k in fkeys]
    xj_auc = [abl["feature_and_6khz_ablation"]["xjtu_cross_bearing_fold0"][k]["int8"]["auc"] for k in fkeys]
    b1 = ax.bar(xf - w2 / 2, uo_auc, width=w2, color="#3fb950", label="UORED-VAFCLS (42k→12k)")
    b2 = ax.bar(xf + w2 / 2, xj_auc, width=w2, color="#58a6ff", label="XJTU-SY (25.6k→12k)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("(c) Feature Modality & >6 kHz Envelope Sensitivity (INT8)")
    ax.set_ylabel("Cross-Bearing ROC-AUC")
    ax.set_xticks(xf)
    ax.set_xticklabels(["Time-4D\n(4-dim)", "FFT-32\n(32-dim)", "Full-36\n(Deployed MCU)", "Full-36 + >6kHz\nEnvelope (+2-dim)"], fontsize=8.8)
    ax.set_ylim(0.55, 1.08)
    ax.legend(loc="lower right", fontsize=8.5)

    # (d) Bottom-right: ADC Full-Scale Range Sensitivity (±16 fixed vs calibrated)
    ax = axes[1, 1]
    adc_s = abl["adc_range_sensitivity"]
    groups = ["UORED Fold 0\n(48.9% → 0.68% clip)", "XJTU Fold 0\n(0.4% → 0.0% clip)"]
    xg = np.arange(len(groups))
    w3 = 0.19
    vals_fix_auc = [adc_s["uored_fold0"]["adc_16_fixed"]["eval"]["clean"]["auc"],
                    adc_s["xjtu_fold0"]["adc_16_fixed"]["eval"]["clean"]["auc"]]
    vals_cal_auc = [adc_s["uored_fold0"]["adc_256_calibrated"]["eval"]["clean"]["auc"],
                    adc_s["xjtu_fold0"]["adc_64_calibrated"]["eval"]["clean"]["auc"]]
    vals_fix_f1 = [adc_s["uored_fold0"]["adc_16_fixed"]["eval"]["clean"]["f1"],
                   adc_s["xjtu_fold0"]["adc_16_fixed"]["eval"]["clean"]["f1"]]
    vals_cal_f1 = [adc_s["uored_fold0"]["adc_256_calibrated"]["eval"]["clean"]["f1"],
                   adc_s["xjtu_fold0"]["adc_64_calibrated"]["eval"]["clean"]["f1"]]
    series = [
        (xg - 1.5 * w3, vals_fix_auc, "#d0d7de", "AUC (Fixed ±16)"),
        (xg - 0.5 * w3, vals_cal_auc, "#ff6b35", "AUC (Calibrated FS)"),
        (xg + 0.5 * w3, vals_fix_f1,  "#8b949e", "F1 (Fixed ±16)"),
        (xg + 1.5 * w3, vals_cal_f1,  "#3fb950", "F1 (Calibrated FS)"),
    ]
    for pos, vs, col, lbl in series:
        bars = ax.bar(pos, vs, width=w3, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_title("(d) ADC Full-Scale Calibration (Zero Firmware C Changes)")
    ax.set_ylabel("Cross-Bearing Score (INT8)")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0.35, 1.12)
    ax.legend(ncol=2, loc="lower right", fontsize=8.2)

    fig.suptitle("Controlled Ablation & Engineering Sensitivity Suite (AE-INT8)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig3_ablation_pipeline_and_features.png", dpi=180)
    plt.close(fig)


def plot_fig4_run_to_failure(res: dict, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4))
    xj_r2f = res["xjtu"]["cross_bearing"].get("run_to_failure", {})
    ims_r2f = res["ims"].get("run_to_failure", {})

    panels = [
        (axes[0, 0], xj_r2f.get("Bearing1_1"), "XJTU-SY Bearing1_1 (Unseen, Outer Race, 123 min)", "min", "robQ95", (28.0, 0.26)),
        (axes[0, 1], xj_r2f.get("Bearing2_3"), "XJTU-SY Bearing2_3 (Unseen, Cage Fault, 533 min)", "min", "robQ95", (22.0, 0.14)),
        (axes[1, 0], ims_r2f.get("set2_B1"),    "NASA IMS Set 2 Bearing 1 (Unseen Run, Natural OR, 984 snaps)", "h", "q99", (46.0, 2.8)),
        (axes[1, 1], ims_r2f.get("set1_B4"),    "NASA IMS Set 1 Bearing 4 (Unseen Run, Natural Ball, 2156 snaps)", "h", "q99", (24.0, 0.16)),
    ]

    for ax, traj, title, unit, thr_tag, box_xy in panels:
        if not traj:
            ax.set_visible(False)
            continue
        x_pct = np.array(traj["life_pct"]) * 100.0
        ymax = 2.0
        for mname, col, ls, lw in [
            ("AE-INT8", PALETTE["AE-INT8"], "-", 2.3),
            ("PCA-6",   PALETTE["PCA-6"],   "--", 1.5),
            ("Time-4D", PALETTE["Time-4D"], ":", 1.6),
        ]:
            md = traj["models"][mname]
            thr = max(md["threshold"], 1e-6)
            ratio = np.maximum(np.array(md["scores"]) / thr, 1e-2)
            ymax = max(ymax, float(np.max(ratio)))
            ax.plot(x_pct, ratio, color=col, linestyle=ls, linewidth=lw, label=f"{mname} (ρ={md['spearman_rho']:.2f})")
            if mname == "AE-INT8" and md.get("lead_time_pct", 0) > 0:
                trig_x = (1.0 - md["lead_time_pct"]) * 100.0
                ax.axvline(trig_x, color=col, linestyle="-.", linewidth=1.2, alpha=0.85)
                lead_str = (f"{md['lead_time_min']:.0f} min" if unit == "min" else f"{md['lead_hours_est']:.1f} h")
                ax.annotate(
                    f"AE-INT8 Alarm\nLead: {lead_str} ({md['lead_time_pct']*100:.0f}% life)",
                    xy=(trig_x, 1.0), xytext=box_xy,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2, "connectionstyle": "arc3,rad=0.12"},
                    fontsize=8.2, fontweight="bold", color=col, zorder=6,
                    bbox={"boxstyle": "round,pad=0.30", "fc": "#ffffff", "ec": col, "alpha": 0.96},
                )
        ax.axhline(1.0, color="#cf222e", linestyle="--", linewidth=1.3, label=f"Unsupervised {thr_tag} Threshold (=1.0×)")
        ax.set_yscale("log")
        ax.set_ylim(0.05, ymax * 2.8)
        ax.set_title(title, fontsize=10.2)
        ax.set_xlabel("Bearing Lifetime Progression (%)")
        ax.set_ylabel("Anomaly Score / Threshold (log)")
        ax.legend(loc="upper left", fontsize=7.9, framealpha=0.95)

    fig.suptitle("Zero-Leakage Run-to-Failure Health Tracking on Unseen Bearings & Runs (All 0% Early FPR)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig4_run_to_failure_trajectories.png", dpi=180)
    plt.close(fig)


def plot_fig5_mcu_pareto(res: dict, out_dir: pathlib.Path) -> None:
    models = res["model_order"]
    fp = res["cwru"]["footprints"]

    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    xs, ys = [], []
    offsets_map = {
        "Time-4D":        (12, -14),
        "PCA-6":          (-150, -30),
        "Mahalanobis-36": (-110, -40),
        "IForest-100":    (-145, -32),
        "OC-SVM(RBF)":    (-85, 22),
        "AE-FP32":        (14, -28),
        "AE-INT8":        (-170, 22),
    }
    for m in models:
        mean_auc = float(np.mean([
            res["cwru"]["snr_sweep"]["0dB"][m]["auc"],
            res["uored"]["models"][m]["window_5fold"]["auc_mean"],
            res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["auc_mean"],
            res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["auc_mean"],
            res["ims"]["models"][m]["window_3fold"]["auc_mean"],
        ]))
        mean_f1 = float(np.mean([
            res["cwru"]["snr_sweep"]["0dB"][m]["f1"],
            res["uored"]["models"][m]["window_5fold"]["f1_mean"],
            res["xjtu"]["cross_bearing"]["models"][m]["window_folds"]["f1_mean"],
            res["xjtu"]["cross_condition"]["models"][m]["window_folds"]["f1_mean"],
            res["ims"]["models"][m]["window_3fold"]["f1_mean"],
        ]))
        kb = fp[m]["model_bytes_est"] / 1024.0
        mac = fp[m]["macs_per_win"]
        xs.append(kb)
        ys.append(mean_auc)
        sz = 120 + np.sqrt(mac) * 3.8
        edge = "#111111" if m == "AE-INT8" else "#ffffff"
        ax.scatter([kb], [mean_auc], s=sz, color=PALETTE[m], edgecolor=edge, linewidth=1.8, zorder=5)
        dx, dy = offsets_map.get(m, (10, 6))
        ax.annotate(
            f"{m}\n({kb:.1f} KB | AUC={mean_auc:.3f}, F1={mean_f1:.3f})",
            xy=(kb, mean_auc), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, fontweight=("bold" if m == "AE-INT8" else "normal"),
            color=("#c44210" if m == "AE-INT8" else "#24292f"),
            bbox=({"boxstyle": "round,pad=0.25", "fc": "#fff8f5", "ec": "#ff6b35", "alpha": 0.95} if m == "AE-INT8" else None),
            arrowprops={"arrowstyle": "->", "color": ("#ff6b35" if m == "AE-INT8" else "#8b949e"), "lw": (1.1 if m == "AE-INT8" else 0.85)},
            zorder=6,
        )

    ax.axvline(64.0, color="#cf222e", linestyle="--", linewidth=1.2, label="MCU Lightweight Model Budget (64 KB)")
    ax.axvspan(64.0, max(xs) * 3.0, color="#ffebe9", alpha=0.35, label="Exceeds Budget / Non-SIMD Friendly")
    ax.set_xscale("log")
    ax.set_xlim(0.05, max(xs) * 2.8)
    ax.set_ylim(0.815, 0.935)
    ax.set_xlabel("Model Storage Footprint (KB, log scale; bubble size ∝ MACs/window)")
    ax.set_ylabel("5-Benchmark Mean ROC-AUC (CWRU 0dB + UORED + XJTU CB/LOCO + IMS)")
    ax.set_title("Edge Deployment Trade-off: Cross-Dataset Quality (AUC & Deployed F1) vs STM32F407 Footprint")
    ax.legend(loc="lower left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_mcu_pareto_efficiency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=pathlib.Path, default=pathlib.Path("training/artifacts/benchmark_results.json"))
    ap.add_argument("--metrics", type=pathlib.Path, default=pathlib.Path("training/artifacts/metrics.json"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("docs/figures"))
    args = ap.parse_args()

    res = json.loads(args.input.read_text(encoding="utf-8"))
    metrics = json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics and args.metrics.exists() else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_multi_dataset(res, args.out_dir)
    plot_fig2_snr_curves(res, args.out_dir, metrics=metrics)
    plot_fig3_ablations(res, args.out_dir)
    plot_fig4_run_to_failure(res, args.out_dir)
    plot_fig5_mcu_pareto(res, args.out_dir)
    print(f"Generated 5 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
