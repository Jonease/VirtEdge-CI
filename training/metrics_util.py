"""统一无监督异常检测评估指标工具（窗口级、文件级、按轴承聚合、pAUC@0.1、按轴承自助法 95% CI）。"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def safe_roc_auc(y: np.ndarray, s: np.ndarray, *, max_fpr: float | None = None) -> float:
    """计算 ROC-AUC 或部分 ROC-AUC（如 FPR <= 0.1，sklearn McClish 标准化至 [0.5, 1.0]）。"""
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def tpr_at_max_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float = 0.05) -> float:
    """返回 ROC 曲线上满足 FPR <= max_fpr 的最大召回率（TPR）。"""
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    mask = fpr <= max_fpr + 1e-12
    return float(np.max(tpr[mask])) if np.any(mask) else 0.0


def oracle_max_f1(y: np.ndarray, s: np.ndarray) -> float:
    """阈值无关的上界 F1（用于与无监督标定阈值下的部署 F1 对照，剥离表征能力与阈值偏移）。"""
    if len(np.unique(y)) < 2:
        return float("nan")
    prec, rec, _ = precision_recall_curve(y, s)
    denom = prec + rec
    f1s = np.where(denom > 0, 2.0 * prec * rec / np.where(denom > 0, denom, 1.0), 0.0)
    return float(np.max(f1s))


def compute_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict[str, Any]:
    """计算标准二分类 + 排序指标（含 pAUC@FPR<=0.1、PR-AUC、TPR@5%FPR 与 Oracle Max-F1）。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=np.float64)
    p = (s > thr).astype(int)
    neg_mask = y == 0
    pos_mask = y == 1
    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())
    return {
        "auc": safe_roc_auc(y, s),
        "pauc_01": safe_roc_auc(y, s, max_fpr=0.1),
        "pr_auc": float(average_precision_score(y, s)) if (n_pos > 0 and n_neg > 0) else float("nan"),
        "tpr_at_fpr05": tpr_at_max_fpr(y, s, 0.05),
        "oracle_max_f1": oracle_max_f1(y, s),
        "f1": float(f1_score(y, p, zero_division=0)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "fpr": float(((p == 1) & neg_mask).sum() / max(1, n_neg)),
        "norm_p50": float(np.median(s[neg_mask])) if n_neg else float("nan"),
        "norm_p99": float(np.quantile(s[neg_mask], 0.99)) if n_neg else float("nan"),
        "fault_p05": float(np.quantile(s[pos_mask], 0.05)) if n_pos else float("nan"),
        "n": int(len(y)),
        "n_norm": n_neg,
        "n_fault": n_pos,
    }


def aggregate_file_level(
    file_ids: Sequence[str],
    labels: np.ndarray,
    scores: np.ndarray,
    thr: float,
    bearings: Sequence[str] | None = None,
    fault_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """按文件取窗口分数中位数聚合，计算文件级指标与按轴承/按故障分组统计。"""
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, fid in enumerate(file_ids):
        grouped[fid].append(idx)

    f_y, f_s, f_b, f_g = [], [], [], []
    for fid, idxs in grouped.items():
        f_y.append(int(labels[idxs[0]]))
        f_s.append(float(np.median(scores[idxs])))
        if bearings is not None:
            f_b.append(bearings[idxs[0]])
        if fault_groups is not None:
            f_g.append(fault_groups[idxs[0]])

    fy = np.array(f_y, dtype=int)
    fs = np.array(f_s, dtype=np.float64)
    out = compute_metrics(fy, fs, thr)

    if bearings is not None:
        per_bearing_fpr = {}
        per_bearing_recall = {}
        by_b: dict[str, list[int]] = defaultdict(list)
        for i, b in enumerate(f_b):
            by_b[b].append(i)
        for b, idxs in sorted(by_b.items()):
            by = fy[idxs]
            bs = fs[idxs]
            bp = (bs > thr).astype(int)
            if np.any(by == 0):
                per_bearing_fpr[b] = float(((bp == 1) & (by == 0)).sum() / int((by == 0).sum()))
            if np.any(by == 1):
                per_bearing_recall[b] = float(((bp == 1) & (by == 1)).sum() / int((by == 1).sum()))
        out["per_bearing_fpr"] = per_bearing_fpr
        out["per_bearing_recall"] = per_bearing_recall
        if per_bearing_fpr:
            out["worst_bearing_fpr"] = float(max(per_bearing_fpr.values()))
        if per_bearing_recall:
            out["worst_bearing_recall"] = float(min(per_bearing_recall.values()))

    if fault_groups is not None:
        per_group_recall = {}
        by_g: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(f_g):
            if fy[i] == 1:
                by_g[g].append(i)
        for g, idxs in sorted(by_g.items()):
            bp = (fs[idxs] > thr).astype(int)
            per_group_recall[g] = float(bp.mean())
        out["per_group_recall"] = per_group_recall

    return out


def bootstrap_ci_by_bearing(
    bearings: Sequence[str],
    labels: np.ndarray,
    scores: np.ndarray,
    thr: float,
    *,
    n_boot: int = 1000,
    seed: int = 20261225,
) -> dict[str, list[float]]:
    """按独立轴承整只自助重抽样（Bootstrap 95% CI），避免同轴承窗口相关性低估方差。"""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    by_b: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bearings):
        by_b[b].append(i)
    b_keys = sorted(by_b.keys())
    if len(b_keys) < 2:
        return {}

    rng = np.random.default_rng(seed)
    aucs, paucs, f1s, fprs, recs = [], [], [], [], []
    for _ in range(n_boot):
        picked = rng.choice(b_keys, size=len(b_keys), replace=True)
        idxs = [i for b in picked for i in by_b[b]]
        yb = labels[idxs]
        sb = scores[idxs]
        if len(np.unique(yb)) < 2:
            continue
        m = compute_metrics(yb, sb, thr)
        aucs.append(m["auc"])
        paucs.append(m["pauc_01"])
        f1s.append(m["f1"])
        fprs.append(m["fpr"])
        recs.append(m["recall"])

    def ci(arr: list[float]) -> list[float]:
        if not arr:
            return [float("nan"), float("nan")]
        return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]

    return {
        "n_bearings": len(b_keys),
        "auc_ci95": ci(aucs),
        "pauc_01_ci95": ci(paucs),
        "f1_ci95": ci(f1s),
        "fpr_ci95": ci(fprs),
        "recall_ci95": ci(recs),
    }


def summarize_folds(
    fold_metrics: list[dict[str, Any]],
    keys: Sequence[str] = ("auc", "pauc_01", "pr_auc", "tpr_at_fpr05", "oracle_max_f1", "f1", "recall", "fpr"),
) -> dict[str, Any]:
    """汇总多折轮换的均值、标准差与最差折结果。"""
    out: dict[str, Any] = {"n_folds": len(fold_metrics)}
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics if k in m and not np.isnan(m[k])]
        if not vals:
            continue
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=0))
        out[f"{k}_min"] = float(np.min(vals))
        out[f"{k}_max"] = float(np.max(vals))
    return out
