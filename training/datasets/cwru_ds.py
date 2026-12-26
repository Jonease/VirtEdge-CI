"""CWRU 轴承数据集无泄漏切分包装器（复用 training/cwru.py）。

修复原实现中同域测试段（后 12%）与早停段参与 LOLO 阈值标定及 ref_rms 计算的泄漏问题：
  - 0/1/2 hp 正常信号先按时间严格切分为 [0:75%] 训练、[75%:88%] 早停验证、[88%:100%] 同域测试；
  - 加噪参考幅值 ref_rms 仅基于 [0:75%] 训练段计算；
  - LOLO 3 折交叉验证仅使用 [0:88%]（训练折用 [0:75%] 训练 + [75%:88%] 早停，留出折用 [0:88%] 标定），
    绝不接触 [88%:100%] 同域测试段与 3 hp 跨负载留出集。
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np

# 兼容从 training/ 或仓库根目录导入 cwru.py
_TRAINING_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import cwru  # noqa: E402
from . import base  # noqa: E402

FS_RAW = cwru.FS_RAW
FS = cwru.FS
TRAIN_LOADS: tuple[int, ...] = (0, 1, 2)
TEST_LOAD: int = 3
TRAIN_FRAC = 0.75
VAL_FRAC = 0.88


def split_normal_signal(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按时间顺序无重叠切分单条正常信号 -> (train [0:75%], val [75%:88%], id_test [88%:100%])。"""
    n = len(sig)
    i1 = int(n * TRAIN_FRAC)
    i2 = int(n * VAL_FRAC)
    assert 0 < i1 < i2 < n
    return sig[:i1], sig[i1:i2], sig[i2:]


def load_leak_free_splits(data_dir: pathlib.Path, *, download: bool = False) -> dict[str, Any]:
    """加载 CWRU 全部 40 文件并返回严格无泄漏的时间切分与跨负载留出集。"""
    if download:
        cwru.download(data_dir)

    norm_train: dict[int, np.ndarray] = {}
    norm_val: dict[int, np.ndarray] = {}
    norm_id_test: dict[int, np.ndarray] = {}
    norm_cl_test: np.ndarray | None = None

    id_fault_sigs: list[tuple[np.ndarray, tuple[int, str, int, int]]] = []
    cl_fault_sigs: list[tuple[np.ndarray, tuple[int, str, int, int]]] = []
    all_sigs: list[np.ndarray] = []

    for num, (cls, dia, load) in sorted(cwru.FILES.items()):
        sig = cwru.load_signal(data_dir, num)
        all_sigs.append(sig)
        if cls == "normal":
            if load == TEST_LOAD:
                norm_cl_test = sig
            else:
                tr, va, te = split_normal_signal(sig)
                norm_train[load] = tr
                norm_val[load] = va
                norm_id_test[load] = te
        else:
            meta = (num, cls, dia, load)
            if load == TEST_LOAD:
                cl_fault_sigs.append((sig, meta))
            else:
                id_fault_sigs.append((sig, meta))

    assert norm_cl_test is not None
    # 严格仅用 0-2 hp 训练段 [0:75%] 计算正常基线 RMS，不触碰验证/同域测试/3hp
    ref_rms = float(
        np.mean([np.sqrt(np.mean(norm_train[l].astype(np.float64) ** 2)) for l in TRAIN_LOADS])
    )
    return {
        "norm_train": norm_train,
        "norm_val": norm_val,
        "norm_id_test": norm_id_test,
        "norm_cl_test": norm_cl_test,
        "id_fault_sigs": id_fault_sigs,
        "cl_fault_sigs": cl_fault_sigs,
        "ref_rms": ref_rms,
        "adc_audit": base.adc_saturation_report(all_sigs, adc_range=16.0),
    }


def highfreq_power_stats(data_dir: pathlib.Path) -> dict[str, float]:
    """计算 CWRU 48 kHz 原始驱动端信号中 >6 kHz 功率占比（正常与故障分别统计）。"""
    import scipy.io

    norm_r, fault_r = [], []
    for num, (cls, _, _) in sorted(cwru.FILES.items()):
        mat = scipy.io.loadmat(data_dir / f"{num}.mat")
        preferred = f"X{num:03d}_DE_time"
        keys = [k for k in mat if k.endswith("_DE_time")]
        key = preferred if preferred in mat else keys[0]
        raw = mat[key].astype(np.float64).ravel()
        r = base.spectral_power_above_cutoff(raw, fs=FS_RAW, cutoff_hz=6000.0)
        if cls == "normal":
            norm_r.append(r)
        else:
            fault_r.append(r)
    return {
        "normal_mean_gt6k": float(np.mean(norm_r)),
        "fault_mean_gt6k": float(np.mean(fault_r)),
        "overall_mean_gt6k": float(np.mean(norm_r + fault_r)),
    }
