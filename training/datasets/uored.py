"""UORED-VAFCLS（渥太华大学恒工况轴承数据集，Version 5）接入器。

数据集信息（Sehri, Dumond, Bouchard, Data in Brief 49:109327, 2023, doi:10.1016/j.dib.2023.109327）：
  - 官方页：https://data.mendeley.com/datasets/y2px5tg92h/5（CC BY 4.0）；
  - 20 只独立轴承（1–5 为 NSK 6203ZZ，6–20 为 FAFNIR 203KD），每只均含独立健康 / 发展中 / 故障三态各 10 s；
  - 42 kHz 采样（420,000 点/文件），通过 2/7 多相抗混叠 FIR 重采样统一至 12 kHz（120,000 点，117 个不重叠窗）；
  - 4 类故障各 5 只轴承：
      * 内圈 (IR):   轴承 1..5   -> H_{i}_0, I_{i}_1 (发展中), I_{i}_2 (故障)
      * 外圈 (OR):   轴承 6..10  -> H_{i}_0, O_{i}_1 (发展中), O_{i}_2 (故障)
      * 滚动体 (B):  轴承 11..15 -> H_{i}_0, B_{i}_1 (发展中), B_{i}_2 (故障)  [注：论文注明球故障组无载荷]
      * 保持架 (C):  轴承 16..20 -> H_{i}_0, C_{i}_1 (发展中), C_{i}_2 (故障)
  - 本地缓存说明：Mendeley 对脚本直接请求返回 403 人机校验页，但普通浏览器可免登录直下 .mat 文件；
    本模块支持直接从本地缓存目录读取 .mat（或 .csv）并执行严格 5 折跨轴承无泄漏划分。

防泄漏协议（5 折整只轴承轮换，覆盖全部 20 只独立轴承）：
  - 每折留出 4 只独立轴承（每类故障各 1 只，同时覆盖 NSK 与 FAFNIR 两种轴承型号）：
    fold k 留出 {1+k, 6+k, 11+k, 16+k}（k = 0..4）；
  - 训练与 4 折 LOBO 阈值标定仅使用其余 16 只轴承的健康文件 H_*_0；
  - 测试轴承的健康 / 发展中故障 / 成熟故障文件全程完全隔离，并分别报告 developing 与 faulty 指标。
"""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np
import scipy.io

from . import base

FS_RAW = 42_000
RESAMPLE_UP = 2
RESAMPLE_DOWN = 7
TRIM_WINDOWS = 1  # 10 s (120,000 点 @ 12 kHz)，丢弃首尾各 1 窗避开抗混叠滤波瞬态


@dataclasses.dataclass(frozen=True)
class UoredBearing:
    bearing_num: int     # 1..20
    bearing_id: str      # "U01".."U20"
    model: str           # "NSK_6203ZZ" | "FAFNIR_203KD"
    fault_prefix: str    # "I" | "O" | "B" | "C"
    fault_type: str      # "IR" | "OR" | "B" | "C"
    slot: int            # 0..4 (每类故障内的序号)

    @property
    def healthy_stem(self) -> str:
        return f"H_{self.bearing_num}_0"

    @property
    def developing_stem(self) -> str:
        return f"{self.fault_prefix}_{self.bearing_num}_1"

    @property
    def faulty_stem(self) -> str:
        return f"{self.fault_prefix}_{self.bearing_num}_2"


def _make_catalog() -> tuple[UoredBearing, ...]:
    specs = [
        (range(1, 6),   "NSK_6203ZZ",   "I", "IR"),
        (range(6, 11),  "FAFNIR_203KD", "O", "OR"),
        (range(11, 16), "FAFNIR_203KD", "B", "B"),
        (range(16, 21), "FAFNIR_203KD", "C", "C"),
    ]
    out = []
    for nums, model, prefix, ftype in specs:
        for slot, n in enumerate(nums):
            out.append(UoredBearing(n, f"U{n:02d}", model, prefix, ftype, slot))
    return tuple(out)


BEARINGS: tuple[UoredBearing, ...] = _make_catalog()
BEARING_MAP: dict[str, UoredBearing] = {b.bearing_id: b for b in BEARINGS}


def find_files(data_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """在本地缓存目录中映射 stem（如 H_1_0 / I_1_1 / I_1_2）到 .mat 或 .csv 文件（优先 .mat）。"""
    found: dict[str, pathlib.Path] = {}
    for ext in (".csv", ".mat"):  # 后扫 .mat 覆盖 .csv
        for p in data_dir.rglob(f"*{ext}"):
            if p.is_file():
                found[p.stem] = p
    return found


def audit_manifest(data_dir: pathlib.Path) -> dict[str, Any]:
    files = find_files(data_dir)
    missing = []
    present = 0
    for b in BEARINGS:
        for stem in (b.healthy_stem, b.developing_stem, b.faulty_stem):
            if stem in files:
                present += 1
            else:
                missing.append(stem)
    return {
        "total_expected": len(BEARINGS) * 3,
        "present": present,
        "missing_count": len(missing),
        "missing_stems": missing,
        "complete": len(missing) == 0,
    }


def load_raw_accel(path: pathlib.Path) -> np.ndarray:
    """读取单个 UORED .mat 或 .csv 的第 0 列加速度信号（420,000 点 float64）。"""
    if path.suffix.lower() == ".mat":
        mat = scipy.io.loadmat(path)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        if len(keys) != 1:
            raise ValueError(f"{path.name}: expected 1 data variable, got {keys}")
        arr = np.asarray(mat[keys[0]], dtype=np.float64)
        if arr.ndim == 2:
            # 形状通常为 (420000, 5)，若转置则自动适配
            return (arr[:, 0] if arr.shape[0] >= arr.shape[1] else arr[0, :]).ravel()
        return arr.ravel()
    # 带 BOM 的 CSV，第 0 列 Accelerometer
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0,), dtype=np.float64, encoding="utf-8-sig")
    return data.ravel()


def load_signal_12k(path: pathlib.Path, *, trim_windows: int = TRIM_WINDOWS) -> np.ndarray:
    """读取 UORED 加速度并通过 2/7 多相重采样统一至 12 kHz（float32）。"""
    raw = load_raw_accel(path)
    return base.resample_to_12k(raw, RESAMPLE_UP, RESAMPLE_DOWN, trim_windows=trim_windows)


def build_cross_bearing_folds() -> list[dict[str, Any]]:
    """5 折跨轴承无泄漏划分：每折留出 4 只轴承（IR/OR/B/C 各 1 只，涵盖 NSK 与 FAFNIR）。

    - test_bearings:  4 只（slot == k）
    - val_bearings:   4 只（slot == (k+1)%5，用于最终模型早停）
    - train_bearings: 12 只（其余 3 个 slot，用于最终模型训练）
    - lobo_groups:    4 组（其余 4 个 slot 各 4 只轴承，做 4 折留一轴承组无监督阈值标定）
    """
    folds = []
    for test_slot in range(5):
        val_slot = (test_slot + 1) % 5
        train_slots = [s for s in range(5) if s not in (test_slot, val_slot)]
        cal_slots = [s for s in range(5) if s != test_slot]

        test_b = [b.bearing_id for b in BEARINGS if b.slot == test_slot]
        val_b = [b.bearing_id for b in BEARINGS if b.slot == val_slot]
        train_b = [b.bearing_id for b in BEARINGS if b.slot in train_slots]
        lobo_groups = [[b.bearing_id for b in BEARINGS if b.slot == s] for s in cal_slots]

        base.assert_disjoint_splits(
            {"train": train_b, "val": val_b, "test": test_b},
            context=f"uored.cross_bearing.fold{test_slot}",
        )
        folds.append({
            "fold_id": f"slot_{test_slot}",
            "train_bearings": train_b,
            "val_bearings": val_b,
            "test_bearings": test_b,
            "lobo_groups": lobo_groups,
        })
    return folds
