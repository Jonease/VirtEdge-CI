"""XJTU-SY 滚动轴承加速全寿命退化数据集接入器。

数据集信息（Wang et al., IEEE Trans. Reliability 69(1):401-412, 2020, doi:10.1109/TR.2018.2882682）：
  - 15 只 LDK UER204 独立轴承，3 组工况 × 5 只轴承，加速寿命真实退化至失效；
  - 25.6 kHz 采样，每分钟采集 1.28 s（32,768 点），水平 + 垂直两通道；
  - 统一通过 15/32 多相抗混叠 FIR 重采样至 12 kHz（15,360 点/文件，15 个不重叠 1024 点窗）。

防泄漏协议（严格整只轴承划分，不按结果挑选）：
  - 正常段事前规则：每只轴承固定取前 N_HEALTHY_FILES=15 个文件（前 15 分钟）；
    同时提供前 10% 寿命敏感性规则，以核对短寿命轴承（如 Bearing2_4 仅 42 文件）的影响；
  - 故障评估段：仅在**测试轴承**上取末段 N_FAULT_FILES=15 个文件（失效前 15 分钟），
    训练轴承的退化/故障段全程绝不使用；
  - 跨轴承协议（5 折轮换）：每折留出每工况各 1 只轴承（共 3 只未见轴承）作测试，
    其余 12 只轴承仅用正常段做训练 + 4 折留一轴承（LOBO）无监督阈值标定；
  - 跨工况协议（3 折留一工况 LOCO）：留出整组工况的 5 只轴承作测试，仅用另外 2 组工况的
    10 只轴承正常段做训练 + 无监督阈值标定；
  - 全寿命退化追踪：用未见过该轴承的跨轴承模型对全部 1..T 快照逐一打分，评估早期预警提前量与单调性。

许可提醒：原站未查到正式开源许可证（仅写明公开可用于算法验证并要求引用），原始波形严禁提交入公开仓库。
"""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np

from . import base

FS_RAW = 25_600
RESAMPLE_UP = 15
RESAMPLE_DOWN = 32
DEFAULT_HEALTHY_FILES = 15
DEFAULT_FAULT_FILES = 15


@dataclasses.dataclass(frozen=True)
class BearingInfo:
    bearing_id: str
    condition: str       # "35Hz12kN" | "37.5Hz11kN" | "40Hz10kN"
    cond_idx: int        # 1 | 2 | 3
    slot: int            # 1..5
    expected_files: int
    fault_element: str   # 论文表 2 标注的最终失效部位


# 官方论文表 2 全量 15 只轴承元数据
BEARINGS: tuple[BearingInfo, ...] = (
    # 工况 1: 35 Hz (2100 rpm) / 12 kN
    BearingInfo("Bearing1_1", "35Hz12kN",   1, 1, 123,  "OR"),
    BearingInfo("Bearing1_2", "35Hz12kN",   1, 2, 161,  "OR"),
    BearingInfo("Bearing1_3", "35Hz12kN",   1, 3, 158,  "OR"),
    BearingInfo("Bearing1_4", "35Hz12kN",   1, 4, 122,  "Cage"),
    BearingInfo("Bearing1_5", "35Hz12kN",   1, 5, 52,   "IR+OR"),
    # 工况 2: 37.5 Hz (2250 rpm) / 11 kN
    BearingInfo("Bearing2_1", "37.5Hz11kN", 2, 1, 491,  "IR"),
    BearingInfo("Bearing2_2", "37.5Hz11kN", 2, 2, 161,  "OR"),
    BearingInfo("Bearing2_3", "37.5Hz11kN", 2, 3, 533,  "Cage"),
    BearingInfo("Bearing2_4", "37.5Hz11kN", 2, 4, 42,   "OR"),
    BearingInfo("Bearing2_5", "37.5Hz11kN", 2, 5, 339,  "OR"),
    # 工况 3: 40 Hz (2400 rpm) / 10 kN
    BearingInfo("Bearing3_1", "40Hz10kN",   3, 1, 2538, "OR"),
    BearingInfo("Bearing3_2", "40Hz10kN",   3, 2, 2496, "IR+B+C+OR"),
    BearingInfo("Bearing3_3", "40Hz10kN",   3, 3, 371,  "IR"),
    BearingInfo("Bearing3_4", "40Hz10kN",   3, 4, 1515, "IR"),
    BearingInfo("Bearing3_5", "40Hz10kN",   3, 5, 114,  "OR"),
)

BEARING_MAP: dict[str, BearingInfo] = {b.bearing_id: b for b in BEARINGS}
CONDITIONS: tuple[str, ...] = ("35Hz12kN", "37.5Hz11kN", "40Hz10kN")


def find_bearing_dirs(data_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """在解压目录中定位全部 15 只轴承的 CSV 文件夹（兼容多层嵌套路径）。"""
    found: dict[str, pathlib.Path] = {}
    for p in data_dir.rglob("Bearing*_*"):
        if p.is_dir() and p.name in BEARING_MAP:
            if any(p.glob("*.csv")):
                found[p.name] = p
    return found


def audit_manifest(data_dir: pathlib.Path) -> dict[str, Any]:
    """核对本地解压目录的 15 只轴承文件数是否与论文表 2 一致。"""
    dirs = find_bearing_dirs(data_dir)
    details = {}
    missing_bearings = []
    mismatched = {}
    for info in BEARINGS:
        d = dirs.get(info.bearing_id)
        if d is None:
            missing_bearings.append(info.bearing_id)
            continue
        csvs = sorted(d.glob("*.csv"), key=lambda x: int(x.stem))
        details[info.bearing_id] = {
            "expected": info.expected_files,
            "actual": len(csvs),
            "condition": info.condition,
            "fault_element": info.fault_element,
        }
        if len(csvs) != info.expected_files:
            mismatched[info.bearing_id] = (len(csvs), info.expected_files)
    return {
        "n_bearings_found": len(dirs),
        "n_bearings_expected": len(BEARINGS),
        "missing_bearings": missing_bearings,
        "mismatched_counts": mismatched,
        "complete": len(missing_bearings) == 0 and len(mismatched) == 0,
        "details": details,
    }


def load_csv_raw(csv_path: pathlib.Path, channel: str = "horizontal") -> np.ndarray:
    """读取单个 XJTU-SY CSV 的水平或垂直加速度通道（返回 1D float64，32,768 点）。"""
    col = 0 if channel.lower().startswith("h") else 1
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(col,), dtype=np.float64)
    return data.ravel()


def load_csv_12k(csv_path: pathlib.Path, channel: str = "horizontal") -> np.ndarray:
    """读取单个 XJTU-SY CSV 并通过 15/32 多相重采样统一到 12 kHz（float32）。"""
    raw = load_csv_raw(csv_path, channel=channel)
    return base.resample_to_12k(raw, RESAMPLE_UP, RESAMPLE_DOWN, trim_windows=0)


def healthy_file_indices(n_total: int, *, rule: str = "fixed15") -> list[int]:
    """返回事前固定的健康段 1-based 文件序号列表。

    - rule="fixed15": 固定前 15 个文件（调研报告 4.2 主方案）
    - rule="pct10":   前 10% 文件（至少 5 个、至多 15 个），用于短寿命轴承敏感性核对
    """
    if rule == "fixed15":
        k = min(DEFAULT_HEALTHY_FILES, max(1, n_total // 2))
    elif rule == "pct10":
        k = max(5, min(DEFAULT_HEALTHY_FILES, int(round(n_total * 0.10))))
    else:
        raise ValueError(f"unknown healthy rule: {rule}")
    return list(range(1, k + 1))


def fault_file_indices(n_total: int, *, n_fault: int = DEFAULT_FAULT_FILES) -> list[int]:
    """返回测试轴承末段 1-based 文件序号列表（与健康段严格不重叠）。"""
    k = min(n_fault, max(1, n_total // 3))
    start = max(1, n_total - k + 1)
    return list(range(start, n_total + 1))


def build_cross_bearing_folds() -> list[dict[str, Any]]:
    """5 折跨轴承整只轮换：每折留出每工况各 1 只轴承（共 3 只未见轴承）作测试。

    每折结构：
      - test_bearings:  3 只（每工况 1 只，slot == fold_slot）
      - cal_bearings:  12 只（其余 4 个 slot × 3 工况，仅使用健康段）
        - val_bearings: 3 只（cal 中下一个 slot，用于最终模型早停）
        - train_bearings: 9 只（其余 3 个 slot，用于最终模型训练）
        - lobo_groups: 4 组（按 slot 分组，每组 3 只轴承，做 4 折留一轴承组阈值标定）
    """
    folds = []
    for test_slot in range(1, 6):
        val_slot = (test_slot % 5) + 1
        train_slots = [s for s in range(1, 6) if s not in (test_slot, val_slot)]
        test_b = [b.bearing_id for b in BEARINGS if b.slot == test_slot]
        val_b = [b.bearing_id for b in BEARINGS if b.slot == val_slot]
        train_b = [b.bearing_id for b in BEARINGS if b.slot in train_slots]
        cal_slots = [s for s in range(1, 6) if s != test_slot]
        lobo_groups = [
            [b.bearing_id for b in BEARINGS if b.slot == s] for s in cal_slots
        ]
        base.assert_disjoint_splits(
            {"train": train_b, "val": val_b, "test": test_b},
            context=f"xjtu.cross_bearing.fold{test_slot}",
        )
        folds.append({
            "fold_id": f"slot_{test_slot}",
            "train_bearings": train_b,
            "val_bearings": val_b,
            "test_bearings": test_b,
            "lobo_groups": lobo_groups,
        })
    return folds


def build_cross_condition_folds() -> list[dict[str, Any]]:
    """3 折 Leave-One-Condition-Out (LOCO)：整组工况 5 只轴承完全留出作测试。

    每折结构：
      - test_bearings: 留出工况的全部 5 只轴承（完全未见工况 + 完全未见轴承）
      - train_bearings: 另外 2 组工况各 4 只轴承（共 8 只）
      - val_bearings:   另外 2 组工况各 1 只轴承（共 2 只，用于早停）
      - lobo_groups:    2 组（按训练工况分组，在 2 个训练工况间做留一工况标定；
                        若仅 2 工况，同时细分为 5 组跨轴承子折以增加标定稳健性）
    """
    folds = []
    for hold_cond in CONDITIONS:
        test_b = [b.bearing_id for b in BEARINGS if b.condition == hold_cond]
        seen = [b for b in BEARINGS if b.condition != hold_cond]
        val_b = [b.bearing_id for b in seen if b.slot == 5]
        train_b = [b.bearing_id for b in seen if b.slot != 5]
        # 2 折留一训练工况（严格跨工况阈值标定）
        seen_conds = [c for c in CONDITIONS if c != hold_cond]
        loco_groups = [
            [b.bearing_id for b in seen if b.condition == c] for c in seen_conds
        ]
        base.assert_disjoint_splits(
            {"train": train_b, "val": val_b, "test": test_b},
            context=f"xjtu.cross_cond.hold_{hold_cond}",
        )
        folds.append({
            "fold_id": f"hold_{hold_cond}",
            "hold_condition": hold_cond,
            "train_bearings": train_b,
            "val_bearings": val_b,
            "test_bearings": test_b,
            "lobo_groups": loco_groups,
        })
    return folds
