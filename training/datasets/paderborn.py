"""Paderborn University KAt 轴承数据集接入器（严格遵循调研方案第 5 节）。

说明：
  - 官方下载站 https://groups.uni-paderborn.de/kat/BearingDataCenter/ 公告维护至 2027-01-04
    （期间 HTTP 503），本模块已完整实现官方全量数据的清单校验、RAR 解压、`vibration_1` 读取、
    64 kHz -> 12 kHz（3/16 多相重采样 + 首尾各 1 窗瞬态丢弃）、按轴承整只无泄漏划分（含 3 组固定轮换）
    及 4 折 Leave-One-Bearing-Out (LOBO) 阈值标定划分。官方站恢复后可直接接入并跑通全流程。
  - 许可证：CC BY-NC 4.0（须引用 Lessmeier et al., PHM Europe 2016, doi:10.36001/phme.2016.v3i1.1577；
    商用须联系作者；若提交测试波形片段入公开仓库须署名、标明修改与非商业限制）。
"""
from __future__ import annotations

import pathlib
import subprocess
import urllib.request
from typing import Any

import numpy as np
import scipy.io

from . import base

BASE_URL = "https://groups.uni-paderborn.de/kat/BearingDataCenter/{bearing}.rar"
FS_RAW = 64_000
RESAMPLE_UP = 3
RESAMPLE_DOWN = 16
TRIM_WINDOWS = 1  # 每文件约 4 s (48,000 点 @ 12 kHz)，丢弃首尾各 1 窗避开抗混叠滤波瞬态

# 健康与 26 只损伤轴承官方编码及分组（Lessmeier et al., PHM Europe 2016）
HEALTHY_BEARINGS: tuple[str, ...] = ("K001", "K002", "K003", "K004", "K005", "K006")

DAMAGE_GROUPS: dict[str, tuple[str, ...]] = {
    "artificial_OR": ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09"),
    "artificial_IR": ("KI01", "KI03", "KI05", "KI07", "KI08"),
    "real_OR":       ("KA04", "KA15", "KA16", "KA22", "KA30"),
    "real_combined": ("KB23", "KB24", "KB27"),
    "real_IR":       ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21"),
}

FAULT_BEARINGS: tuple[str, ...] = tuple(
    b for grp in DAMAGE_GROUPS.values() for b in grp
)
ALL_BEARINGS: tuple[str, ...] = HEALTHY_BEARINGS + FAULT_BEARINGS

BEARING_TO_GROUP: dict[str, str] = {b: "healthy" for b in HEALTHY_BEARINGS}
for _grp, _bs in DAMAGE_GROUPS.items():
    for _b in _bs:
        BEARING_TO_GROUP[_b] = _grp

CONDITIONS_SEEN: tuple[str, ...] = ("N15_M07_F10", "N15_M01_F10", "N15_M07_F04")
CONDITION_UNSEEN: str = "N09_M07_F10"
ALL_CONDITIONS: tuple[str, ...] = CONDITIONS_SEEN + (CONDITION_UNSEEN,)
SEQ_NUMS: tuple[int, ...] = tuple(range(1, 21))

# 3 组事前固定的健康轴承轮换（不按测试结果挑选），用于验证跨轴承稳健性
FIXED_ROTATIONS: tuple[dict[str, tuple[str, ...]], ...] = (
    # 默认划分（调研方案 5.2 主表）
    {"train": ("K001", "K002", "K003"), "val": ("K004",), "test": ("K005", "K006")},
    {"train": ("K005", "K006", "K001"), "val": ("K002",), "test": ("K003", "K004")},
    {"train": ("K003", "K004", "K005"), "val": ("K006",), "test": ("K001", "K002")},
)


def expected_filename(condition: str, bearing: str, seq: int) -> str:
    return f"{condition}_{bearing}_{seq}.mat"


def expected_manifest() -> dict[str, list[str]]:
    """按官方命名规则生成全部 32 只轴承 × 4 工况 × 20 段的期望文件清单。"""
    return {
        b: [expected_filename(c, b, s) for c in ALL_CONDITIONS for s in SEQ_NUMS]
        for b in ALL_BEARINGS
    }


def build_splits(rotation: int = 0) -> dict[str, list[str]]:
    """按轴承整只构建严格无泄漏的文件级划分，并强制执行两两空交集断言。

    - train / val：仅用已见 3 工况（K001-K004 的 N09 文件完全不使用）
    - test_normal_seen：留出健康轴承 × 已见 3 工况
    - test_normal_unseen：留出健康轴承 × 未见工况 N09_M07_F10
    - test_fault：全部 26 只损伤轴承 × 全部 4 工况
    """
    rot = FIXED_ROTATIONS[rotation]
    train_b, val_b, test_b = rot["train"], rot["val"], rot["test"]

    base.assert_disjoint_splits(
        {
            "train_bearings": train_b,
            "val_bearings": val_b,
            "test_healthy_bearings": test_b,
            "test_fault_bearings": FAULT_BEARINGS,
        },
        context=f"paderborn.bearings.rot{rotation}",
    )

    splits = {
        "train": [expected_filename(c, b, s) for b in train_b for c in CONDITIONS_SEEN for s in SEQ_NUMS],
        "val": [expected_filename(c, b, s) for b in val_b for c in CONDITIONS_SEEN for s in SEQ_NUMS],
        "test_normal_seen": [expected_filename(c, b, s) for b in test_b for c in CONDITIONS_SEEN for s in SEQ_NUMS],
        "test_normal_unseen": [expected_filename(CONDITION_UNSEEN, b, s) for b in test_b for s in SEQ_NUMS],
        "test_fault": [expected_filename(c, b, s) for b in FAULT_BEARINGS for c in ALL_CONDITIONS for s in SEQ_NUMS],
    }
    base.assert_disjoint_splits(splits, context=f"paderborn.files.rot{rotation}")
    return splits


def build_lobo_calibration_folds(rotation: int = 0) -> list[dict[str, Any]]:
    """构建 4 折 Leave-One-Bearing-Out 无监督阈值标定划分（仅用 train+val 的 4 只健康轴承、已见工况）。

    每折：
      - hold_bearing 整只留出，不参与该折训练、早停、归一化或量化代表集；
      - 其余 3 只轴承每工况序号 1..16 做训练，17..20 做该折早停验证。
    """
    rot = FIXED_ROTATIONS[rotation]
    cal_bearings = rot["train"] + rot["val"]
    test_bearings = set(rot["test"])
    assert not (set(cal_bearings) & test_bearings)

    folds = []
    for hold in cal_bearings:
        others = tuple(b for b in cal_bearings if b != hold)
        tr_files = [expected_filename(c, b, s) for b in others for c in CONDITIONS_SEEN for s in range(1, 17)]
        va_files = [expected_filename(c, b, s) for b in others for c in CONDITIONS_SEEN for s in range(17, 21)]
        ho_files = [expected_filename(c, hold, s) for c in CONDITIONS_SEEN for s in SEQ_NUMS]
        base.assert_disjoint_splits(
            {"fold_train": tr_files, "fold_val": va_files, "fold_hold": ho_files},
            context=f"paderborn.lobo.rot{rotation}.hold_{hold}",
        )
        folds.append({
            "hold_bearing": hold,
            "train_bearings": others,
            "train_files": tr_files,
            "val_files": va_files,
            "hold_files": ho_files,
        })
    return folds


def load_vibration_1(mat_path: pathlib.Path) -> np.ndarray:
    """从 Paderborn .mat 文件中读取 vibration_1 通道（返回 1D float64，不假定固定点数）。"""
    mat = scipy.io.loadmat(mat_path, simplify_cells=True)
    # 顶层变量名通常与文件去后缀名一致，例如 N09_M07_F10_K001_3
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    if len(data_keys) != 1:
        raise ValueError(f"{mat_path.name}: expected 1 root struct, got {data_keys}")
    root = mat[data_keys[0]]
    y_entries = root["Y"]
    if isinstance(y_entries, dict):
        y_entries = [y_entries]
    for ch in y_entries:
        name = str(ch.get("Name", "")).strip()
        if name == "vibration_1":
            return np.asarray(ch["Data"], dtype=np.float64).ravel()
    names = [str(ch.get("Name", "")) for ch in y_entries]
    raise KeyError(f"{mat_path.name}: channel 'vibration_1' not found in {names}")


def load_signal_12k(mat_path: pathlib.Path, *, trim_windows: int = TRIM_WINDOWS) -> np.ndarray:
    """读取单个 Paderborn .mat 的 vibration_1 并多相重采样至 12 kHz（float32）。"""
    raw = load_vibration_1(mat_path)
    return base.resample_to_12k(raw, RESAMPLE_UP, RESAMPLE_DOWN, trim_windows=trim_windows)


def audit_manifest(data_dir: pathlib.Path) -> dict[str, Any]:
    """核对本地解压目录的 Paderborn 实物文件完整性，记录缺失或损坏文件而非静默跳过。"""
    exp = expected_manifest()
    found_map: dict[str, pathlib.Path] = {p.name: p for p in data_dir.rglob("*.mat")}
    missing: dict[str, list[str]] = {}
    corrupt: list[str] = []
    present_count = 0
    for bearing, filenames in exp.items():
        miss = []
        for fn in filenames:
            p = found_map.get(fn)
            if p is None:
                miss.append(fn)
            else:
                try:
                    sig = load_vibration_1(p)
                    if sig.size < 10_000:
                        corrupt.append(fn)
                    else:
                        present_count += 1
                except Exception:
                    corrupt.append(fn)
        if miss:
            missing[bearing] = miss
    total_expected = sum(len(v) for v in exp.values())
    return {
        "total_expected": total_expected,
        "present_valid": present_count,
        "missing_count": sum(len(v) for v in missing.values()),
        "corrupt_count": len(corrupt),
        "missing_by_bearing": missing,
        "corrupt_files": corrupt,
        "complete": present_count == total_expected and not corrupt,
    }


def download(data_dir: pathlib.Path, bearings: tuple[str, ...] = ALL_BEARINGS) -> None:
    """从 Paderborn 官方站下载并解压 RAR（官方站恢复可用后启用）。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    rar_dir = data_dir / "_rar"
    rar_dir.mkdir(exist_ok=True)
    for b in bearings:
        dst_dir = data_dir / b
        if dst_dir.exists() and len(list(dst_dir.rglob("*.mat"))) >= 80:
            continue
        rar_path = rar_dir / f"{b}.rar"
        if not rar_path.exists():
            url = BASE_URL.format(bearing=b)
            print(f"[paderborn] downloading {url}")
            urllib.request.urlretrieve(url, rar_path)
        subprocess.run(["unar", "-q", "-f", "-o", str(data_dir), str(rar_path)], check=True)
