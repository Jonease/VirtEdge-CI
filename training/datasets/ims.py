"""NASA IMS 滚动轴承自然全寿命退化数据集接入器。

数据集信息（Qiu et al., J. Sound Vib. 289:1066-1090, 2006, doi:10.1016/j.jsv.2005.03.007）：
  - 官方地址：https://data.nasa.gov/docs/legacy/IMS.zip（NASA 开放数据）
  - 4 只 Rexnord ZA-2115 双列轴承同轴运转，2000 rpm、6000 lbs 恒定径向载荷，自然退化至失效（无人工预置缺陷）；
  - 说明书标称 20 kHz，每文件 20,480 点（实际约 1.024 s），按 3/5 多相重采样统一至 12 kHz（12,288 点/文件 = 12 个不重叠 1024 点窗）；
  - 3 组独立全寿命试验：
      * Set 1 (1st_test, 2,156 文件, 8 通道 = 4 轴承 × x/y): 结束时 B3 内圈缺陷 (ch 4/5)、B4 滚动体缺陷 (ch 6/7)；
      * Set 2 (2nd_test,   984 文件, 4 通道 = 4 轴承 × 1):   结束时 B1 外圈失效 (ch 0)；
      * Set 3 (3rd_test, 4,448 文件, 4 通道 = 4 轴承 × 1):   结束时 B3 外圈失效 (ch 2)。

防泄漏协议（严格跨试验/跨轴承 3 折留一试验 Leave-One-Run-Out）：
  - 每组试验内部彼此独立拆装与换新轴承；
  - 正常段事前规则：每组试验所有轴承通道均固定取前 10% 快照（不看测试结果）；
  - 故障评估段：仅在**留出测试试验的失效轴承通道**上取末段 10% 快照（上限 100 个文件）；
  - 3 折留一试验（LORO）：每折用另外 2 组试验的早期健康轴承做训练与跨试验阈值标定，
    在完全未见的第 3 组试验（全新装机与轴承）上评估正常 vs 失效检测与全寿命退化预警提前量。
"""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np

from . import base

FS_RAW = 20_000
RESAMPLE_UP = 3
RESAMPLE_DOWN = 5
HEALTHY_FRAC = 0.10
MAX_HEALTHY_FILES = 120
MAX_FAULT_FILES = 100


@dataclasses.dataclass(frozen=True)
class ImsRunSpec:
    run_id: str
    dir_candidates: tuple[str, ...]
    expected_files: int
    n_channels: int
    healthy_channels: tuple[tuple[str, int], ...]  # (bearing_tag, col_idx)
    failing_channels: tuple[tuple[str, int, str], ...]  # (bearing_tag, col_idx, fault_type)


RUNS: tuple[ImsRunSpec, ...] = (
    ImsRunSpec(
        run_id="set1",
        dir_candidates=("1st_test",),
        expected_files=2156,
        n_channels=8,
        # 每只轴承取第 1 路加速度计（x 向），保证与 Set 2/3 单向通道可比
        healthy_channels=(("set1_B1", 0), ("set1_B2", 2), ("set1_B3", 4), ("set1_B4", 6)),
        failing_channels=(
            ("set1_B3", 4, "natural_IR"),
            ("set1_B4", 6, "natural_Ball"),
        ),
    ),
    ImsRunSpec(
        run_id="set2",
        dir_candidates=("2nd_test",),
        expected_files=984,
        n_channels=4,
        healthy_channels=(("set2_B1", 0), ("set2_B2", 1), ("set2_B3", 2), ("set2_B4", 3)),
        failing_channels=(("set2_B1", 0, "natural_OR"),),
    ),
    ImsRunSpec(
        run_id="set3",
        dir_candidates=("4th_test/txt", "3rd_test/4th_test/txt", "3rd_test"),
        expected_files=4448,
        n_channels=4,
        healthy_channels=(("set3_B1", 0), ("set3_B2", 1), ("set3_B3", 2), ("set3_B4", 3)),
        failing_channels=(("set3_B3", 2, "natural_OR"),),
    ),
)

RUN_MAP: dict[str, ImsRunSpec] = {r.run_id: r for r in RUNS}


def find_run_dirs(data_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """定位 Set 1 / Set 2 / Set 3 包含 ASCII 快照的目录（兼容 3rd_test 解压出 4th_test/txt 的历史命名）。"""
    found: dict[str, pathlib.Path] = {}
    for spec in RUNS:
        for cand in spec.dir_candidates:
            for p in data_dir.rglob(cand):
                if p.is_dir():
                    files = [f for f in p.iterdir() if f.is_file() and f.name[:4].isdigit()]
                    if len(files) >= 100:
                        found[spec.run_id] = p
                        break
            if spec.run_id in found:
                break
    return found


def list_snapshots(run_dir: pathlib.Path) -> list[pathlib.Path]:
    """按时间戳文件名升序列出单组试验的全部 ASCII 快照文件。"""
    files = [f for f in run_dir.iterdir() if f.is_file() and f.name[:4].isdigit()]
    return sorted(files, key=lambda p: p.name)


def audit_manifest(data_dir: pathlib.Path) -> dict[str, Any]:
    dirs = find_run_dirs(data_dir)
    details = {}
    missing = []
    for spec in RUNS:
        d = dirs.get(spec.run_id)
        if d is None:
            missing.append(spec.run_id)
            continue
        snaps = list_snapshots(d)
        details[spec.run_id] = {
            "dir": str(d),
            "actual_files": len(snaps),
            "expected_files": spec.expected_files,
            "first": snaps[0].name if snaps else None,
            "last": snaps[-1].name if snaps else None,
        }
    return {
        "n_runs_found": len(dirs),
        "n_runs_expected": len(RUNS),
        "missing_runs": missing,
        "complete": len(missing) == 0,
        "details": details,
    }


def load_snapshot_raw(path: pathlib.Path, col: int) -> np.ndarray:
    """读取单个 IMS ASCII 快照的指定列（20,480 点 float64）。"""
    return np.loadtxt(path, usecols=(col,), dtype=np.float64).ravel()


def load_snapshot_12k(path: pathlib.Path, col: int) -> np.ndarray:
    """读取单个 IMS 快照指定通道并通过 3/5 多相重采样统一至 12 kHz（float32）。"""
    raw = load_snapshot_raw(path, col)
    return base.resample_to_12k(raw, RESAMPLE_UP, RESAMPLE_DOWN, trim_windows=0)


def healthy_snapshot_indices(n_total: int) -> list[int]:
    """前 10% 快照（均匀抽样至多 MAX_HEALTHY_FILES 个，跳过首 5 个上电跑合瞬态）。"""
    end = max(15, int(n_total * HEALTHY_FRAC))
    start = min(5, end // 3)
    pool = list(range(start, end))
    if len(pool) <= MAX_HEALTHY_FILES:
        return pool
    idx = np.linspace(0, len(pool) - 1, MAX_HEALTHY_FILES).round().astype(int)
    return [pool[int(i)] for i in idx]


def fault_snapshot_indices(n_total: int) -> list[int]:
    """末段 10% 失效期快照（均匀抽样至多 MAX_FAULT_FILES 个，确保与健康段完全不相交）。"""
    start = max(int(n_total * 0.90), int(n_total * HEALTHY_FRAC) + 1)
    pool = list(range(start, n_total))
    if len(pool) <= MAX_FAULT_FILES:
        return pool
    idx = np.linspace(0, len(pool) - 1, MAX_FAULT_FILES).round().astype(int)
    return [pool[int(i)] for i in idx]


def build_cross_run_folds() -> list[dict[str, Any]]:
    """3 折 Leave-One-Run-Out：每折留出 1 组完整试验（全新装机与轴承），用另 2 组早期健康数据训练与标定。"""
    folds = []
    run_ids = [r.run_id for r in RUNS]
    for hold in run_ids:
        train_runs = [r for r in run_ids if r != hold]
        base.assert_disjoint_splits(
            {"train_runs": train_runs, "test_runs": [hold]},
            context=f"ims.cross_run.hold_{hold}",
        )
        folds.append({
            "fold_id": f"hold_{hold}",
            "train_runs": train_runs,
            "test_run": hold,
            "lobo_groups": [[r] for r in train_runs],
        })
    return folds
