"""多数据集接入器、防泄漏划分断言、多相重采样与评估指标单元测试（无需外部数据集文件）。"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import scipy.io

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

import features as F  # noqa: E402
import metrics_util as M  # noqa: E402
from datasets import base as ds_base, cwru_ds, ims, paderborn, uored, xjtu  # noqa: E402


def test_assert_disjoint_splits_passes_and_catches_overlap():
    ds_base.assert_disjoint_splits({"train": ["a", "b"], "val": ["c"], "test": ["d", "e"]})
    with pytest.raises(AssertionError, match="Data leakage detected"):
        ds_base.assert_disjoint_splits({"train": ["K001", "K002"], "test": ["K002", "K005"]})


def test_resample_to_12k_preserves_inband_tone_and_attenuates_aliasing():
    fs_raw = 64_000
    t = np.arange(fs_raw, dtype=np.float64) / fs_raw  # 1 s
    # 1 kHz 有效带内信号 + 10 kHz 带外干扰（> 6 kHz Nyquist）
    sig = np.sin(2.0 * np.pi * 1000.0 * t) + 0.5 * np.sin(2.0 * np.pi * 10000.0 * t)
    y = ds_base.resample_to_12k(sig, up=3, down=16, trim_windows=1)
    assert y.dtype == np.float32
    assert len(y) == 12_000 - 2 * 1024

    freqs = np.fft.rfftfreq(len(y), d=1.0 / 12_000.0)
    mag = np.abs(np.fft.rfft(y))
    peak_hz = freqs[int(np.argmax(mag))]
    assert abs(peak_hz - 1000.0) < 5.0
    # 10 kHz 混叠位置在 2 kHz，抗混叠 FIR 应大幅抑制之
    alias_idx = int(np.argmin(np.abs(freqs - 2000.0)))
    assert mag[alias_idx] < 0.02 * mag.max()


def test_spectral_power_above_cutoff_and_hf_envelope():
    fs = 42_000.0
    t = np.arange(int(fs * 2), dtype=np.float64) / fs
    low = np.sin(2 * np.pi * 1000.0 * t)
    high = np.sin(2 * np.pi * 12000.0 * t)
    assert ds_base.spectral_power_above_cutoff(low, fs=fs, cutoff_hz=6000.0) < 0.02
    assert ds_base.spectral_power_above_cutoff(high, fs=fs, cutoff_hz=6000.0) > 0.98

    env = ds_base.extract_highfreq_envelope_features(low + high, fs_raw=fs, up=2, down=7, hop=512, trim_windows=1)
    assert env.ndim == 2 and env.shape[1] == 2 and env.shape[0] > 10
    assert np.all(np.isfinite(env))


def test_adc_saturation_report_and_features_scale_invariance():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 2.0, size=1024).astype(np.float32)
    x[0] = 25.0
    rep16 = ds_base.adc_saturation_report([x], adc_range=16.0)
    rep64 = ds_base.adc_saturation_report([x], adc_range=64.0)
    assert rep16["n_clipped"] >= 1 and rep64["n_clipped"] == 0

    # 验证 adc_range 缩放对去量纲特征（峭度、偏度、峰值因子）几乎不变，对数特征仅平移常数
    s = rng.normal(0.0, 1.0, size=1024).astype(np.float32)
    f16 = F.extract(F.to_int16(s, adc_range=16.0))
    f64 = F.extract(F.to_int16(s, adc_range=64.0))
    # 峭度/偏度/峰值因子几乎一致
    assert np.allclose(f16[1:4], f64[1:4], atol=0.05)
    # log10(RMS) 应相差 log10(4) ≈ 0.60206，log10(band_power) 应相差 2*log10(4) ≈ 1.20412
    assert abs((f16[0] - f64[0]) - np.log10(4.0)) < 0.02
    assert np.median(np.abs((f16[4:] - f64[4:]) - 2.0 * np.log10(4.0))) < 0.05


def test_cwru_leak_free_time_split_disjoint():
    sig = np.arange(10_000, dtype=np.float32)
    tr, va, te = cwru_ds.split_normal_signal(sig)
    assert len(tr) + len(va) + len(te) == len(sig)
    assert tr.max() < va.min() and va.max() < te.min()
    # 验证三个切片之间严格无公共采样点
    assert len(set(tr.tolist()) & set(va.tolist())) == 0
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(set(va.tolist()) & set(te.tolist())) == 0


def test_paderborn_splits_and_lobo_zero_leakage():
    assert len(paderborn.HEALTHY_BEARINGS) == 6
    assert len(paderborn.FAULT_BEARINGS) == 26
    assert len(paderborn.ALL_BEARINGS) == 32

    manifest = paderborn.expected_manifest()
    assert sum(len(v) for v in manifest.values()) == 32 * 4 * 20

    for rot in range(len(paderborn.FIXED_ROTATIONS)):
        sp = paderborn.build_splits(rot)
        assert len(sp["train"]) == 180
        assert len(sp["val"]) == 60
        assert len(sp["test_normal_seen"]) == 120
        assert len(sp["test_normal_unseen"]) == 40
        assert len(sp["test_fault"]) == 2080
        # K001-K004（训练+验证轴承）的 N09 未见工况文件严禁出现在任何分组中
        cal_bearings = set(paderborn.FIXED_ROTATIONS[rot]["train"]) | set(paderborn.FIXED_ROTATIONS[rot]["val"])
        for files in sp.values():
            for fn in files:
                if fn.startswith(paderborn.CONDITION_UNSEEN + "_"):
                    bearing = fn.split("_")[3]
                    assert bearing not in cal_bearings

        lobo = paderborn.build_lobo_calibration_folds(rot)
        assert len(lobo) == 4
        test_set = set(sp["test_normal_seen"]) | set(sp["test_normal_unseen"]) | set(sp["test_fault"])
        for fold in lobo:
            assert len(fold["train_files"]) == 3 * 3 * 16
            assert len(fold["val_files"]) == 3 * 3 * 4
            assert len(fold["hold_files"]) == 3 * 20
            all_fold = set(fold["train_files"]) | set(fold["val_files"]) | set(fold["hold_files"])
            assert len(all_fold & test_set) == 0


def test_paderborn_mat_parser_and_manifest_audit(tmp_path: pathlib.Path):
    # 构造符合 Paderborn 结构的合成 .mat 文件（测试不定长信号与 vibration_1 解析）
    vib_data = np.sin(np.linspace(0, 100, 256_005)).astype(np.float64)
    y_struct = np.array(
        [("force", np.zeros(16001)), ("vibration_1", vib_data)],
        dtype=[("Name", object), ("Data", object)],
    )
    root = np.array([(y_struct,)], dtype=[("Y", object)])
    mat_path = tmp_path / "N15_M07_F10_K001_1.mat"
    scipy.io.loadmat  # ensure imported
    scipy.io.savemat(mat_path, {"N15_M07_F10_K001_1": root})

    parsed = paderborn.load_vibration_1(mat_path)
    assert parsed.shape == (256_005,)
    assert np.allclose(parsed, vib_data)

    y12 = paderborn.load_signal_12k(mat_path)
    assert y12.dtype == np.float32
    assert abs(len(y12) - (48_001 - 2048)) <= 5

    audit = paderborn.audit_manifest(tmp_path)
    assert audit["present_valid"] == 1
    assert audit["missing_count"] == 2559
    assert audit["complete"] is False


def test_xjtu_uored_ims_splits_zero_leakage():
    # XJTU-SY: 5 折跨轴承覆盖全部 15 只轴承且两两不重叠
    cb = xjtu.build_cross_bearing_folds()
    assert len(cb) == 5
    all_tested = [b for f in cb for b in f["test_bearings"]]
    assert sorted(all_tested) == sorted(xjtu.BEARING_MAP.keys())

    # XJTU-SY: 3 折留一工况覆盖全部 3 工况
    cc = xjtu.build_cross_condition_folds()
    assert len(cc) == 3
    assert sorted([b for f in cc for b in f["test_bearings"]]) == sorted(xjtu.BEARING_MAP.keys())

    # XJTU-SY 健康/故障文件序号对最短轴承（42 文件）也不重叠
    for info in xjtu.BEARINGS:
        for rule in ("fixed15", "pct10"):
            h = set(xjtu.healthy_file_indices(info.expected_files, rule=rule))
            f = set(xjtu.fault_file_indices(info.expected_files))
            assert len(h & f) == 0, f"overlap on {info.bearing_id} ({rule})"

    # UORED-VAFCLS: 5 折覆盖全部 20 只独立轴承，且每折覆盖 4 类故障
    uo_folds = uored.build_cross_bearing_folds()
    assert len(uo_folds) == 5
    assert sorted([b for f in uo_folds for b in f["test_bearings"]]) == sorted(uored.BEARING_MAP.keys())
    for f in uo_folds:
        ftypes = sorted(uored.BEARING_MAP[b].fault_type for b in f["test_bearings"])
        assert ftypes == ["B", "C", "IR", "OR"]

    # NASA IMS: 3 折留一试验覆盖全部 3 组试验
    ims_folds = ims.build_cross_run_folds()
    assert len(ims_folds) == 3
    assert sorted(f["test_run"] for f in ims_folds) == ["set1", "set2", "set3"]
    for spec in ims.RUNS:
        h = set(ims.healthy_snapshot_indices(spec.expected_files))
        f = set(ims.fault_snapshot_indices(spec.expected_files))
        assert len(h & f) == 0


def test_metrics_util_pauc_file_agg_and_bootstrap():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 2.0, 2.5, 3.0, 3.5])
    m = M.compute_metrics(y, s, thr=1.0)
    assert m["auc"] == pytest.approx(1.0)
    assert m["pauc_01"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["fpr"] == pytest.approx(0.0)

    fids = ["f1", "f1", "f2", "f2", "f3", "f3", "f4", "f4"]
    bearings = ["B1", "B1", "B2", "B2", "B1", "B1", "B2", "B2"]
    groups = ["healthy", "healthy", "healthy", "healthy", "OR", "OR", "IR", "IR"]
    agg = M.aggregate_file_level(fids, y, s, thr=1.0, bearings=bearings, fault_groups=groups)
    assert agg["auc"] == pytest.approx(1.0)
    assert agg["worst_bearing_fpr"] == pytest.approx(0.0)
    assert agg["worst_bearing_recall"] == pytest.approx(1.0)
    assert agg["per_group_recall"] == {"IR": 1.0, "OR": 1.0}

    ci = M.bootstrap_ci_by_bearing(bearings, y, s, thr=1.0, n_boot=50)
    assert ci["n_bearings"] == 2
    assert ci["auc_ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]
