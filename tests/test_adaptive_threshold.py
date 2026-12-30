"""自适应阈值（按设备在线基线校准 + 无监督 SNR 分档 LUT）单元测试与固件 C 逐位交叉验证。"""
from __future__ import annotations

import ctypes
import math
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
import features as F    # noqa: E402
import threshold as TH  # noqa: E402


def test_snr_floor_estimator_tracks_awgn_and_ignores_fault_spikes():
    """无监督最安静 4 频带底噪估计应精确跟踪宽带 AWGN，且对局部故障共振峰免疫。"""
    rng = np.random.default_rng(12345)
    ref_rms = 0.06355
    ref_floor = TH.ref_noise_band_log10(ref_rms, adc_range=16.0)

    for true_snr in (15, 10, 5, 0, -3):
        sigma = ref_rms * (10.0 ** (-true_snr / 20.0))
        ests = []
        for _ in range(40):
            w = rng.normal(0.0, sigma, size=F.N).astype(np.float32)
            f = F.extract(F.to_int16(w, adc_range=16.0))
            ests.append(TH.estimate_snr_db(f, ref_floor))
        assert abs(float(np.mean(ests)) - true_snr) < 0.7

    # 在 5 dB 底噪上叠加极强局部故障共振（相当于 +25 dB 窄带冲击），SNR 估计应几乎不变
    sigma_5 = ref_rms * (10.0 ** (-5.0 / 20.0))
    t = np.arange(F.N, dtype=np.float32) / 12000.0
    fault_tone = (1.5 * np.sin(2.0 * np.pi * 2400.0 * t) + 1.2 * np.sin(2.0 * np.pi * 3800.0 * t)).astype(np.float32)
    base_ests, spike_ests = [], []
    for _ in range(30):
        noise = rng.normal(0.0, sigma_5, size=F.N).astype(np.float32)
        f_base = F.extract(F.to_int16(noise, adc_range=16.0))
        f_spike = F.extract(F.to_int16(noise + fault_tone, adc_range=16.0))
        base_ests.append(TH.estimate_snr_db(f_base, ref_floor))
        spike_ests.append(TH.estimate_snr_db(f_spike, ref_floor))
    assert abs(float(np.mean(spike_ests)) - float(np.mean(base_ests))) < 0.8


def test_snr_lut_recovers_uored_5db_compression():
    """复现 UORED 5 dB 噪声下 4-5x 分数压缩场景：静态阈值召回崩塌，无监督 SNR LUT 恢复高 F1。"""
    rng = np.random.default_rng(2026)
    ref_rms = 0.40
    adc_range = 256.0
    ref_floor = TH.ref_noise_band_log10(ref_rms, adc_range=adc_range)

    # UORED Fold 0 典型 LOBO robQ95 阈值：clean=0.4028, 5dB=0.0723（噪声平滑压缩约 5.5x）
    cfg = TH.ThresholdConfig(
        static_thr=0.4028,
        ref_noise_band_log10=ref_floor,
        lut_min_db=[8.5, -100.0],
        lut_thr=[0.4028, 0.0723],
        lut_labels=["clean", "5dB"],
    )

    sigma_5 = ref_rms * (10.0 ** (-5.0 / 20.0))
    n_each = 40
    norm_scores_5db = rng.uniform(0.015, 0.055, size=n_each)
    fault_scores_5db = rng.uniform(0.095, 0.280, size=n_each)  # 均低于 clean 阈值 0.4028，但高于 5 dB 阈值 0.0723

    ctrl_static = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_STATIC)
    ctrl_lut = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_SNR_LUT)

    tp_s = fp_s = tp_l = fp_l = 0
    for y, sc in [(0, s) for s in norm_scores_5db] + [(1, s) for s in fault_scores_5db]:
        w = rng.normal(0.0, sigma_5, size=F.N).astype(np.float32)
        feat = F.extract(F.to_int16(w, adc_range=adc_range))
        ds = ctrl_static.evaluate(feat, float(sc))
        dl = ctrl_lut.evaluate(feat, float(sc))
        assert dl.snr_bin == 1
        assert dl.threshold == pytest.approx(0.0723)
        if ds.anomaly:
            tp_s += y
            fp_s += 1 - y
        if dl.anomaly:
            tp_l += y
            fp_l += 1 - y

    assert tp_s == 0  # 静态 clean 阈值在 5 dB 压缩下完全漏报
    assert tp_l == n_each and fp_l == 0  # SNR LUT 实现 100% 召回与 0% 误报


def test_per_asset_calibration_eliminates_high_baseline_drift_and_resists_outliers():
    """复现 XJTU Bearing2_5 类高基线异构轴承（3x 静差）：在线 IQR 校准消除误报、抗离群脉冲、不漏故障。"""
    rng = np.random.default_rng(77)
    cfg = TH.ThresholdConfig(static_thr=1.0, ref_noise_band_log10=1.0)
    ctrl = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_STATIC)

    dummy_feat = [0.0] * 4 + [-0.5] * 32
    # 静态模式下健康分 ~3.0 必然 100% 误报
    assert ctrl.evaluate(dummy_feat, 3.0).anomaly is True

    # 启动按设备在线校准（N=20），并故意混入 3 帧（15%）单帧尖峰干扰验证 IQR 鲁棒性
    ctrl.cal_start(target_samples=20, k=6.0, target_mode=TH.CAL_TARGET_ASSET)
    cal_scores = list(rng.normal(3.0, 0.15, size=17)) + [18.0, 22.0, 25.0]
    rng.shuffle(cal_scores)

    done_count = 0
    for idx, s in enumerate(cal_scores):
        dec = ctrl.evaluate(dummy_feat, float(s))
        if idx < 19:
            assert dec.cal_status == TH.CAL_COLLECTING
            assert dec.cal_just_done is False
        else:
            assert dec.cal_status == TH.CAL_READY
            assert dec.cal_just_done is True
            done_count += 1
    assert done_count == 1
    # 稳健中位数与 IQR 应靠近 3.0，而非被 3 个尖峰拉爆到 >10
    assert 2.8 <= ctrl.cal_s0 <= 3.3
    assert 4.0 <= ctrl.cal_tau_base <= 7.5

    # 校准后健康窗（~3.0）误报清零，故障窗（~12.0）100% 捕获
    healthy_post = [ctrl.evaluate(dummy_feat, float(s)).anomaly for s in rng.normal(3.0, 0.15, size=50)]
    fault_post = [ctrl.evaluate(dummy_feat, float(s)).anomaly for s in rng.normal(12.0, 0.5, size=50)]
    assert sum(healthy_post) == 0
    assert sum(fault_post) == 50

    # 重置校准应回到 STATIC 并清除校准参数
    ctrl.cal_reset()
    assert ctrl.mode == TH.THR_MODE_STATIC
    assert ctrl.cal_status == TH.CAL_OFF
    assert ctrl.evaluate(dummy_feat, 3.0).anomaly is True


def test_joint_asset_snr_mode_combines_baseline_and_noise_compression():
    """联合模式 ASSET_SNR：在 clean 完成高基线校准后，运行期突遇 5 dB 底噪压缩仍可无误报且 100% 捕获故障。"""
    cfg = TH.ThresholdConfig(
        static_thr=0.40,
        ref_noise_band_log10=1.20,
        lut_min_db=[8.0, -100.0],
        lut_thr=[0.40, 0.08],  # 5 dB 下全局得分压缩 5x
        lut_labels=["clean", "5dB"],
    )
    clean_feat = [0.0] * 4 + [-0.2] * 32   # est SNR = 10*(1.2 - (-0.2)) = 14 dB -> bin 0 (0.40)
    noisy_feat = [0.0] * 4 + [0.8] * 32    # est SNR = 10*(1.2 - 0.8) = 4 dB -> bin 1 (0.08)

    # 对比纯 ASSET 与联合 ASSET_SNR
    c_asset = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_ASSET)
    c_joint = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_ASSET_SNR)
    c_asset.cal_start(target_samples=12, k=5.0, target_mode=TH.CAL_TARGET_ASSET)
    c_joint.cal_start(target_samples=12, k=5.0, target_mode=TH.CAL_TARGET_ASSET_SNR)

    # 该轴承在 clean 下健康本底是全局的 2.5x（~1.00 ± 0.05）
    cal_vals = [0.95, 0.98, 1.00, 1.02, 1.05, 0.97, 1.01, 0.99, 1.03, 0.96, 1.04, 1.00]
    for s in cal_vals:
        c_asset.evaluate(clean_feat, s)
        c_joint.evaluate(clean_feat, s)

    # clean 下两者的阈值完全一致（~1.50）
    assert c_asset.evaluate(clean_feat, 1.00).threshold == pytest.approx(c_joint.evaluate(clean_feat, 1.00).threshold, rel=1e-5)

    # 运行期突发 5 dB 底噪，得分整体压缩 5x：健康 ~0.20，故障 ~0.65
    d_asset_fault = c_asset.evaluate(noisy_feat, 0.65)
    d_joint_norm = c_joint.evaluate(noisy_feat, 0.20)
    d_joint_fault = c_joint.evaluate(noisy_feat, 0.65)

    assert d_asset_fault.anomaly is False  # 纯 ASSET 停留在 clean 高阈值 ~1.50，漏报 5 dB 故障
    assert d_joint_norm.anomaly is False   # 联合模式自动按 0.08/0.40 缩放至 ~0.30，正常零误报
    assert d_joint_fault.anomaly is True   # 联合模式准确捕获 0.65 故障


def test_build_snr_lut_merges_overlapping_bins_monotonically():
    cfg = TH.build_snr_lut_from_calibration(
        snr_specs=(None, 10, 5, 0),
        bin_est_snrs=[[12.0, 13.0], [12.1, 12.6], [4.0, 4.4], [-1.0, -0.6]],
        bin_thresholds=[2.0, 2.5, 1.5, 3.0],
        static_thr=2.0,
        ref_floor_log10=1.1,
        min_separation_db=0.5,
    )
    # clean (12.5) 与 10dB (12.35) 间隔 < 0.5 dB，应自动合并并保留较大阈值 2.5
    assert len(cfg.lut_thr) == 3
    assert cfg.lut_thr[0] == pytest.approx(2.5)
    assert cfg.lut_min_db == sorted(cfg.lut_min_db, reverse=True)
    assert cfg.lut_min_db[-1] == pytest.approx(-100.0)


def test_debounce_m_of_k_and_calibration_mute_and_set_cal():
    """验证 M-of-K 防抖过滤单帧偶发尖峰、校准采集期默认静音与 SET_CAL 参数即时恢复。"""
    cfg = TH.ThresholdConfig(
        static_thr=2.0,
        ref_noise_band_log10=1.0,
        lut_min_db=[8.0, -100.0],
        lut_thr=[2.0, 4.0],
        lut_labels=["clean", "noisy"],
    )
    clean_feat = [0.0] * 4 + [-0.5] * 32  # est SNR = 15 dB -> bin 0 (2.0)
    noisy_feat = [0.0] * 4 + [1.2] * 32   # est SNR = -2 dB -> bin 1 (4.0)

    ctrl = TH.AdaptiveThresholdController(cfg, TH.THR_MODE_SNR_LUT)
    ctrl.set_debounce(m=2, k=3, cal_mute=True)

    # 1. 孤立单帧尖峰应被 2/3 防抖吸收（raw_anomaly=True, anomaly=False）
    d1 = ctrl.evaluate(clean_feat, 9.0)
    assert d1.raw_anomaly is True and d1.anomaly is False and d1.alarm_hits == 1
    d2 = ctrl.evaluate(clean_feat, 0.5)
    assert d2.raw_anomaly is False and d2.anomaly is False and d2.alarm_hits == 1
    d3 = ctrl.evaluate(clean_feat, 0.5)
    assert d3.raw_anomaly is False and d3.anomaly is False and d3.alarm_hits == 1
    d4 = ctrl.evaluate(clean_feat, 0.5)
    assert d4.alarm_hits == 0 and d4.anomaly is False

    # 2. 连续或 3 窗内命中 2 帧故障应立即确认告警
    d5 = ctrl.evaluate(clean_feat, 9.0)
    assert d5.anomaly is False and d5.alarm_hits == 1
    d6 = ctrl.evaluate(clean_feat, 0.5)
    assert d6.anomaly is False and d6.alarm_hits == 1
    d7 = ctrl.evaluate(clean_feat, 9.0)
    assert d7.anomaly is True and d7.alarm_hits == 2

    # 3. 校准采集期默认静音：即使高偏移得分 > 旧阈值，也不触发假警报
    ctrl.cal_start(target_samples=4, target_mode=TH.CAL_TARGET_ASSET_SNR)
    for idx in range(3):
        dc = ctrl.evaluate(clean_feat, 5.0)
        assert dc.cal_status == TH.CAL_COLLECTING
        assert dc.raw_anomaly is True
        assert dc.anomaly is False
    dc_last = ctrl.evaluate(clean_feat, 5.0)
    assert dc_last.cal_just_done is True and dc_last.cal_status == TH.CAL_READY
    assert dc_last.anomaly is False  # 已按新基线抬高阈值

    # 4. 复位后通过 set_cal 直接恢复持久化 alpha=2.5，零采集立即生效并按 SNR LUT 联合缩放
    ctrl.cal_reset()
    assert ctrl.cal_status == TH.CAL_OFF
    ctrl.set_debounce(m=1, k=1, cal_mute=True)
    ctrl.set_cal(asset_alpha=2.5, cal_s0=3.1, cal_iqr=0.4, target_mode=TH.CAL_TARGET_ASSET_SNR)
    assert ctrl.cal_status == TH.CAL_READY
    assert ctrl.mode == TH.THR_MODE_ASSET_SNR
    assert ctrl.evaluate(clean_feat, 4.5).threshold == pytest.approx(5.0)
    assert ctrl.evaluate(clean_feat, 4.5).anomaly is False
    assert ctrl.evaluate(noisy_feat, 9.5).threshold == pytest.approx(10.0)
    assert ctrl.evaluate(noisy_feat, 9.5).anomaly is False
    assert ctrl.evaluate(noisy_feat, 10.5).anomaly is True

    with pytest.raises(ValueError):
        ctrl.set_debounce(m=4, k=3)
    with pytest.raises(ValueError):
        ctrl.set_cal(asset_alpha=0.0)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_c_firmware_threshold_matches_python_reference(tmp_path):
    """直接用 gcc 编译真实固件 firmware/src/threshold.c 并通过 ctypes 与 training/threshold.py 逐帧比对。"""
    so_path = tmp_path / "libve_threshold.so"
    subprocess.run(
        [
            "gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DVE_THRESHOLD_NO_MODEL_CONFIG",
            "-iquote", str(ROOT / "firmware" / "src"),
            str(ROOT / "firmware" / "src" / "threshold.c"),
            "-lm", "-o", str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))

    class VeThresholdConfigC(ctypes.Structure):
        _fields_ = [
            ("static_thr", ctypes.c_float),
            ("ref_noise_band_log10", ctypes.c_float),
            ("lut_n", ctypes.c_uint8),
            ("lut_min_db", ctypes.POINTER(ctypes.c_float)),
            ("lut_thr", ctypes.POINTER(ctypes.c_float)),
        ]

    class VeThresholdStateC(ctypes.Structure):
        _fields_ = [
            ("cfg", VeThresholdConfigC),
            ("mode", ctypes.c_uint8),
            ("cal_status", ctypes.c_uint8),
            ("cal_target", ctypes.c_uint16),
            ("cal_count", ctypes.c_uint16),
            ("cal_k", ctypes.c_float),
            ("cal_min_rel_spread", ctypes.c_float),
            ("cal_min_abs_spread", ctypes.c_float),
            ("asset_alpha", ctypes.c_float),
            ("cal_s0", ctypes.c_float),
            ("cal_iqr", ctypes.c_float),
            ("cal_tau_base", ctypes.c_float),
            ("cal_ref_thr", ctypes.c_float),
            ("cal_snr_db", ctypes.c_float),
            ("cal_ref_sum", ctypes.c_float),
            ("cal_snr_sum", ctypes.c_float),
            ("buf", ctypes.c_float * TH.CAL_MAX_SAMPLES),
            ("debounce_m", ctypes.c_uint8),
            ("debounce_k", ctypes.c_uint8),
            ("debounce_fill", ctypes.c_uint8),
            ("cal_mute", ctypes.c_uint8),
            ("debounce_mask", ctypes.c_uint16),
        ]

    class VeThresholdDecisionC(ctypes.Structure):
        _fields_ = [
            ("snr_db", ctypes.c_float),
            ("snr_bin", ctypes.c_uint8),
            ("mode", ctypes.c_uint8),
            ("cal_status", ctypes.c_uint8),
            ("cal_just_done", ctypes.c_bool),
            ("base_thr", ctypes.c_float),
            ("threshold", ctypes.c_float),
            ("anomaly", ctypes.c_bool),
            ("raw_anomaly", ctypes.c_bool),
            ("alarm_hits", ctypes.c_uint8),
        ]

    lib.ve_thr_init.argtypes = [ctypes.POINTER(VeThresholdStateC), ctypes.POINTER(VeThresholdConfigC), ctypes.c_int]
    lib.ve_thr_set_mode.argtypes = [ctypes.POINTER(VeThresholdStateC), ctypes.c_int]
    lib.ve_thr_set_mode.restype = ctypes.c_int
    lib.ve_thr_cal_start.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.c_uint16,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.ve_thr_cal_start.restype = ctypes.c_int
    lib.ve_thr_cal_reset.argtypes = [ctypes.POINTER(VeThresholdStateC)]
    lib.ve_thr_set_debounce.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.c_uint8, ctypes.c_uint8, ctypes.c_bool,
    ]
    lib.ve_thr_set_debounce.restype = ctypes.c_int
    lib.ve_thr_set_cal.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.ve_thr_set_cal.restype = ctypes.c_int
    lib.ve_thr_evaluate.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.POINTER(VeThresholdDecisionC),
    ]

    min_dbs = [10.0, 5.0, 1.0, -100.0]
    thrs = [3.2, 2.8, 2.4, 4.1]
    c_min = (ctypes.c_float * len(min_dbs))(*min_dbs)
    c_thr = (ctypes.c_float * len(thrs))(*thrs)
    c_cfg = VeThresholdConfigC(3.2, 1.12, len(min_dbs), c_min, c_thr)
    c_st = VeThresholdStateC()
    lib.ve_thr_init(ctypes.byref(c_st), ctypes.byref(c_cfg), TH.THR_MODE_SNR_LUT)

    py_cfg = TH.ThresholdConfig(3.2, 1.12, min_dbs, thrs)
    py_ctrl = TH.AdaptiveThresholdController(py_cfg, TH.THR_MODE_SNR_LUT)

    rng = np.random.default_rng(999)

    def check_step(feat_vec, score_val):
        c_feat = (ctypes.c_float * 36)(*[float(x) for x in feat_vec])
        c_dec = VeThresholdDecisionC()
        lib.ve_thr_evaluate(ctypes.byref(c_st), c_feat, ctypes.c_float(score_val), ctypes.byref(c_dec))
        py_dec = py_ctrl.evaluate(feat_vec, score_val)
        assert c_dec.snr_db == pytest.approx(py_dec.snr_db, abs=1e-4)
        assert c_dec.snr_bin == py_dec.snr_bin
        assert c_dec.mode == py_dec.mode
        assert c_dec.cal_status == py_dec.cal_status
        assert c_dec.cal_just_done == py_dec.cal_just_done
        assert c_dec.threshold == pytest.approx(py_dec.threshold, rel=1e-5, abs=1e-5)
        assert c_dec.anomaly == py_dec.anomaly
        assert c_dec.raw_anomaly == py_dec.raw_anomaly
        assert c_dec.alarm_hits == py_dec.alarm_hits

    # 1. SNR LUT 阶段
    for _ in range(20):
        feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
        check_step(feat, float(rng.uniform(0.2, 6.0)))

    # 2. 启动联合校准（N=15, k=5.5）并验证校准期静音 + 收口后 C 与 Python 完全一致
    assert lib.ve_thr_cal_start(ctypes.byref(c_st), 15, 5.5, 0.12, 0.03, TH.CAL_TARGET_ASSET_SNR) == 0
    py_ctrl.cal_start(15, 5.5, 0.12, 0.03, TH.CAL_TARGET_ASSET_SNR)
    for _ in range(30):
        feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
        check_step(feat, float(rng.uniform(0.5, 10.0)))

    assert c_st.asset_alpha == pytest.approx(py_ctrl.asset_alpha, rel=1e-5, abs=1e-5)
    assert c_st.cal_s0 == pytest.approx(py_ctrl.cal_s0, rel=1e-5, abs=1e-5)
    assert c_st.cal_iqr == pytest.approx(py_ctrl.cal_iqr, rel=1e-5, abs=1e-5)
    assert c_st.cal_tau_base == pytest.approx(py_ctrl.cal_tau_base, rel=1e-5, abs=1e-5)

    # 3. 验证 M-of-K 防抖 (2/3) 与非法参数拦截
    assert lib.ve_thr_set_debounce(ctypes.byref(c_st), 4, 3, True) == -1
    assert lib.ve_thr_set_debounce(ctypes.byref(c_st), 0, 3, True) == -1
    assert lib.ve_thr_set_debounce(ctypes.byref(c_st), 2, 17, True) == -1
    assert lib.ve_thr_set_debounce(ctypes.byref(c_st), 2, 3, True) == 0
    py_ctrl.set_debounce(2, 3, True)
    for _ in range(25):
        feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
        check_step(feat, float(rng.uniform(0.5, 30.0)))

    # 4. 切纯 ASSET、切 STATIC、再重置校准并验证 SET_CAL 参数恢复
    assert lib.ve_thr_set_mode(ctypes.byref(c_st), 99) == -1
    for m in (TH.THR_MODE_ASSET, TH.THR_MODE_STATIC, TH.THR_MODE_ASSET_SNR):
        assert lib.ve_thr_set_mode(ctypes.byref(c_st), m) == 0
        py_ctrl.set_mode(m)
        feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
        check_step(feat, float(rng.uniform(0.5, 10.0)))

    lib.ve_thr_cal_reset(ctypes.byref(c_st))
    py_ctrl.cal_reset()
    assert c_st.mode == py_ctrl.mode == TH.THR_MODE_SNR_LUT
    assert c_st.cal_status == py_ctrl.cal_status == TH.CAL_OFF
    feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
    check_step(feat, 3.0)

    assert lib.ve_thr_set_cal(ctypes.byref(c_st), -1.0, 0.0, 0.0, TH.CAL_TARGET_ASSET_SNR) == -1
    assert lib.ve_thr_set_cal(ctypes.byref(c_st), 2.35, 3.10, 0.42, TH.CAL_TARGET_ASSET_SNR) == 0
    py_ctrl.set_cal(2.35, 3.10, 0.42, TH.CAL_TARGET_ASSET_SNR)
    assert c_st.cal_status == py_ctrl.cal_status == TH.CAL_READY
    assert c_st.asset_alpha == pytest.approx(py_ctrl.asset_alpha, rel=1e-5)
    for _ in range(10):
        feat = rng.uniform(-0.5, 2.0, size=36).astype(np.float32)
        check_step(feat, float(rng.uniform(0.5, 20.0)))
