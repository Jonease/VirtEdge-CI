"""自适应阈值参考实现（与 firmware/src/threshold.c 逐公式对齐）。

覆盖两项核心片上机制：
  1. 无监督频谱底噪 SNR 估计与分档阈值查找表（SNR-Binned Threshold LUT）：
     - 直接利用已提取的 32 维频带能量 features[4:36]（零额外 FFT），取最安静的 4 个频带均值
       floor_log10，相对训练集正常基线 0 dB 参考底噪估算环境 SNR (dB)，对局部故障共振峰免疫；
     - 离线标定时由无泄漏跨折（LOLO / LOBO）健康窗在各档噪声下的实测估计 SNR 中位数中点
       自动确定分界，彻底消除 UORED 等异构数据集在强底噪下的得分幅值压缩问题。
  2. 按设备在线稳健基线校准（Per-Asset Online Baseline Calibration）：
     - 投运初期采集前 N 个无故障窗口的归一化得分 r_i = score_i / ref_thr_i；
     - 以中位数 r50 + k * max(IQR_r, min_rel * r50, min_abs) 计算设备倍率 alpha_asset；
     - 既可在纯按设备模式（ASSET）下等价于 s0 + k * max(IQR, sigma_min)，又可与 SNR LUT
       联合构成 ASSET_SNR（eff_thr = alpha_asset * lut_thr(snr_db)），同时抵御跨轴承静态
       本底漂移与时变环境底噪压缩。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

SNR_QUIET_BANDS = 4
SNR_MIN_DB = -30.0
SNR_MAX_DB = 60.0

# 1024 点周期 Hann 窗 + 16 点/频带：单频带理论功率 = 6144 * sigma_fw^2；
# 32 个频带取最小 4 个 log10 能量的经验顺序统计量偏置（纯 AWGN 下 2000 次蒙特卡洛标定，误差 < 0.05 dB）。
HANN_BAND_GAIN = 6144.0
QUIET4_ORD_BIAS_LOG10 = -0.274866

# 固件内 features.c 固定按 1/2048 = 16/32768 缩放 int16，故需折算不同数据集的 adc_range
FW_NOMINAL_ADC_RANGE = 16.0

CAL_MIN_SAMPLES = 4
CAL_DEFAULT_SAMPLES = 32
CAL_MAX_SAMPLES = 128
CAL_DEFAULT_K = 6.0
CAL_DEFAULT_MIN_REL_SPREAD = 0.10
CAL_DEFAULT_MIN_ABS_SPREAD = 0.02

THR_MODE_STATIC = 0
THR_MODE_SNR_LUT = 1
THR_MODE_ASSET = 2
THR_MODE_ASSET_SNR = 3

CAL_OFF = 0
CAL_COLLECTING = 1
CAL_READY = 2

CAL_TARGET_KEEP = 0
CAL_TARGET_ASSET = 1
CAL_TARGET_ASSET_SNR = 2

MODE_NAMES = {
    THR_MODE_STATIC: "static",
    THR_MODE_SNR_LUT: "snr_lut",
    THR_MODE_ASSET: "asset",
    THR_MODE_ASSET_SNR: "asset_snr",
}
NAME_TO_MODE = {v: k for k, v in MODE_NAMES.items()}

# 离线标定 SNR LUT 的默认噪声档位（由干净到低 SNR 严格递减）
DEFAULT_LUT_SNRS: tuple[int | None, ...] = (None, 10, 5, 0)


def ref_noise_band_log10(ref_rms: float, adc_range: float = 16.0) -> float:
    """由训练集健康参考 RMS 与 ADC 满量程解析计算 0 dB 底噪参考频带 log10 能量（零泄漏）。"""
    sigma_fw = max(float(ref_rms) * (FW_NOMINAL_ADC_RANGE / float(adc_range)), 1e-9)
    return math.log10(HANN_BAND_GAIN * sigma_fw * sigma_fw) + QUIET4_ORD_BIAS_LOG10


def estimate_snr_db(features: Sequence[float], ref_floor_log10: float) -> float:
    """与 firmware/src/threshold.c:ve_estimate_snr_db 逐公式一致的无监督 SNR 估计。"""
    bands = sorted(float(features[4 + b]) for b in range(32))
    floor_log10 = sum(bands[:SNR_QUIET_BANDS]) / float(SNR_QUIET_BANDS)
    snr = 10.0 * (float(ref_floor_log10) - floor_log10)
    if snr < SNR_MIN_DB:
        return SNR_MIN_DB
    if snr > SNR_MAX_DB:
        return SNR_MAX_DB
    return snr


def _quantile_sorted(a: list[float], q: float) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    if n == 1:
        return a[0]
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


@dataclass
class ThresholdConfig:
    static_thr: float
    ref_noise_band_log10: float
    lut_min_db: list[float] = field(default_factory=list)
    lut_thr: list[float] = field(default_factory=list)
    lut_labels: list[str] = field(default_factory=list)

    def lookup_snr_lut(self, snr_db: float) -> tuple[float, int]:
        if not self.lut_min_db or not self.lut_thr:
            return self.static_thr, 0
        for idx, min_db in enumerate(self.lut_min_db):
            if snr_db >= min_db:
                return float(self.lut_thr[idx]), idx
        last = len(self.lut_thr) - 1
        return float(self.lut_thr[last]), last

    def to_dict(self) -> dict:
        return {
            "static_threshold": float(self.static_thr),
            "ref_noise_band_log10": float(self.ref_noise_band_log10),
            "snr_lut": [
                {
                    "bin": i,
                    "label": self.lut_labels[i] if i < len(self.lut_labels) else f"bin{i}",
                    "min_snr_db": float(self.lut_min_db[i]),
                    "threshold": float(self.lut_thr[i]),
                }
                for i in range(len(self.lut_thr))
            ],
        }


def build_snr_lut_from_calibration(
    snr_specs: Sequence[int | None],
    bin_est_snrs: Sequence[Sequence[float]],
    bin_thresholds: Sequence[float],
    static_thr: float,
    ref_floor_log10: float,
    *,
    min_separation_db: float = 0.5,
) -> ThresholdConfig:
    """由无泄漏跨折健康窗的实测估算 SNR 分布与各档阈值自动构建严格单调降序的 SNR LUT。

    相邻档位的切换边界取两档健康窗实测估计 SNR 中位数的中点，天然适配不同数据集的固有宽带底噪；
    若某数据集本身固有底噪过高导致相邻两档几乎重合（< min_separation_db），自动合并保留更稳健档位。
    """
    assert len(snr_specs) == len(bin_est_snrs) == len(bin_thresholds)
    entries = []
    for spec, ests, thr in zip(snr_specs, bin_est_snrs, bin_thresholds):
        arr = sorted(float(v) for v in ests)
        med = _quantile_sorted(arr, 0.50) if arr else (-100.0 if spec is None else float(spec))
        label = "clean" if spec is None else f"{int(spec)}dB"
        entries.append({"label": label, "med_snr": med, "thr": float(thr)})

    # 按实测 SNR 中位数严格降序排列，过滤重叠档位
    entries.sort(key=lambda e: e["med_snr"], reverse=True)
    merged: list[dict] = []
    for item in entries:
        if not merged:
            merged.append(item)
            continue
        if merged[-1]["med_snr"] - item["med_snr"] < min_separation_db:
            # 合并几乎不可分辨的相邻档位：保留较高阈值以避免误报激增
            merged[-1]["thr"] = max(merged[-1]["thr"], item["thr"])
            merged[-1]["label"] = f"{merged[-1]['label']}+{item['label']}"
        else:
            merged.append(item)

    min_dbs: list[float] = []
    for i in range(len(merged) - 1):
        min_dbs.append(0.5 * (merged[i]["med_snr"] + merged[i + 1]["med_snr"]))
    min_dbs.append(-100.0)

    return ThresholdConfig(
        static_thr=float(static_thr),
        ref_noise_band_log10=float(ref_floor_log10),
        lut_min_db=min_dbs,
        lut_thr=[m["thr"] for m in merged],
        lut_labels=[m["label"] for m in merged],
    )


@dataclass
class ThresholdDecision:
    snr_db: float
    snr_bin: int
    mode: int
    cal_status: int
    cal_just_done: bool
    base_thr: float
    threshold: float
    anomaly: bool
    raw_anomaly: bool = False
    alarm_hits: int = 0


DEBOUNCE_MAX_K = 16


class AdaptiveThresholdController:
    """与 firmware/src/threshold.c:VeThresholdState 逐步骤对齐的 Python 控制器。"""

    def __init__(self, cfg: ThresholdConfig, default_mode: int = THR_MODE_SNR_LUT):
        self.cfg = cfg
        self.mode = default_mode if THR_MODE_STATIC <= default_mode <= THR_MODE_ASSET_SNR else THR_MODE_STATIC
        self.cal_status = CAL_OFF
        self.cal_target = CAL_DEFAULT_SAMPLES
        self.cal_count = 0
        self.cal_k = CAL_DEFAULT_K
        self.cal_min_rel_spread = CAL_DEFAULT_MIN_REL_SPREAD
        self.cal_min_abs_spread = CAL_DEFAULT_MIN_ABS_SPREAD
        self.asset_alpha = 1.0
        self.cal_s0 = 0.0
        self.cal_iqr = 0.0
        self.cal_tau_base = float(cfg.static_thr)
        self.cal_ref_thr = float(cfg.static_thr)
        self.cal_snr_db = 0.0
        self._cal_ref_sum = 0.0
        self._cal_snr_sum = 0.0
        self._buf: list[float] = []
        self.debounce_m = 1
        self.debounce_k = 1
        self.debounce_fill = 0
        self.cal_mute = True
        self.debounce_mask = 0

    def set_mode(self, mode: int) -> None:
        if not (THR_MODE_STATIC <= mode <= THR_MODE_ASSET_SNR):
            raise ValueError(f"invalid threshold mode: {mode}")
        self.mode = mode

    def cal_start(
        self,
        target_samples: int = 0,
        k: float = 0.0,
        min_rel_spread: float = 0.0,
        min_abs_spread: float = 0.0,
        target_mode: int = CAL_TARGET_KEEP,
    ) -> None:
        if target_samples == 0:
            self.cal_target = CAL_DEFAULT_SAMPLES
        else:
            self.cal_target = max(CAL_MIN_SAMPLES, min(CAL_MAX_SAMPLES, int(target_samples)))
        self.cal_k = float(k) if (k > 0.0 and not math.isnan(k)) else CAL_DEFAULT_K
        self.cal_min_rel_spread = (
            float(min_rel_spread)
            if (min_rel_spread > 0.0 and not math.isnan(min_rel_spread))
            else CAL_DEFAULT_MIN_REL_SPREAD
        )
        self.cal_min_abs_spread = (
            float(min_abs_spread)
            if (min_abs_spread > 0.0 and not math.isnan(min_abs_spread))
            else CAL_DEFAULT_MIN_ABS_SPREAD
        )
        if target_mode == CAL_TARGET_ASSET:
            self.mode = THR_MODE_ASSET
        elif target_mode == CAL_TARGET_ASSET_SNR:
            self.mode = THR_MODE_ASSET_SNR
        else:
            uses_lut = self.mode in (THR_MODE_SNR_LUT, THR_MODE_ASSET_SNR)
            self.mode = THR_MODE_ASSET_SNR if uses_lut else THR_MODE_ASSET

        self.cal_status = CAL_COLLECTING
        self.cal_count = 0
        self._cal_ref_sum = 0.0
        self._cal_snr_sum = 0.0
        self._buf = []
        self.debounce_mask = 0
        self.debounce_fill = 0

    def cal_reset(self) -> None:
        self.cal_status = CAL_OFF
        self.cal_count = 0
        self._cal_ref_sum = 0.0
        self._cal_snr_sum = 0.0
        self._buf = []
        self.asset_alpha = 1.0
        self.cal_s0 = 0.0
        self.cal_iqr = 0.0
        self.cal_ref_thr = float(self.cfg.static_thr)
        self.cal_tau_base = float(self.cfg.static_thr)
        self.cal_snr_db = 0.0
        self.debounce_mask = 0
        self.debounce_fill = 0
        if self.mode == THR_MODE_ASSET:
            self.mode = THR_MODE_STATIC
        elif self.mode == THR_MODE_ASSET_SNR:
            self.mode = THR_MODE_SNR_LUT

    def set_debounce(self, m: int, k: int, cal_mute: bool = True) -> None:
        if k == 0:
            m, k = 1, 1
        if k > DEBOUNCE_MAX_K or m < 1 or m > k:
            raise ValueError(f"invalid debounce m={m}, k={k}")
        self.debounce_m = int(m)
        self.debounce_k = int(k)
        self.debounce_mask = 0
        self.debounce_fill = 0
        self.cal_mute = bool(cal_mute)

    def set_cal(
        self,
        asset_alpha: float,
        cal_s0: float = 0.0,
        cal_iqr: float = 0.0,
        target_mode: int = CAL_TARGET_KEEP,
    ) -> None:
        if not math.isfinite(asset_alpha) or asset_alpha <= 0.0:
            raise ValueError(f"invalid asset_alpha: {asset_alpha}")
        if not math.isfinite(cal_s0) or not math.isfinite(cal_iqr) or cal_s0 < 0.0 or cal_iqr < 0.0:
            raise ValueError(f"invalid cal_s0/cal_iqr: {cal_s0}, {cal_iqr}")
        if target_mode == CAL_TARGET_ASSET:
            self.mode = THR_MODE_ASSET
        elif target_mode == CAL_TARGET_ASSET_SNR:
            self.mode = THR_MODE_ASSET_SNR
        else:
            uses_lut = self.mode in (THR_MODE_SNR_LUT, THR_MODE_ASSET_SNR)
            self.mode = THR_MODE_ASSET_SNR if uses_lut else THR_MODE_ASSET

        self.asset_alpha = float(asset_alpha)
        self.cal_ref_thr = float(self.cfg.static_thr)
        self.cal_tau_base = self.asset_alpha * float(self.cfg.static_thr)
        self.cal_s0 = float(cal_s0)
        self.cal_iqr = float(cal_iqr)
        self.cal_snr_db = 0.0
        self.cal_count = 0
        self._cal_ref_sum = 0.0
        self._cal_snr_sum = 0.0
        self._buf = []
        self.cal_status = CAL_READY
        self.debounce_mask = 0
        self.debounce_fill = 0

    def _finish_calibration(self) -> None:
        arr = sorted(self._buf)
        n = len(arr)
        r25 = _quantile_sorted(arr, 0.25)
        r50 = _quantile_sorted(arr, 0.50)
        r75 = _quantile_sorted(arr, 0.75)
        iqr_r = max(0.0, r75 - r25)
        spread_r = max(iqr_r, self.cal_min_rel_spread * r50, self.cal_min_abs_spread)

        self.asset_alpha = r50 + self.cal_k * spread_r
        self.cal_ref_thr = (self._cal_ref_sum / n) if n > 0 else float(self.cfg.static_thr)
        self.cal_snr_db = (self._cal_snr_sum / n) if n > 0 else 0.0
        self.cal_s0 = r50 * self.cal_ref_thr
        self.cal_iqr = iqr_r * self.cal_ref_thr
        self.cal_tau_base = self.asset_alpha * self.cal_ref_thr
        self.cal_status = CAL_READY
        self.debounce_mask = 0
        self.debounce_fill = 0

    def evaluate(self, features: Sequence[float], score: float) -> ThresholdDecision:
        snr_db = estimate_snr_db(features, self.cfg.ref_noise_band_log10)
        lut_thr, snr_bin = self.cfg.lookup_snr_lut(snr_db)
        uses_lut = self.mode in (THR_MODE_SNR_LUT, THR_MODE_ASSET_SNR)
        base_thr = lut_thr if uses_lut else float(self.cfg.static_thr)

        just_done = False
        if self.cal_status == CAL_COLLECTING:
            ref_thr = base_thr if base_thr > 1e-6 else 1e-6
            if self.cal_count < self.cal_target and self.cal_count < CAL_MAX_SAMPLES:
                self._buf.append(float(score) / ref_thr)
                self.cal_count += 1
                self._cal_ref_sum += ref_thr
                self._cal_snr_sum += snr_db
            if self.cal_count >= self.cal_target:
                self._finish_calibration()
                just_done = True

        eff_thr = base_thr
        if self.cal_status == CAL_READY:
            if self.mode == THR_MODE_ASSET:
                eff_thr = self.cal_tau_base
            elif self.mode == THR_MODE_ASSET_SNR:
                eff_thr = self.asset_alpha * lut_thr

        raw = float(score) > eff_thr
        anomaly = raw
        hits = 1 if raw else 0

        if self.cal_mute and self.cal_status == CAL_COLLECTING:
            anomaly = False
            hits = 0
        elif self.debounce_k > 1:
            win_mask = 0xFFFF if self.debounce_k >= DEBOUNCE_MAX_K else ((1 << self.debounce_k) - 1)
            self.debounce_mask = ((self.debounce_mask << 1) | (1 if raw else 0)) & win_mask
            if self.debounce_fill < self.debounce_k:
                self.debounce_fill += 1
            hits = self.debounce_mask.bit_count()
            anomaly = hits >= self.debounce_m

        return ThresholdDecision(
            snr_db=snr_db,
            snr_bin=snr_bin,
            mode=self.mode,
            cal_status=self.cal_status,
            cal_just_done=just_done,
            base_thr=base_thr,
            threshold=eff_thr,
            anomaly=anomaly,
            raw_anomaly=raw,
            alarm_hits=hits,
        )
