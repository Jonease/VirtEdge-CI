"""数据集无关的预处理、防泄漏断言、频谱与 ADC 动态范围诊断工具。"""
from __future__ import annotations

import dataclasses
from typing import Iterable, Mapping

import numpy as np
import scipy.signal

FS_TARGET = 12_000
WINDOW_LEN = 1024


@dataclasses.dataclass(frozen=True)
class SignalRecord:
    """单个振动记录（已统一至 12 kHz，float32）。"""
    dataset: str
    bearing_id: str
    condition: str
    file_id: str
    label: int             # 0 = 正常, 1 = 异常/故障
    fault_group: str       # 例如 "normal", "IR", "OR", "developing_IR", "real_OR"
    signal_12k: np.ndarray # 1D float32 @ 12 kHz
    raw_fs: float
    raw_max_abs: float
    raw_std: float
    highfreq_power_ratio: float | None = None  # >6 kHz 功率占比（Welch）


def resample_to_12k(
    sig: np.ndarray,
    up: int,
    down: int,
    *,
    trim_windows: int = 0,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """使用零相位抗混叠多相 FIR 滤波器将信号重采样至 12 kHz。

    当 trim_windows > 0 且重采样后长度足够时，丢弃首尾各 trim_windows 个窗口，
    以避免抗混叠 FIR 滤波边界瞬态进入特征提取。
    """
    x = np.asarray(sig, dtype=np.float64).ravel()
    if x.size == 0:
        return np.empty(0, dtype=np.float32)
    if up == down:
        y = x
    else:
        y = scipy.signal.resample_poly(x, up, down)
    if trim_windows > 0:
        trim = trim_windows * window_len
        if len(y) >= 2 * trim + window_len:
            y = y[trim:-trim]
    return y.astype(np.float32)


def spectral_power_above_cutoff(
    sig: np.ndarray,
    fs: float,
    cutoff_hz: float = 6000.0,
    nperseg: int = 4096,
) -> float:
    """Welch PSD 估计 cutoff_hz 以上频率功率占总功率的比例（不含 DC）。"""
    x = np.asarray(sig, dtype=np.float64).ravel()
    x = x - np.mean(x)
    if x.size < 64 or fs <= 2.0 * cutoff_hz:
        return 0.0
    nseg = min(nperseg, x.size)
    freqs, psd = scipy.signal.welch(x, fs=fs, nperseg=nseg)
    mask_nonzero = freqs > 0.0
    total = float(np.trapezoid(psd[mask_nonzero], freqs[mask_nonzero]))
    if total <= 0.0:
        return 0.0
    mask_hi = freqs > cutoff_hz
    hi = float(np.trapezoid(psd[mask_hi], freqs[mask_hi])) if np.any(mask_hi) else 0.0
    return float(np.clip(hi / total, 0.0, 1.0))


def extract_highfreq_envelope_features(
    sig_raw: np.ndarray,
    fs_raw: float,
    up: int,
    down: int,
    *,
    window_len: int = WINDOW_LEN,
    hop: int = 512,
    trim_windows: int = 0,
    lowcut_hz: float = 6000.0,
) -> np.ndarray:
    """6 kHz 截断敏感性分析用：在 12 kHz 抽取前提取 >6 kHz 带通包络的 2 维统计特征。

    返回 shape = (n_windows, 2)，列为 [log10(env_rms), log10(env_kurtosis)]，
    与 resample_to_12k 后的窗口一一对齐。仅用于离线敏感性消融，不改变固件 36 维特征。
    """
    x = np.asarray(sig_raw, dtype=np.float64).ravel()
    nyq = 0.5 * fs_raw
    if x.size < 128 or nyq <= lowcut_hz * 1.05:
        y12 = resample_to_12k(x, up, down, trim_windows=trim_windows, window_len=window_len)
        n_win = max(0, 1 + (len(y12) - window_len) // hop)
        return np.zeros((n_win, 2), dtype=np.float32)

    sos = scipy.signal.butter(4, lowcut_hz / nyq, btype="highpass", output="sos")
    xh = scipy.signal.sosfiltfilt(sos, x - np.mean(x))
    env = np.abs(scipy.signal.hilbert(xh))
    env_12k = resample_to_12k(env, up, down, trim_windows=trim_windows, window_len=window_len)

    n_win = 1 + (len(env_12k) - window_len) // hop
    if n_win <= 0:
        return np.empty((0, 2), dtype=np.float32)
    idx = np.arange(window_len)[None, :] + hop * np.arange(n_win)[:, None]
    w = env_12k[idx].astype(np.float64)
    w_c = w - w.mean(axis=1, keepdims=True)
    m2 = np.mean(w_c * w_c, axis=1)
    m4 = np.mean((w_c * w_c) ** 2, axis=1)
    rms = np.sqrt(np.mean(w * w, axis=1))
    kurt = m4 / (m2 * m2 + 1e-12)
    f0 = np.log10(rms + 1e-9)
    f1 = np.log10(kurt + 1e-12)
    return np.stack([f0, f1], axis=1).astype(np.float32)


def adc_saturation_report(signals: Iterable[np.ndarray], adc_range: float = 16.0) -> dict:
    """审计信号在 ±adc_range (默认 ±16 g) 量程下的饱和截断风险。"""
    max_abs = 0.0
    p99_list = []
    n_total = 0
    n_clipped = 0
    for s in signals:
        a = np.abs(np.asarray(s, dtype=np.float64).ravel())
        if a.size == 0:
            continue
        max_abs = max(max_abs, float(a.max()))
        p99_list.append(float(np.quantile(a, 0.99)))
        n_total += int(a.size)
        n_clipped += int(np.sum(a > adc_range))
    return {
        "adc_range": float(adc_range),
        "max_abs": max_abs,
        "median_file_p99_abs": float(np.median(p99_list)) if p99_list else 0.0,
        "n_samples": n_total,
        "n_clipped": n_clipped,
        "clipped_ratio": float(n_clipped / max(1, n_total)),
    }


def assert_disjoint_splits(splits: Mapping[str, Iterable[str]], *, context: str = "") -> None:
    """对所有划分集合做两两交集断言，确保严格零交叉、无泄漏。"""
    names = list(splits.keys())
    sets = {k: set(v) for k, v in splits.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = sets[a] & sets[b]
            if inter:
                prefix = f"[{context}] " if context else ""
                sample = sorted(inter)[:5]
                raise AssertionError(
                    f"{prefix}Data leakage detected between '{a}' and '{b}': "
                    f"{len(inter)} overlapping items (e.g. {sample})"
                )
