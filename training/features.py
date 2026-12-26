"""特征提取（Python 参考实现）。

必须与 firmware/src/features.c 逐项一致：
  1. int16 原始采样 * ADC_SCALE -> float32，去均值
  2. 时域：log10(RMS)、log10(峭度)、偏度、峰值因子
  3. Hann 窗（周期型）-> 1024 点实数 FFT -> 功率谱 |X[k]|^2，k = 1..512
  4. 512 个频点等分为 32 个频带（每带 16 点，375 Hz），取 log10(能量 + EPS)
共 36 维，全部 float32 计算。
"""
from __future__ import annotations

import numpy as np

N = 1024
N_BANDS = 32
BINS_PER_BAND = (N // 2) // N_BANDS  # 16
N_TIME = 4
N_FEATURES = N_TIME + N_BANDS  # 36
ADC_SCALE = np.float32(1.0 / 2048.0)  # g / LSB，int16 对应 ±16 g
EPS = np.float32(1e-12)

_n = np.arange(N, dtype=np.float64)
HANN = (0.5 - 0.5 * np.cos(2.0 * np.pi * _n / N)).astype(np.float32)


def to_int16(x: np.ndarray, adc_range: float = 16.0) -> np.ndarray:
    """模拟 ADC：物理加速度 -> int16（满量程 ±adc_range，默认 ±16 g 即 1/2048 g/LSB）。"""
    scale = np.float32(adc_range / 32768.0)
    q = np.round(np.asarray(x, dtype=np.float32) / scale)
    return np.clip(q, -32768, 32767).astype(np.int16)


def extract(raw: np.ndarray) -> np.ndarray:
    """raw: int16[N] -> float32[36]"""
    assert raw.shape == (N,) and raw.dtype == np.int16
    x = raw.astype(np.float32) * ADC_SCALE
    x = x - np.float32(x.mean(dtype=np.float32))

    m2 = np.float32(np.mean(x * x, dtype=np.float32))
    m3 = np.float32(np.mean(x * x * x, dtype=np.float32))
    m4 = np.float32(np.mean((x * x) * (x * x), dtype=np.float32))
    rms = np.sqrt(m2)
    peak = np.float32(np.max(np.abs(x)))

    f = np.empty(N_FEATURES, dtype=np.float32)
    f[0] = np.log10(rms + np.float32(1e-9))
    f[1] = np.log10(m4 / (m2 * m2 + EPS) + EPS)
    f[2] = m3 / (m2 * rms + EPS)
    f[3] = peak / (rms + np.float32(1e-9))

    spec = np.fft.rfft((x * HANN).astype(np.float32))
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)[1:]  # k=1..512
    bands = power.reshape(N_BANDS, BINS_PER_BAND).sum(axis=1, dtype=np.float32)
    f[N_TIME:] = np.log10(bands + EPS)
    return f


def windows(sig: np.ndarray, hop: int) -> np.ndarray:
    n = 1 + (len(sig) - N) // hop
    if n <= 0:
        return np.empty((0, N), dtype=sig.dtype)
    idx = np.arange(N)[None, :] + hop * np.arange(n)[:, None]
    return sig[idx]
