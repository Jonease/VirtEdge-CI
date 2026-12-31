#include "features.h"

#include <math.h>

#include "arm_math.h"
#include "hann_table.h"

#define EPS 1e-12f

static arm_rfft_fast_instance_f32 s_rfft;
static float s_buf[FEAT_N];
static float s_spec[FEAT_N];

int features_init(void) {
  return arm_rfft_fast_init_1024_f32(&s_rfft) == ARM_MATH_SUCCESS ? 0 : -1;
}

void features_extract(const int16_t *raw, float *out) {
  /* 1. 整型精确求和计算均值，避免首次循环多余的浮点写/读 s_buf */
  int32_t sum_i = 0;
  for (int i = 0; i < FEAT_N; ++i) {
    sum_i += raw[i];
  }
  const float mean = (float)sum_i * (FEAT_ADC_SCALE / (float)FEAT_N);

  /* 2. 时域统计量 + 无分支对称 Hann 加窗（查 Flash 半表 k_hann_half[0..512]） */
  float s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, peak = 0.0f;
  for (int i = 0; i <= FEAT_N / 2; ++i) {
    const float x = (float)raw[i] * FEAT_ADC_SCALE - mean;
    const float x2 = x * x;
    s2 += x2;
    s3 += x2 * x;
    s4 += x2 * x2;
    const float a = fabsf(x);
    if (a > peak) peak = a;
    s_buf[i] = x * k_hann_half[i];
  }
  for (int i = FEAT_N / 2 + 1; i < FEAT_N; ++i) {
    const float x = (float)raw[i] * FEAT_ADC_SCALE - mean;
    const float x2 = x * x;
    s2 += x2;
    s3 += x2 * x;
    s4 += x2 * x2;
    const float a = fabsf(x);
    if (a > peak) peak = a;
    s_buf[i] = x * k_hann_half[FEAT_N - i];
  }
  const float inv_n = 1.0f / (float)FEAT_N;
  const float m2 = s2 * inv_n;
  const float m3 = s3 * inv_n;
  const float m4 = s4 * inv_n;
  const float rms = sqrtf(m2);

  out[0] = log10f(rms + 1e-9f);
  out[1] = log10f(m4 / (m2 * m2 + EPS) + EPS);
  out[2] = m3 / (m2 * rms + EPS);
  out[3] = peak / (rms + 1e-9f);

  /* 3. 1024 点实数 FFT（会破坏输入缓冲区）
   *    输出打包格式：[0]=DC 实部, [1]=Nyquist 实部, 之后为 k=1..511 的 (re, im) */
  arm_rfft_fast_f32(&s_rfft, s_buf, s_spec, 0);

  /* 4. 复用已释放的 s_buf 存放 k=1..512 功率谱（CMSIS-DSP 4x 展开）并按 16 点聚合 32 频带 */
  arm_cmplx_mag_squared_f32(s_spec + 2, s_buf, FEAT_N / 2 - 1);
  s_buf[FEAT_N / 2 - 1] = s_spec[1] * s_spec[1];

  for (int b = 0; b < FEAT_N_BANDS; ++b) {
    const float *p = &s_buf[b * FEAT_BINS_PER_BAND];
    float e = 0.0f;
    for (int j = 0; j < FEAT_BINS_PER_BAND; ++j) {
      e += p[j];
    }
    out[FEAT_N_TIME + b] = log10f(e + EPS);
  }
}
