#include "features.h"

#include <math.h>

#include "arm_math.h"

#define EPS 1e-12f

static arm_rfft_fast_instance_f32 s_rfft;
static float s_hann[FEAT_N];
static float s_buf[FEAT_N];
static float s_spec[FEAT_N];

int features_init(void) {
  for (int n = 0; n < FEAT_N; ++n) {
    /* 周期型 Hann 窗，用 double 计算后截断为 float，与 numpy 一致 */
    s_hann[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)FEAT_N));
  }
  return arm_rfft_fast_init_1024_f32(&s_rfft) == ARM_MATH_SUCCESS ? 0 : -1;
}

void features_extract(const int16_t *raw, float *out) {
  /* 1. 反量化 + 去均值 */
  float sum = 0.0f;
  for (int i = 0; i < FEAT_N; ++i) {
    s_buf[i] = (float)raw[i] * FEAT_ADC_SCALE;
    sum += s_buf[i];
  }
  const float mean = sum / (float)FEAT_N;

  /* 2. 时域统计量 */
  float s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, peak = 0.0f;
  for (int i = 0; i < FEAT_N; ++i) {
    const float x = s_buf[i] - mean;
    const float x2 = x * x;
    s2 += x2;
    s3 += x2 * x;
    s4 += x2 * x2;
    const float a = fabsf(x);
    if (a > peak) peak = a;
    s_buf[i] = x * s_hann[i];  /* 原地加窗，供 FFT 使用 */
  }
  const float m2 = s2 / (float)FEAT_N;
  const float m3 = s3 / (float)FEAT_N;
  const float m4 = s4 / (float)FEAT_N;
  const float rms = sqrtf(m2);

  out[0] = log10f(rms + 1e-9f);
  out[1] = log10f(m4 / (m2 * m2 + EPS) + EPS);
  out[2] = m3 / (m2 * rms + EPS);
  out[3] = peak / (rms + 1e-9f);

  /* 3. 1024 点实数 FFT（会破坏输入缓冲区）
   *    输出打包格式：[0]=DC 实部, [1]=Nyquist 实部, 之后为 k=1..511 的 (re, im) */
  arm_rfft_fast_f32(&s_rfft, s_buf, s_spec, 0);

  /* 4. 频带能量：k = 1..512，每 16 点一个频带 */
  for (int b = 0; b < FEAT_N_BANDS; ++b) {
    float e = 0.0f;
    for (int j = 0; j < FEAT_BINS_PER_BAND; ++j) {
      const int k = 1 + b * FEAT_BINS_PER_BAND + j;
      if (k == FEAT_N / 2) {
        e += s_spec[1] * s_spec[1];
      } else {
        const float re = s_spec[2 * k], im = s_spec[2 * k + 1];
        e += re * re + im * im;
      }
    }
    out[FEAT_N_TIME + b] = log10f(e + EPS);
  }
}
