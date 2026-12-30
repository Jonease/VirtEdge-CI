#include "threshold.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#ifndef VE_THRESHOLD_NO_MODEL_CONFIG
#include "model_config.h"

VeThresholdConfig ve_thr_default_config(void) {
  VeThresholdConfig cfg;
  cfg.static_thr = VE_THRESHOLD;
#ifdef VE_REF_NOISE_BAND_LOG10
  cfg.ref_noise_band_log10 = VE_REF_NOISE_BAND_LOG10;
#else
  cfg.ref_noise_band_log10 = 1.119825f;
#endif
#if defined(VE_SNR_LUT_N) && (VE_SNR_LUT_N > 0)
  cfg.lut_n = (uint8_t)VE_SNR_LUT_N;
  cfg.lut_min_db = VE_SNR_LUT_MIN_DB;
  cfg.lut_thr = VE_SNR_LUT_THR;
#else
  cfg.lut_n = 0u;
  cfg.lut_min_db = NULL;
  cfg.lut_thr = NULL;
#endif
  return cfg;
}
#endif

static float clamp_f(float v, float lo, float hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void insertion_sort_f32(float *a, int n) {
  for (int i = 1; i < n; ++i) {
    const float key = a[i];
    int j = i - 1;
    while (j >= 0 && a[j] > key) {
      a[j + 1] = a[j];
      --j;
    }
    a[j + 1] = key;
  }
}

/* 与 numpy.quantile(..., method="linear") 逐公式一致的线性插值分位数。 */
static float quantile_sorted_f32(const float *a, int n, float q) {
  if (n <= 0) return 0.0f;
  if (n == 1) return a[0];
  const float pos = (float)(n - 1) * q;
  const int lo = (int)pos;
  const int hi = (lo + 1 < n) ? (lo + 1) : (n - 1);
  const float frac = pos - (float)lo;
  return a[lo] + (a[hi] - a[lo]) * frac;
}

static uint8_t popcount16(uint16_t x) {
  uint8_t c = 0u;
  while (x) {
    x &= (uint16_t)(x - 1u);
    ++c;
  }
  return c;
}

void ve_thr_init(VeThresholdState *st, const VeThresholdConfig *cfg, VeThresholdMode default_mode) {
  memset(st, 0, sizeof(*st));
  st->cfg = *cfg;
  st->mode = (uint8_t)((default_mode <= VE_THR_MODE_ASSET_SNR) ? default_mode : VE_THR_MODE_STATIC);
  st->cal_status = (uint8_t)VE_CAL_OFF;
  st->cal_target = VE_CAL_DEFAULT_SAMPLES;
  st->cal_k = VE_CAL_DEFAULT_K;
  st->cal_min_rel_spread = VE_CAL_DEFAULT_MIN_REL_SPREAD;
  st->cal_min_abs_spread = VE_CAL_DEFAULT_MIN_ABS_SPREAD;
  st->asset_alpha = 1.0f;
  st->cal_ref_thr = cfg->static_thr;
  st->cal_tau_base = cfg->static_thr;
  st->debounce_m = 1u;
  st->debounce_k = 1u;
  st->debounce_fill = 0u;
  st->cal_mute = 1u;
  st->debounce_mask = 0u;
}

float ve_estimate_snr_db(const float *features, float ref_noise_band_log10) {
  float qmin[VE_SNR_QUIET_BANDS];
  for (int i = 0; i < VE_SNR_QUIET_BANDS; ++i) {
    qmin[i] = 1e30f;
  }
  for (int b = 0; b < FEAT_N_BANDS; ++b) {
    const float v = features[FEAT_N_TIME + b];
    if (v < qmin[VE_SNR_QUIET_BANDS - 1]) {
      int pos = VE_SNR_QUIET_BANDS - 1;
      while (pos > 0 && v < qmin[pos - 1]) {
        qmin[pos] = qmin[pos - 1];
        --pos;
      }
      qmin[pos] = v;
    }
  }
  float floor_sum = 0.0f;
  for (int i = 0; i < VE_SNR_QUIET_BANDS; ++i) {
    floor_sum += qmin[i];
  }
  const float floor_log10 = floor_sum / (float)VE_SNR_QUIET_BANDS;
  const float snr_db = 10.0f * (ref_noise_band_log10 - floor_log10);
  return clamp_f(snr_db, VE_SNR_MIN_DB, VE_SNR_MAX_DB);
}

float ve_snr_lut_lookup(const VeThresholdConfig *cfg, float snr_db, uint8_t *out_bin) {
  if (!cfg || cfg->lut_n == 0u || !cfg->lut_min_db || !cfg->lut_thr) {
    if (out_bin) *out_bin = 0u;
    return cfg ? cfg->static_thr : 0.0f;
  }
  for (uint8_t i = 0u; i < cfg->lut_n; ++i) {
    if (snr_db >= cfg->lut_min_db[i]) {
      if (out_bin) *out_bin = i;
      return cfg->lut_thr[i];
    }
  }
  const uint8_t last = (uint8_t)(cfg->lut_n - 1u);
  if (out_bin) *out_bin = last;
  return cfg->lut_thr[last];
}

int ve_thr_set_mode(VeThresholdState *st, VeThresholdMode mode) {
  if (!st || (unsigned)mode > (unsigned)VE_THR_MODE_ASSET_SNR) {
    return -1;
  }
  st->mode = (uint8_t)mode;
  return 0;
}

int ve_thr_cal_start(VeThresholdState *st, uint16_t target_samples, float k,
                     float min_rel_spread, float min_abs_spread, VeCalibTargetMode target_mode) {
  if (!st) return -1;
  if (target_samples == 0u) {
    st->cal_target = VE_CAL_DEFAULT_SAMPLES;
  } else if (target_samples < VE_CAL_MIN_SAMPLES) {
    st->cal_target = VE_CAL_MIN_SAMPLES;
  } else if (target_samples > VE_CAL_MAX_SAMPLES) {
    st->cal_target = VE_CAL_MAX_SAMPLES;
  } else {
    st->cal_target = target_samples;
  }

  st->cal_k = (k > 0.0f && !isnan(k)) ? k : VE_CAL_DEFAULT_K;
  st->cal_min_rel_spread =
      (min_rel_spread > 0.0f && !isnan(min_rel_spread)) ? min_rel_spread : VE_CAL_DEFAULT_MIN_REL_SPREAD;
  st->cal_min_abs_spread =
      (min_abs_spread > 0.0f && !isnan(min_abs_spread)) ? min_abs_spread : VE_CAL_DEFAULT_MIN_ABS_SPREAD;

  if (target_mode == VE_CAL_TARGET_ASSET) {
    st->mode = (uint8_t)VE_THR_MODE_ASSET;
  } else if (target_mode == VE_CAL_TARGET_ASSET_SNR) {
    st->mode = (uint8_t)VE_THR_MODE_ASSET_SNR;
  } else {
    const bool use_lut =
        (st->mode == (uint8_t)VE_THR_MODE_SNR_LUT || st->mode == (uint8_t)VE_THR_MODE_ASSET_SNR);
    st->mode = (uint8_t)(use_lut ? VE_THR_MODE_ASSET_SNR : VE_THR_MODE_ASSET);
  }

  st->cal_status = (uint8_t)VE_CAL_COLLECTING;
  st->cal_count = 0u;
  st->cal_ref_sum = 0.0f;
  st->cal_snr_sum = 0.0f;
  st->debounce_mask = 0u;
  st->debounce_fill = 0u;
  return 0;
}

void ve_thr_cal_reset(VeThresholdState *st) {
  if (!st) return;
  st->cal_status = (uint8_t)VE_CAL_OFF;
  st->cal_count = 0u;
  st->cal_ref_sum = 0.0f;
  st->cal_snr_sum = 0.0f;
  st->asset_alpha = 1.0f;
  st->cal_s0 = 0.0f;
  st->cal_iqr = 0.0f;
  st->cal_ref_thr = st->cfg.static_thr;
  st->cal_tau_base = st->cfg.static_thr;
  st->cal_snr_db = 0.0f;
  st->debounce_mask = 0u;
  st->debounce_fill = 0u;
  if (st->mode == (uint8_t)VE_THR_MODE_ASSET) {
    st->mode = (uint8_t)VE_THR_MODE_STATIC;
  } else if (st->mode == (uint8_t)VE_THR_MODE_ASSET_SNR) {
    st->mode = (uint8_t)VE_THR_MODE_SNR_LUT;
  }
}

int ve_thr_set_debounce(VeThresholdState *st, uint8_t m, uint8_t k, bool cal_mute) {
  if (!st) return -1;
  if (k == 0u) {
    m = 1u;
    k = 1u;
  }
  if (k > VE_DEBOUNCE_MAX_K || m == 0u || m > k) {
    return -1;
  }
  st->debounce_m = m;
  st->debounce_k = k;
  st->debounce_mask = 0u;
  st->debounce_fill = 0u;
  st->cal_mute = cal_mute ? 1u : 0u;
  return 0;
}

int ve_thr_set_cal(VeThresholdState *st, float asset_alpha, float cal_s0, float cal_iqr,
                   VeCalibTargetMode target_mode) {
  if (!st || !isfinite(asset_alpha) || asset_alpha <= 0.0f) return -1;
  if (!isfinite(cal_s0) || !isfinite(cal_iqr) || cal_s0 < 0.0f || cal_iqr < 0.0f) return -1;

  if (target_mode == VE_CAL_TARGET_ASSET) {
    st->mode = (uint8_t)VE_THR_MODE_ASSET;
  } else if (target_mode == VE_CAL_TARGET_ASSET_SNR) {
    st->mode = (uint8_t)VE_THR_MODE_ASSET_SNR;
  } else {
    const bool use_lut =
        (st->mode == (uint8_t)VE_THR_MODE_SNR_LUT || st->mode == (uint8_t)VE_THR_MODE_ASSET_SNR);
    st->mode = (uint8_t)(use_lut ? VE_THR_MODE_ASSET_SNR : VE_THR_MODE_ASSET);
  }

  st->asset_alpha = asset_alpha;
  st->cal_ref_thr = st->cfg.static_thr;
  st->cal_tau_base = asset_alpha * st->cfg.static_thr;
  st->cal_s0 = cal_s0;
  st->cal_iqr = cal_iqr;
  st->cal_snr_db = 0.0f;
  st->cal_count = 0u;
  st->cal_ref_sum = 0.0f;
  st->cal_snr_sum = 0.0f;
  st->cal_status = (uint8_t)VE_CAL_READY;
  st->debounce_mask = 0u;
  st->debounce_fill = 0u;
  return 0;
}

static void finish_calibration(VeThresholdState *st) {
  const int n = (int)st->cal_count;
  insertion_sort_f32(st->buf, n);
  const float r25 = quantile_sorted_f32(st->buf, n, 0.25f);
  const float r50 = quantile_sorted_f32(st->buf, n, 0.50f);
  const float r75 = quantile_sorted_f32(st->buf, n, 0.75f);
  float iqr_r = r75 - r25;
  if (iqr_r < 0.0f) iqr_r = 0.0f;

  float spread_r = iqr_r;
  const float rel_floor = st->cal_min_rel_spread * r50;
  if (rel_floor > spread_r) spread_r = rel_floor;
  if (st->cal_min_abs_spread > spread_r) spread_r = st->cal_min_abs_spread;

  st->asset_alpha = r50 + st->cal_k * spread_r;
  st->cal_ref_thr = (n > 0) ? (st->cal_ref_sum / (float)n) : st->cfg.static_thr;
  st->cal_snr_db = (n > 0) ? (st->cal_snr_sum / (float)n) : 0.0f;
  st->cal_s0 = r50 * st->cal_ref_thr;
  st->cal_iqr = iqr_r * st->cal_ref_thr;
  st->cal_tau_base = st->asset_alpha * st->cal_ref_thr;
  st->cal_status = (uint8_t)VE_CAL_READY;
  st->debounce_mask = 0u;
  st->debounce_fill = 0u;
}

void ve_thr_evaluate(VeThresholdState *st, const float *features, float score,
                     VeThresholdDecision *out) {
  uint8_t snr_bin = 0u;
  const float snr_db = ve_estimate_snr_db(features, st->cfg.ref_noise_band_log10);
  const float lut_thr = ve_snr_lut_lookup(&st->cfg, snr_db, &snr_bin);
  const bool uses_lut =
      (st->mode == (uint8_t)VE_THR_MODE_SNR_LUT || st->mode == (uint8_t)VE_THR_MODE_ASSET_SNR);
  const float base_thr = uses_lut ? lut_thr : st->cfg.static_thr;

  bool just_done = false;
  if (st->cal_status == (uint8_t)VE_CAL_COLLECTING) {
    const float ref_thr = (base_thr > 1e-6f) ? base_thr : 1e-6f;
    if (st->cal_count < st->cal_target && st->cal_count < VE_CAL_MAX_SAMPLES) {
      st->buf[st->cal_count++] = score / ref_thr;
      st->cal_ref_sum += ref_thr;
      st->cal_snr_sum += snr_db;
    }
    if (st->cal_count >= st->cal_target) {
      finish_calibration(st);
      just_done = true;
    }
  }

  float eff_thr = base_thr;
  if (st->cal_status == (uint8_t)VE_CAL_READY) {
    if (st->mode == (uint8_t)VE_THR_MODE_ASSET) {
      eff_thr = st->cal_tau_base;
    } else if (st->mode == (uint8_t)VE_THR_MODE_ASSET_SNR) {
      eff_thr = st->asset_alpha * lut_thr;
    }
  }

  const bool raw = score > eff_thr;
  bool anomaly = raw;
  uint8_t hits = raw ? 1u : 0u;

  if (st->cal_mute && st->cal_status == (uint8_t)VE_CAL_COLLECTING) {
    anomaly = false;
    hits = 0u;
  } else if (st->debounce_k > 1u) {
    const uint16_t win_mask =
        (st->debounce_k >= VE_DEBOUNCE_MAX_K) ? 0xFFFFu : (uint16_t)((1u << st->debounce_k) - 1u);
    st->debounce_mask = (uint16_t)(((st->debounce_mask << 1) | (raw ? 1u : 0u)) & win_mask);
    if (st->debounce_fill < st->debounce_k) {
      ++st->debounce_fill;
    }
    hits = popcount16(st->debounce_mask);
    anomaly = (hits >= st->debounce_m);
  }

  out->snr_db = snr_db;
  out->snr_bin = snr_bin;
  out->mode = st->mode;
  out->cal_status = st->cal_status;
  out->cal_just_done = just_done;
  out->base_thr = base_thr;
  out->threshold = eff_thr;
  out->anomaly = anomaly;
  out->raw_anomaly = raw;
  out->alarm_hits = hits;
}
