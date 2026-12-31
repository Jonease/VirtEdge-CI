#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "features.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 32 个频带中最安静的 4 个频带用于无监督环境底噪 SNR 估计（对局部故障共振峰免疫）。 */
#define VE_SNR_QUIET_BANDS 4
#define VE_SNR_MIN_DB (-30.0f)
#define VE_SNR_MAX_DB 60.0f

/* 按设备在线基线校准静态缓冲上限（128 * 4 B = 512 B，零堆分配）。 */
#define VE_CAL_MIN_SAMPLES 4u
#define VE_CAL_DEFAULT_SAMPLES 32u
#define VE_CAL_MAX_SAMPLES 128u

#define VE_CAL_DEFAULT_K 6.0f
#define VE_CAL_DEFAULT_MIN_REL_SPREAD 0.10f
#define VE_CAL_DEFAULT_MIN_ABS_SPREAD 0.02f

/* 片上 M-of-K 滑动窗口告警防抖上限（16 bit 移位寄存器，仅占 2 B RAM）。 */
#define VE_DEBOUNCE_MAX_K 16u

typedef enum {
  VE_THR_MODE_STATIC = 0,     /* 全局单一静态阈值 VE_THRESHOLD */
  VE_THR_MODE_SNR_LUT = 1,    /* 无监督 SNR 分档查找表阈值 */
  VE_THR_MODE_ASSET = 2,      /* 按设备在线稳健基线校准 (s0 + k*max(IQR, ...)) */
  VE_THR_MODE_ASSET_SNR = 3,  /* 按设备基线倍率 × SNR 分档 LUT 联合自适应 */
} VeThresholdMode;

typedef enum {
  VE_CAL_OFF = 0,
  VE_CAL_COLLECTING = 1,
  VE_CAL_READY = 2,
} VeCalibStatus;

typedef enum {
  VE_CAL_TARGET_KEEP = 0,      /* 沿用当前是否启用 SNR LUT */
  VE_CAL_TARGET_ASSET = 1,     /* 强制纯按设备校准模式 (VE_THR_MODE_ASSET) */
  VE_CAL_TARGET_ASSET_SNR = 2, /* 强制按设备 + SNR LUT 联合模式 (VE_THR_MODE_ASSET_SNR) */
} VeCalibTargetMode;

typedef struct {
  float static_thr;             /* 全局静态回退阈值 VE_THRESHOLD */
  float ref_noise_band_log10;   /* 0 dB 参考底噪的最小 4 频带 log10 能量基准 */
  uint8_t lut_n;                /* SNR LUT 档位数（0 表示退化为 static_thr） */
  const float *lut_min_db;      /* 各档位 SNR 下界（严格降序，长度 lut_n） */
  const float *lut_thr;         /* 各档位无监督标定阈值（长度 lut_n） */
} VeThresholdConfig;

typedef struct {
  VeThresholdConfig cfg;
  uint8_t mode;             /* VeThresholdMode */
  uint8_t cal_status;       /* VeCalibStatus */
  uint16_t cal_target;      /* 目标健康校准窗口数 [4..128] */
  uint16_t cal_count;       /* 已采集窗口数 */
  float cal_k;              /* IQR 展宽系数（默认 6.0） */
  float cal_min_rel_spread; /* 最小相对展宽（默认 0.10 * r50） */
  float cal_min_abs_spread; /* 最小绝对展宽（相对基准阈值的比例，默认 0.02） */

  /* 校准产出与遥测快照 */
  float asset_alpha;        /* 有效阈值相对基准阈值的稳健倍率 */
  float cal_s0;             /* 校准期得分中位数（原始分数尺度） */
  float cal_iqr;            /* 校准期得分四分位距（原始分数尺度） */
  float cal_tau_base;       /* 校准参考条件下的按设备阈值 */
  float cal_ref_thr;        /* 校准期基准阈值均值 */
  float cal_snr_db;         /* 校准期平均估计 SNR (dB) */

  /* 采集期累加器与静态缓冲 */
  float cal_ref_sum;
  float cal_snr_sum;
  float buf[VE_CAL_MAX_SAMPLES];

  /* 片上 M-of-K 告警防抖与校准期告警抑制（零堆，共 6 B） */
  uint8_t debounce_m;       /* 触发告警所需命中数 [1..debounce_k]，默认 1 */
  uint8_t debounce_k;       /* 滑动窗口长度 [1..16]，默认 1（即时模式） */
  uint8_t debounce_fill;    /* 当前已进入窗口的帧数 [0..debounce_k] */
  uint8_t cal_mute;         /* 1=校准采集期抑制误报输出（默认 1），0=允许输出 */
  uint16_t debounce_mask;   /* 最近 debounce_k 帧的原始越限位图（bit0 为最新帧） */
} VeThresholdState;

typedef struct {
  float snr_db;        /* 无监督频谱底噪估计 SNR (dB) */
  uint8_t snr_bin;     /* 命中的 SNR LUT 档位索引 */
  uint8_t mode;        /* 当前生效的阈值模式 */
  uint8_t cal_status;  /* 当前校准状态 (0=off, 1=collecting, 2=ready) */
  bool cal_just_done;  /* 本帧是否刚刚完成设备基线校准 */
  float base_thr;      /* 校准前基准阈值（static 或 SNR LUT） */
  float threshold;     /* 最终生效判定阈值 */
  bool anomaly;        /* 经校准期抑制与 M-of-K 防抖后的最终告警输出 */
  bool raw_anomaly;    /* 单帧瞬时 score > threshold 原始越限标记 */
  uint8_t alarm_hits;  /* 当前 K 窗内的原始越限命中数 */
} VeThresholdDecision;

#ifndef VE_THRESHOLD_NO_MODEL_CONFIG
/* 返回由 firmware/model/model_config.h 导出的默认配置。 */
VeThresholdConfig ve_thr_default_config(void);
#endif

void ve_thr_init(VeThresholdState *st, const VeThresholdConfig *cfg, VeThresholdMode default_mode);

/* 从已计算的 36 维特征（features[4..35] 为 32 个频带 log10 能量）无监督估计 SNR (dB)。 */
float ve_estimate_snr_db(const float *features, float ref_noise_band_log10);

/* 按降序下界查找表匹配对应 SNR 档位阈值。 */
float ve_snr_lut_lookup(const VeThresholdConfig *cfg, float snr_db, uint8_t *out_bin);

/* 切换阈值策略模式（保留已完成的校准参数）。成功返回 0，非法模式返回 -1。 */
int ve_thr_set_mode(VeThresholdState *st, VeThresholdMode mode);

/* 启动按设备在线健康基线校准。参数 <= 0 时自动采用默认值。 */
int ve_thr_cal_start(VeThresholdState *st, uint16_t target_samples, float k,
                     float min_rel_spread, float min_abs_spread, VeCalibTargetMode target_mode);

/* 重置/清除已校准基线；若当前处于 ASSET / ASSET_SNR 模式，自动回退至 STATIC / SNR_LUT。 */
void ve_thr_cal_reset(VeThresholdState *st);

/* 配置片上 M-of-K 告警防抖与校准期告警抑制（k=0 复位为 1/1 即时模式）。成功返回 0，非法参数返回 -1。 */
int ve_thr_set_debounce(VeThresholdState *st, uint8_t m, uint8_t k, bool cal_mute);

/* 注入/恢复持久化保存的按设备校准参数（无需重新采集），立即进入 CAL_READY 状态。成功返回 0，非法返回 -1。 */
int ve_thr_set_cal(VeThresholdState *st, float asset_alpha, float cal_s0, float cal_iqr,
                   VeCalibTargetMode target_mode);

/* 对单帧特征与重构分数执行无监督 SNR 估计、在线校准采集/收口与自适应异常判定。 */
void ve_thr_evaluate(VeThresholdState *st, const float *features, float score,
                     VeThresholdDecision *out);

#ifdef __cplusplus
}
#endif
