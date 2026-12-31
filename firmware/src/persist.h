#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "threshold.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VE_PERSIST_MAGIC   0x56454331u /* "VEC1" */
#define VE_PERSIST_VERSION 1u

/* STM32F407VG Sector 11 (0x080E0000, 128 KB) 中的 32 字节（8 字）持久化槽。
 * 采用扇区内追加写入（wear-leveling）+ CRC-16/CCITT-FALSE 校验：
 * 即使写最新槽时意外掉电撕裂，上电扫描仍会自动回退到上一个完整有效代次（seq - 1）。 */
typedef struct {
  uint32_t magic;       /* VE_PERSIST_MAGIC ("VEC1") */
  uint32_t seq;         /* 单调递增代次号（1, 2, 3, ...） */
  uint8_t  version;     /* VE_PERSIST_VERSION (1) */
  uint8_t  mode;        /* VeThresholdMode (0..3) */
  uint8_t  debounce_m;  /* 1..VE_DEBOUNCE_MAX_K */
  uint8_t  debounce_k;  /* 1..VE_DEBOUNCE_MAX_K */
  uint8_t  cal_mute;    /* 0 / 1 */
  uint8_t  cal_valid;   /* 1 = 已校准基线有效, 0 = 仅保存策略/防抖 */
  uint16_t crc16;       /* CRC-16/CCITT-FALSE（计算时本字段置 0） */
  float    asset_alpha; /* 按设备基线倍率（> 0） */
  float    cal_s0;      /* 校准期得分中位数（>= 0） */
  float    cal_iqr;     /* 校准期 IQR（>= 0） */
  float    cal_snr_db;  /* 校准期平均估计 SNR (dB) */
} VeCalPersistRecord;

typedef struct {
  const uint8_t *base;
  size_t size_bytes;
  int (*erase_sector)(void *ctx);
  int (*program_word)(void *ctx, size_t byte_offset, uint32_t word);
  void *ctx;
} VePersistBackend;

/* 纯逻辑接口（供固件与宿主单测共用）。 */
uint16_t ve_persist_record_crc16(const VeCalPersistRecord *rec);
bool ve_persist_record_valid(const VeCalPersistRecord *rec);
void ve_persist_from_state(const VeThresholdState *st, VeCalPersistRecord *out);
int ve_persist_apply_to_state(const VeCalPersistRecord *rec, VeThresholdState *st);

bool ve_persist_load_backend(const VePersistBackend *bk, VeCalPersistRecord *out, uint32_t *out_slot);
int ve_persist_save_backend(const VePersistBackend *bk, const VeThresholdState *st, uint32_t *out_seq);
int ve_persist_erase_backend(const VePersistBackend *bk);

#ifndef VE_PERSIST_HOST_MOCK
/* STM32F407VG Sector 11 硬件 Flash 持久化接口。 */
bool ve_persist_load(VeCalPersistRecord *out);
int ve_persist_save(const VeThresholdState *st, uint32_t *out_seq);
int ve_persist_erase(void);
uint32_t ve_persist_last_seq(void);
#endif

#ifdef __cplusplus
}
#endif
