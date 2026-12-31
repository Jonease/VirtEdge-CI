#include "persist.h"

#include <math.h>
#include <string.h>

#ifndef VE_PERSIST_HOST_MOCK
#include "stm32f4xx.h"

#define VE_FLASH_SECTOR_CAL 11u
#define VE_FLASH_KEY1 0x45670123u
#define VE_FLASH_KEY2 0xCDEF89ABu

extern const uint8_t __flash_cal_start[];
extern const uint8_t __flash_cal_size[];
#endif

typedef char ve_persist_size_check[(sizeof(VeCalPersistRecord) == 32u) ? 1 : -1];

static uint16_t persist_crc16(const uint8_t *data, size_t len) {
  static const uint16_t k_tbl[16] = {
      0x0000u, 0x1021u, 0x2042u, 0x3063u, 0x4084u, 0x50A5u, 0x60C6u, 0x70E7u,
      0x8108u, 0x9129u, 0xA14Au, 0xB16Bu, 0xC18Cu, 0xD1ADu, 0xE1CEu, 0xF1EFu,
  };
  uint16_t crc = 0xFFFFu;
  for (size_t i = 0; i < len; ++i) {
    const uint8_t b = data[i];
    crc = (uint16_t)((crc << 4) ^ k_tbl[((crc >> 12) ^ (b >> 4)) & 0x0Fu]);
    crc = (uint16_t)((crc << 4) ^ k_tbl[((crc >> 12) ^ (b & 0x0Fu)) & 0x0Fu]);
  }
  return crc;
}

uint16_t ve_persist_record_crc16(const VeCalPersistRecord *rec) {
  VeCalPersistRecord tmp = *rec;
  tmp.crc16 = 0u;
  return persist_crc16((const uint8_t *)&tmp, sizeof(tmp));
}

bool ve_persist_record_valid(const VeCalPersistRecord *rec) {
  if (!rec) return false;
  if (rec->magic != VE_PERSIST_MAGIC || rec->version != VE_PERSIST_VERSION) return false;
  if (rec->seq == 0u || rec->seq == 0xFFFFFFFFu) return false;
  if (rec->mode > (uint8_t)VE_THR_MODE_ASSET_SNR) return false;
  if (rec->debounce_k < 1u || rec->debounce_k > VE_DEBOUNCE_MAX_K) return false;
  if (rec->debounce_m < 1u || rec->debounce_m > rec->debounce_k) return false;
  if (rec->cal_mute > 1u || rec->cal_valid > 1u) return false;
  if (!isfinite(rec->asset_alpha) || rec->asset_alpha <= 0.0f) return false;
  if (!isfinite(rec->cal_s0) || rec->cal_s0 < 0.0f) return false;
  if (!isfinite(rec->cal_iqr) || rec->cal_iqr < 0.0f) return false;
  if (!isfinite(rec->cal_snr_db)) return false;
  return ve_persist_record_crc16(rec) == rec->crc16;
}

void ve_persist_from_state(const VeThresholdState *st, VeCalPersistRecord *out) {
  memset(out, 0, sizeof(*out));
  out->magic = VE_PERSIST_MAGIC;
  out->version = VE_PERSIST_VERSION;
  out->mode = st->mode;
  out->debounce_m = st->debounce_m;
  out->debounce_k = st->debounce_k;
  out->cal_mute = st->cal_mute ? 1u : 0u;
  out->cal_valid = (st->cal_status == (uint8_t)VE_CAL_READY) ? 1u : 0u;
  out->asset_alpha = (st->asset_alpha > 0.0f && isfinite(st->asset_alpha)) ? st->asset_alpha : 1.0f;
  out->cal_s0 = (st->cal_s0 >= 0.0f && isfinite(st->cal_s0)) ? st->cal_s0 : 0.0f;
  out->cal_iqr = (st->cal_iqr >= 0.0f && isfinite(st->cal_iqr)) ? st->cal_iqr : 0.0f;
  out->cal_snr_db = isfinite(st->cal_snr_db) ? st->cal_snr_db : 0.0f;
}

int ve_persist_apply_to_state(const VeCalPersistRecord *rec, VeThresholdState *st) {
  if (!st || !ve_persist_record_valid(rec)) return -1;
  if (ve_thr_set_debounce(st, rec->debounce_m, rec->debounce_k, rec->cal_mute != 0u) != 0) {
    return -1;
  }
  if (rec->cal_valid) {
    const VeCalibTargetMode tgt =
        (rec->mode == (uint8_t)VE_THR_MODE_ASSET) ? VE_CAL_TARGET_ASSET : VE_CAL_TARGET_ASSET_SNR;
    if (ve_thr_set_cal(st, rec->asset_alpha, rec->cal_s0, rec->cal_iqr, tgt) != 0) {
      return -1;
    }
    st->cal_snr_db = rec->cal_snr_db;
  }
  return ve_thr_set_mode(st, (VeThresholdMode)rec->mode);
}

static void read_slot(const uint8_t *base, size_t slot_idx, VeCalPersistRecord *out) {
  const volatile uint32_t *src =
      (const volatile uint32_t *)(const void *)(base + slot_idx * sizeof(VeCalPersistRecord));
  uint32_t words[sizeof(VeCalPersistRecord) / sizeof(uint32_t)];
  for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); ++i) {
    words[i] = src[i];
  }
  memcpy(out, words, sizeof(*out));
}

static bool slot_is_erased(const uint8_t *base, size_t slot_idx) {
  const volatile uint32_t *src =
      (const volatile uint32_t *)(const void *)(base + slot_idx * sizeof(VeCalPersistRecord));
  for (size_t i = 0; i < sizeof(VeCalPersistRecord) / sizeof(uint32_t); ++i) {
    if (src[i] != 0xFFFFFFFFu) return false;
  }
  return true;
}

bool ve_persist_load_backend(const VePersistBackend *bk, VeCalPersistRecord *out, uint32_t *out_slot) {
  if (!bk || !bk->base || bk->size_bytes < sizeof(VeCalPersistRecord)) return false;
  const size_t n_slots = bk->size_bytes / sizeof(VeCalPersistRecord);
  bool found = false;
  uint32_t best_seq = 0u;
  uint32_t best_slot = 0u;
  VeCalPersistRecord best;
  memset(&best, 0, sizeof(best));

  for (size_t i = 0; i < n_slots; ++i) {
    const volatile uint32_t *w0 =
        (const volatile uint32_t *)(const void *)(bk->base + i * sizeof(VeCalPersistRecord));
    if (*w0 != VE_PERSIST_MAGIC) continue;
    VeCalPersistRecord cand;
    read_slot(bk->base, i, &cand);
    if (ve_persist_record_valid(&cand) && (!found || cand.seq > best_seq)) {
      found = true;
      best_seq = cand.seq;
      best_slot = (uint32_t)i;
      best = cand;
    }
  }
  if (found) {
    if (out) *out = best;
    if (out_slot) *out_slot = best_slot;
  }
  return found;
}

int ve_persist_save_backend(const VePersistBackend *bk, const VeThresholdState *st, uint32_t *out_seq) {
  if (!bk || !bk->base || !bk->erase_sector || !bk->program_word || !st) return -1;
  if (bk->size_bytes < sizeof(VeCalPersistRecord)) return -1;

  const size_t n_slots = bk->size_bytes / sizeof(VeCalPersistRecord);
  uint32_t best_seq = 0u;
  size_t last_used_plus_one = 0u;

  for (size_t i = 0; i < n_slots; ++i) {
    if (!slot_is_erased(bk->base, i)) {
      last_used_plus_one = i + 1u;
      const volatile uint32_t *w0 =
          (const volatile uint32_t *)(const void *)(bk->base + i * sizeof(VeCalPersistRecord));
      if (*w0 == VE_PERSIST_MAGIC) {
        VeCalPersistRecord cand;
        read_slot(bk->base, i, &cand);
        if (ve_persist_record_valid(&cand) && cand.seq > best_seq) {
          best_seq = cand.seq;
        }
      }
    }
  }

  size_t target_slot = last_used_plus_one;
  if (target_slot >= n_slots || !slot_is_erased(bk->base, target_slot)) {
    if (bk->erase_sector(bk->ctx) != 0) return -2;
    target_slot = 0u;
  }

  VeCalPersistRecord rec;
  ve_persist_from_state(st, &rec);
  rec.seq = (best_seq == 0xFFFFFFFEu) ? 1u : (best_seq + 1u);
  rec.crc16 = ve_persist_record_crc16(&rec);

  uint32_t words[sizeof(VeCalPersistRecord) / sizeof(uint32_t)];
  memcpy(words, &rec, sizeof(words));
  const size_t base_off = target_slot * sizeof(VeCalPersistRecord);
  for (size_t w = 0; w < sizeof(words) / sizeof(words[0]); ++w) {
    if (bk->program_word(bk->ctx, base_off + w * sizeof(uint32_t), words[w]) != 0) {
      return -3;
    }
  }

  VeCalPersistRecord verify;
  read_slot(bk->base, target_slot, &verify);
  if (!ve_persist_record_valid(&verify) || verify.seq != rec.seq || verify.crc16 != rec.crc16) {
    return -4;
  }
  if (out_seq) *out_seq = rec.seq;
  return 0;
}

int ve_persist_erase_backend(const VePersistBackend *bk) {
  if (!bk || !bk->erase_sector) return -1;
  return bk->erase_sector(bk->ctx);
}

#ifndef VE_PERSIST_HOST_MOCK
static uint32_t s_last_persist_seq = 0u;

static void flash_wait_busy(void) {
  while (FLASH->SR & FLASH_SR_BSY) {
  }
}

static void flash_clear_errors(void) {
  FLASH->SR = FLASH_SR_EOP | FLASH_SR_OPERR | FLASH_SR_WRPERR |
              FLASH_SR_PGAERR | FLASH_SR_PGPERR | FLASH_SR_PGSERR;
}

static void flash_unlock(void) {
  if (FLASH->CR & FLASH_CR_LOCK) {
    FLASH->KEYR = VE_FLASH_KEY1;
    FLASH->KEYR = VE_FLASH_KEY2;
  }
}

static void flash_lock(void) { FLASH->CR |= FLASH_CR_LOCK; }

static void flash_flush_dcache(void) {
  if (FLASH->ACR & FLASH_ACR_DCEN) {
    FLASH->ACR &= ~FLASH_ACR_DCEN;
    FLASH->ACR |= FLASH_ACR_DCRST;
    FLASH->ACR &= ~FLASH_ACR_DCRST;
    FLASH->ACR |= FLASH_ACR_DCEN;
  }
}

static int stm32_erase_sector11(void *ctx) {
  (void)ctx;
  const uint32_t primask = __get_PRIMASK();
  __disable_irq();
  flash_wait_busy();
  flash_unlock();
  flash_clear_errors();
  FLASH->CR = FLASH_CR_SER | (VE_FLASH_SECTOR_CAL << FLASH_CR_SNB_Pos) | FLASH_CR_PSIZE_1;
  FLASH->CR |= FLASH_CR_STRT;
  __DSB();
  flash_wait_busy();
  const uint32_t err = FLASH->SR & (FLASH_SR_OPERR | FLASH_SR_WRPERR |
                                    FLASH_SR_PGAERR | FLASH_SR_PGPERR | FLASH_SR_PGSERR);
  FLASH->CR &= ~(FLASH_CR_SER | FLASH_CR_SNB);
  flash_lock();
  flash_flush_dcache();
  if (!primask) __enable_irq();
  return err ? -1 : 0;
}

static int stm32_program_word(void *ctx, size_t byte_offset, uint32_t word) {
  (void)ctx;
  if ((byte_offset & 3u) != 0u || byte_offset + sizeof(uint32_t) > (size_t)__flash_cal_size) {
    return -1;
  }
  const uint32_t primask = __get_PRIMASK();
  __disable_irq();
  flash_wait_busy();
  flash_unlock();
  flash_clear_errors();
  FLASH->CR = FLASH_CR_PG | FLASH_CR_PSIZE_1;
  *(volatile uint32_t *)(void *)(uintptr_t)((uintptr_t)__flash_cal_start + byte_offset) = word;
  __DSB();
  flash_wait_busy();
  const uint32_t err = FLASH->SR & (FLASH_SR_OPERR | FLASH_SR_WRPERR |
                                    FLASH_SR_PGAERR | FLASH_SR_PGPERR | FLASH_SR_PGSERR);
  FLASH->CR &= ~FLASH_CR_PG;
  flash_lock();
  flash_flush_dcache();
  if (!primask) __enable_irq();
  return err ? -1 : 0;
}

static VePersistBackend stm32_backend(void) {
  VePersistBackend bk;
  bk.base = __flash_cal_start;
  bk.size_bytes = (size_t)__flash_cal_size;
  bk.erase_sector = stm32_erase_sector11;
  bk.program_word = stm32_program_word;
  bk.ctx = NULL;
  return bk;
}

bool ve_persist_load(VeCalPersistRecord *out) {
  const VePersistBackend bk = stm32_backend();
  VeCalPersistRecord rec;
  if (!ve_persist_load_backend(&bk, &rec, NULL)) {
    s_last_persist_seq = 0u;
    return false;
  }
  s_last_persist_seq = rec.seq;
  if (out) *out = rec;
  return true;
}

int ve_persist_save(const VeThresholdState *st, uint32_t *out_seq) {
  const VePersistBackend bk = stm32_backend();
  uint32_t seq = 0u;
  const int rc = ve_persist_save_backend(&bk, st, &seq);
  if (rc == 0) {
    s_last_persist_seq = seq;
    if (out_seq) *out_seq = seq;
  }
  return rc;
}

int ve_persist_erase(void) {
  const VePersistBackend bk = stm32_backend();
  const int rc = ve_persist_erase_backend(&bk);
  if (rc == 0) s_last_persist_seq = 0u;
  return rc;
}

uint32_t ve_persist_last_seq(void) { return s_last_persist_seq; }
#endif
