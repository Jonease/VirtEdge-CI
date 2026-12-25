#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FEAT_N 1024
#define FEAT_N_BANDS 32
#define FEAT_BINS_PER_BAND ((FEAT_N / 2) / FEAT_N_BANDS)
#define FEAT_N_TIME 4
#define FEAT_DIM (FEAT_N_TIME + FEAT_N_BANDS)
#define FEAT_ADC_SCALE (1.0f / 2048.0f)

int features_init(void);
/* raw: int16[FEAT_N]（ADC 读数） -> out: float[FEAT_DIM]。算法与 training/features.py 一致。 */
void features_extract(const int16_t *raw, float *out);

#ifdef __cplusplus
}
#endif
