#pragma once
#include <stddef.h>
#include <stdint.h>

#include "features.h"

struct InferenceResult {
  float score;
  bool anomaly;
  int8_t q_in[FEAT_DIM];
  int8_t q_out[FEAT_DIM];
};

int inference_init(void);
/* features: 原始特征（未归一化）。内部完成归一化、量化、推理、反量化与重构误差计算。 */
int inference_run(const float *features, InferenceResult *out);
size_t inference_arena_used(void);
size_t inference_arena_size(void);
