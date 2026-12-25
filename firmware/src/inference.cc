#include "inference.h"

#include <math.h>

#include "model_config.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

static_assert(VE_N_FEATURES == FEAT_DIM, "model / feature dimension mismatch");

namespace {
constexpr size_t kArenaSize = 4 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

using OpResolver = tflite::MicroMutableOpResolver<1>;
OpResolver *g_resolver = nullptr;
tflite::MicroInterpreter *g_interp = nullptr;
alignas(OpResolver) uint8_t g_resolver_buf[sizeof(OpResolver)];
alignas(tflite::MicroInterpreter) uint8_t g_interp_buf[sizeof(tflite::MicroInterpreter)];
}  // namespace

int inference_init(void) {
  const tflite::Model *model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return -1;

  g_resolver = new (g_resolver_buf) OpResolver();
  if (g_resolver->AddFullyConnected() != kTfLiteOk) return -2;

  g_interp = new (g_interp_buf) tflite::MicroInterpreter(model, *g_resolver, g_arena, kArenaSize);
  if (g_interp->AllocateTensors() != kTfLiteOk) return -3;

  TfLiteTensor *in = g_interp->input(0);
  TfLiteTensor *out = g_interp->output(0);
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8) return -4;
  if (in->dims->data[in->dims->size - 1] != FEAT_DIM) return -5;
  return 0;
}

int inference_run(const float *features, InferenceResult *res) {
  TfLiteTensor *in = g_interp->input(0);
  float z[FEAT_DIM];
  for (int i = 0; i < FEAT_DIM; ++i) {
    z[i] = (features[i] - VE_FEAT_MEAN[i]) * VE_FEAT_INV_STD[i];
    long q = lroundf(z[i] / VE_INPUT_SCALE) + VE_INPUT_ZP;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    res->q_in[i] = (int8_t)q;
    in->data.int8[i] = (int8_t)q;
  }

  if (g_interp->Invoke() != kTfLiteOk) return -1;

  const TfLiteTensor *out = g_interp->output(0);
  float acc = 0.0f;
  for (int i = 0; i < FEAT_DIM; ++i) {
    const int8_t q = out->data.int8[i];
    res->q_out[i] = q;
    const float y = ((float)q - (float)VE_OUTPUT_ZP) * VE_OUTPUT_SCALE;
    float zc = z[i];
    if (zc > VE_Z_CLAMP) zc = VE_Z_CLAMP;
    if (zc < -VE_Z_CLAMP) zc = -VE_Z_CLAMP;
    const float d = zc - y;
    acc += d * d;
  }
  res->score = acc / (float)FEAT_DIM;
  res->anomaly = res->score > VE_THRESHOLD;
  return 0;
}

size_t inference_arena_used(void) { return g_interp ? g_interp->arena_used_bytes() : 0; }
size_t inference_arena_size(void) { return kArenaSize; }
