/* VirtEdge-CI 固件主程序
 *
 * 依次对编译进 Flash 的测试窗口做：特征提取 -> INT8 推理 -> 重构误差打分，
 * 每个窗口通过 USART2 输出一行 JSON；最后输出一行汇总（"done":true）。
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "board.h"
#include "features.h"
#include "inference.h"
#include "model_config.h"
#include "test_vectors.h"
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"

#ifndef VE_FW_VERSION
#define VE_FW_VERSION "dev"
#endif

static char s_line[512];

static void emit(int n) {
  if (n > 0) uart_write(s_line, n < (int)sizeof(s_line) ? n : (int)sizeof(s_line) - 1);
}

static void tflm_log(const char *s) { uart_write(s, (int)strlen(s)); }

static int append_i8(char *p, size_t cap, const int8_t *v, int n) {
  int len = 0;
  for (int i = 0; i < n && (size_t)len < cap; ++i) {
    len += snprintf(p + len, cap - len, i ? ",%d" : "%d", v[i]);
  }
  return len;
}

/* 零堆浮点格式化（%.6f），避免 newlib dtoa 触发 _sbrk。 */
static int fmt_f6(char *p, size_t cap, float v) {
  if (isnan(v)) return snprintf(p, cap, "null");
  const int neg = v < 0.0f;
  double a = fabs((double)v);
  if (a > 1e9) a = 1e9;
  const uint64_t scaled = (uint64_t)(a * 1000000.0 + 0.5);
  return snprintf(p, cap, "%s%lu.%06lu", neg ? "-" : "",
                  (unsigned long)(scaled / 1000000ULL),
                  (unsigned long)(scaled % 1000000ULL));
}

/* 供 TFLM micro_time 使用；本工程不启用 MicroProfiler */
namespace tflite {
namespace micro {
uint32_t ticks_per_second() { return VE_CPU_HZ; }
uint32_t GetCurrentTimeTicks() { return cycles_now(); }
}  // namespace micro
}  // namespace tflite

int main(void) {
  board_init();
  RegisterDebugLogCallback(tflm_log);

  int rc_f = features_init();
  int rc_i = inference_init();
  char thr_s[32];
  fmt_f6(thr_s, sizeof(thr_s), VE_THRESHOLD);
  emit(snprintf(s_line, sizeof(s_line),
                "{\"boot\":true,\"fw\":\"%s\",\"n\":%d,\"threshold\":%s,\"clk\":\"%s\",\"cpu_hz\":%lu,"
                "\"arena_used\":%u,\"arena_size\":%u,\"rc\":[%d,%d]}\r\n",
                VE_FW_VERSION, VE_N_TEST_VECTORS, thr_s, cycles_source(),
                (unsigned long)VE_CPU_HZ, (unsigned)inference_arena_used(),
                (unsigned)inference_arena_size(), rc_f, rc_i));
  if (rc_f || rc_i) {
    emit(snprintf(s_line, sizeof(s_line), "{\"done\":true,\"error\":\"init\"}\r\n"));
    for (;;) {
    }
  }

  float feats[FEAT_DIM];
  InferenceResult res;
  uint64_t sum_feat = 0, sum_inf = 0;
  uint32_t max_inf = 0, max_feat = 0;
  int tp = 0, fp = 0, tn = 0, fn = 0, errors = 0;

  for (int i = 0; i < VE_N_TEST_VECTORS; ++i) {
    const uint32_t t0 = cycles_now();
    features_extract(g_test_vectors[i], feats);
    const uint32_t t1 = cycles_now();
    const int rc = inference_run(feats, &res);
    const uint32_t t2 = cycles_now();
    if (rc) {
      ++errors;
      continue;
    }

    const uint32_t c_feat = t1 - t0, c_inf = t2 - t1;
    sum_feat += c_feat;
    sum_inf += c_inf;
    if (c_inf > max_inf) max_inf = c_inf;
    if (c_feat > max_feat) max_feat = c_feat;
    const int label = g_test_labels[i];
    const int sc = g_test_scenarios[i];
    if (res.anomaly) label ? ++tp : ++fp;
    else label ? ++fn : ++tn;

    char score_s[32];
    fmt_f6(score_s, sizeof(score_s), res.score);
    int n = snprintf(s_line, sizeof(s_line),
                     "{\"seq\":%d,\"sc\":%d,\"label\":%d,\"score\":%s,\"anomaly\":%s,\"feat_cyc\":%lu,\"inf_cyc\":%lu,\"q_out\":[",
                     i, sc, label, score_s, res.anomaly ? "true" : "false",
                     (unsigned long)c_feat, (unsigned long)c_inf);
    n += append_i8(s_line + n, sizeof(s_line) - n, res.q_out, FEAT_DIM);
    n += snprintf(s_line + n, sizeof(s_line) - n, "]}\r\n");
    emit(n);
  }

  const int done = VE_N_TEST_VECTORS - errors;
  emit(snprintf(s_line, sizeof(s_line),
                "{\"done\":true,\"n\":%d,\"errors\":%d,\"tp\":%d,\"fp\":%d,\"tn\":%d,\"fn\":%d,"
                "\"feat_cyc_avg\":%lu,\"feat_cyc_max\":%lu,\"inf_cyc_avg\":%lu,\"inf_cyc_max\":%lu}\r\n",
                done, errors, tp, fp, tn, fn,
                (unsigned long)(done ? sum_feat / done : 0), (unsigned long)max_feat,
                (unsigned long)(done ? sum_inf / done : 0), (unsigned long)max_inf));

  for (;;) {
    __asm volatile("wfi");
  }
}
