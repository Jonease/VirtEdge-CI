/* VirtEdge-CI 固件主程序
 *
 * 阶段 1（默认启用，可用 -DVE_SKIP_SELFTEST=ON 跳过）：
 *   依次对编译进 Flash 的测试窗口做特征提取 -> INT8 推理 -> 重构误差打分，
 *   每个窗口通过 USART2 输出一行 JSON，最后输出汇总（"done":true）。
 *
 * 阶段 2（UART RX 二进制流式推理）：
 *   输出 {"stream_ready":true,"frame_bytes":2058} 后进入流式循环，持续接收
 *   2058 字节二进制振动帧（'V','E' + seq[4] + label[1] + sc[1] + 1024*int16 + CRC16[2]），
 *   校验 CRC-16/CCITT-FALSE 通过后执行实时特征提取与 INT8 推理并输出 JSON。
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "board.h"
#include "features.h"
#include "inference.h"
#include "model_config.h"
#ifndef VE_SKIP_SELFTEST
#include "test_vectors.h"
#endif
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"

#ifndef VE_FW_VERSION
#define VE_FW_VERSION "dev"
#endif

#define VE_FRAME_MAGIC0 0x56u /* 'V' */
#define VE_FRAME_MAGIC1 0x45u /* 'E' */
#define VE_FRAME_HDR_LEN 8
#define VE_FRAME_PAYLOAD_LEN (FEAT_N * 2)
#define VE_FRAME_CRC_LEN 2
#define VE_FRAME_TOTAL_LEN (VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN + VE_FRAME_CRC_LEN)

static char s_line[512];
/* 4 字节对齐，使 s_rx_frame + 8 可直接按 int16_t* 读取，零额外拷贝。 */
alignas(4) static uint8_t s_rx_frame[VE_FRAME_TOTAL_LEN];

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

/* CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no reflect, xorout=0x0000 */
static uint16_t crc16_ccitt(const uint8_t *data, int len) {
  uint16_t crc = 0xFFFFu;
  for (int i = 0; i < len; ++i) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

static uint32_t read_u32_le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16_le(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static void emit_inference_json(uint32_t seq, int sc, int label, const InferenceResult *res,
                                uint32_t c_feat, uint32_t c_inf, bool stream) {
  char score_s[32];
  fmt_f6(score_s, sizeof(score_s), res->score);
  int n = snprintf(s_line, sizeof(s_line),
                   "{\"seq\":%lu,\"sc\":%d,\"label\":%d,\"score\":%s,\"anomaly\":%s,"
                   "\"feat_cyc\":%lu,\"inf_cyc\":%lu,%s\"q_out\":[",
                   (unsigned long)seq, sc, label, score_s, res->anomaly ? "true" : "false",
                   (unsigned long)c_feat, (unsigned long)c_inf,
                   stream ? "\"stream\":true," : "");
  n += append_i8(s_line + n, sizeof(s_line) - n, res->q_out, FEAT_DIM);
  n += snprintf(s_line + n, sizeof(s_line) - n, "]}\r\n");
  emit(n);
}

static void stream_loop(float *feats, InferenceResult *res) {
  emit(snprintf(s_line, sizeof(s_line),
                "{\"stream_ready\":true,\"frame_bytes\":%d}\r\n", VE_FRAME_TOTAL_LEN));
  for (;;) {
    /* 同步帧头 0x56 0x45 ('V','E') */
    int state = 0;
    while (state < 2) {
      const uint8_t b = uart_read_byte();
      if (state == 0) {
        if (b == VE_FRAME_MAGIC0) state = 1;
      } else {
        if (b == VE_FRAME_MAGIC1) state = 2;
        else if (b != VE_FRAME_MAGIC0) state = 0;
      }
    }
    s_rx_frame[0] = VE_FRAME_MAGIC0;
    s_rx_frame[1] = VE_FRAME_MAGIC1;
    uart_read_exact(s_rx_frame + 2, VE_FRAME_TOTAL_LEN - 2);

    const uint32_t seq = read_u32_le(s_rx_frame + 2);
    const uint8_t label = s_rx_frame[6];
    const uint8_t sc = s_rx_frame[7];
    const uint16_t got_crc = read_u16_le(s_rx_frame + VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN);
    const uint16_t exp_crc = crc16_ccitt(s_rx_frame, VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN);
    if (got_crc != exp_crc) {
      emit(snprintf(s_line, sizeof(s_line),
                    "{\"stream\":true,\"seq\":%lu,\"error\":\"crc\",\"got\":%u,\"exp\":%u}\r\n",
                    (unsigned long)seq, (unsigned)got_crc, (unsigned)exp_crc));
      continue;
    }

    const int16_t *samples = reinterpret_cast<const int16_t *>(s_rx_frame + VE_FRAME_HDR_LEN);
    const uint32_t t0 = cycles_now();
    features_extract(samples, feats);
    const uint32_t t1 = cycles_now();
    const int rc = inference_run(feats, res);
    const uint32_t t2 = cycles_now();
    if (rc) {
      emit(snprintf(s_line, sizeof(s_line),
                    "{\"stream\":true,\"seq\":%lu,\"error\":\"invoke\",\"rc\":%d}\r\n",
                    (unsigned long)seq, rc));
      continue;
    }
    emit_inference_json(seq, (int)sc, (int)label, res, t1 - t0, t2 - t1, true);
  }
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
#ifdef VE_SKIP_SELFTEST
  const int n_selftest = 0;
#else
  const int n_selftest = VE_N_TEST_VECTORS;
#endif
  emit(snprintf(s_line, sizeof(s_line),
                "{\"boot\":true,\"fw\":\"%s\",\"n\":%d,\"threshold\":%s,\"clk\":\"%s\",\"cpu_hz\":%lu,"
                "\"arena_used\":%u,\"arena_size\":%u,\"rc\":[%d,%d]}\r\n",
                VE_FW_VERSION, n_selftest, thr_s, cycles_source(),
                (unsigned long)VE_CPU_HZ, (unsigned)inference_arena_used(),
                (unsigned)inference_arena_size(), rc_f, rc_i));
  if (rc_f || rc_i) {
    emit(snprintf(s_line, sizeof(s_line), "{\"done\":true,\"error\":\"init\"}\r\n"));
    for (;;) {
    }
  }

  float feats[FEAT_DIM];
  InferenceResult res;

#ifndef VE_SKIP_SELFTEST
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

    emit_inference_json((uint32_t)i, sc, label, &res, c_feat, c_inf, false);
  }

  const int done = VE_N_TEST_VECTORS - errors;
  emit(snprintf(s_line, sizeof(s_line),
                "{\"done\":true,\"n\":%d,\"errors\":%d,\"tp\":%d,\"fp\":%d,\"tn\":%d,\"fn\":%d,"
                "\"feat_cyc_avg\":%lu,\"feat_cyc_max\":%lu,\"inf_cyc_avg\":%lu,\"inf_cyc_max\":%lu}\r\n",
                done, errors, tp, fp, tn, fn,
                (unsigned long)(done ? sum_feat / done : 0), (unsigned long)max_feat,
                (unsigned long)(done ? sum_inf / done : 0), (unsigned long)max_inf));
#endif

  stream_loop(feats, &res);
}
