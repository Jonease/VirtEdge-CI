/* VirtEdge-CI 固件主程序
 *
 * 阶段 1（默认启用，可用 -DVE_SKIP_SELFTEST=ON 跳过）：
 *   依次对编译进 Flash 的测试窗口做特征提取 -> INT8 推理 -> 自适应阈值打分
 *   （默认启用无监督 SNR 分档阈值查找表 LUT；若未导出 LUT 则自动等价于 VE_THRESHOLD），
 *   每个窗口通过 USART2 输出一行 JSON，最后输出汇总（"done":true）。
 *
 * 阶段 2（UART RX 二进制流式推理 + 在线控制）：
 *   输出 {"stream_ready":true,"frame_bytes":2058,"ctrl_bytes":24} 后进入流式循环，持续接收：
 *   - 2058 B 振动数据帧（'V','E' + seq[4] + label[1] + sc[1] + 1024*int16 + CRC16[2]）
 *   - 24 B 自适应阈值控制帧（'V','C' + seq[4] + op[1] + flags[1] + u16[2] + 3*f32[12] + CRC16[2]）
 *     支持动态切换阈值策略（static / snr_lut / asset / asset_snr）与按设备健康基线在线校准。
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "board.h"
#include "features.h"
#include "inference.h"
#include "model_config.h"
#include "persist.h"
#include "threshold.h"
#ifndef VE_SKIP_SELFTEST
#include "test_vectors.h"
#endif
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"

#ifndef VE_FW_VERSION
#define VE_FW_VERSION "dev"
#endif

#ifndef VE_DEFAULT_THR_MODE
#define VE_DEFAULT_THR_MODE VE_THR_MODE_SNR_LUT
#endif

#define VE_FRAME_MAGIC0 0x56u /* 'V' */
#define VE_FRAME_MAGIC1 0x45u /* 'E' */
#define VE_CTRL_MAGIC1  0x43u /* 'C' */

#define VE_FRAME_HDR_LEN 8
#define VE_FRAME_PAYLOAD_LEN (FEAT_N * 2)
#define VE_FRAME_CRC_LEN 2
#define VE_FRAME_TOTAL_LEN (VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN + VE_FRAME_CRC_LEN)

#define VE_CTRL_BODY_LEN 22
#define VE_CTRL_TOTAL_LEN (VE_CTRL_BODY_LEN + VE_FRAME_CRC_LEN)

#define VE_OP_SET_MODE     1u
#define VE_OP_CAL_START    2u
#define VE_OP_CAL_RESET    3u
#define VE_OP_GET_STATE    4u
#define VE_OP_SET_DEBOUNCE 5u
#define VE_OP_SET_CAL      6u
#define VE_OP_FLASH_SAVE   7u
#define VE_OP_FLASH_ERASE  8u

/* 流式帧字节间超时：25 ms @ 168 MHz（4.2M cyc，约为 115200 bps 单字节周期的 288 倍），
 * 既能吸收上位机/TCP 发送抖动，又能在断帧丢字节时快速超时重同步且兼容 Renode 仿真速度。 */
#ifndef VE_RX_BYTE_TIMEOUT_CYC
#define VE_RX_BYTE_TIMEOUT_CYC (VE_CPU_HZ / 40u)
#endif

static char s_line[640];
/* 4 字节对齐，使 s_rx_frame + 8 可直接按 int16_t* 读取，零额外拷贝。 */
alignas(4) static uint8_t s_rx_frame[VE_FRAME_TOTAL_LEN];
static VeThresholdState s_thr;
static uint32_t s_stream_frames = 0u;
static uint32_t s_crc_errors = 0u;
static uint32_t s_timeout_errors = 0u;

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

/* 零堆浮点格式化（%.2f），用于 SNR (dB) 等紧凑遥测字段。 */
static int fmt_f2(char *p, size_t cap, float v) {
  if (isnan(v)) return snprintf(p, cap, "null");
  const int neg = v < 0.0f;
  double a = fabs((double)v);
  if (a > 1e6) a = 1e6;
  const uint64_t scaled = (uint64_t)(a * 100.0 + 0.5);
  return snprintf(p, cap, "%s%lu.%02lu", neg ? "-" : "",
                  (unsigned long)(scaled / 100ULL),
                  (unsigned long)(scaled % 100ULL));
}

/* CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no reflect, xorout=0x0000
 * 采用 16 项半字节查表（32 B Flash），较逐 bit 循环提速 ~4x。 */
static uint16_t crc16_ccitt(const uint8_t *data, int len) {
  static const uint16_t k_tbl[16] = {
      0x0000u, 0x1021u, 0x2042u, 0x3063u, 0x4084u, 0x50A5u, 0x60C6u, 0x70E7u,
      0x8108u, 0x9129u, 0xA14Au, 0xB16Bu, 0xC18Cu, 0xD1ADu, 0xE1CEu, 0xF1EFu,
  };
  uint16_t crc = 0xFFFFu;
  for (int i = 0; i < len; ++i) {
    const uint8_t b = data[i];
    crc = (uint16_t)((crc << 4) ^ k_tbl[((crc >> 12) ^ (b >> 4)) & 0x0Fu]);
    crc = (uint16_t)((crc << 4) ^ k_tbl[((crc >> 12) ^ (b & 0x0Fu)) & 0x0Fu]);
  }
  return crc;
}

static uint32_t read_u32_le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16_le(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static float read_f32_le(const uint8_t *p) {
  const uint32_t bits = read_u32_le(p);
  float v = 0.0f;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

static void emit_cal_done_json(uint32_t seq, const VeThresholdState *st, bool persist_saved) {
  char alpha_s[32], s0_s[32], iqr_s[32], tau_s[32], snr_s[24];
  fmt_f6(alpha_s, sizeof(alpha_s), st->asset_alpha);
  fmt_f6(s0_s, sizeof(s0_s), st->cal_s0);
  fmt_f6(iqr_s, sizeof(iqr_s), st->cal_iqr);
  fmt_f6(tau_s, sizeof(tau_s), st->cal_tau_base);
  fmt_f2(snr_s, sizeof(snr_s), st->cal_snr_db);
  emit(snprintf(s_line, sizeof(s_line),
                "{\"cal_done\":true,\"seq\":%lu,\"mode\":%u,\"cal_n\":%u,"
                "\"alpha\":%s,\"s0\":%s,\"iqr\":%s,\"tau_base\":%s,\"cal_snr\":%s,"
                "\"persist_saved\":%s,\"persist_seq\":%lu}\r\n",
                (unsigned long)seq, (unsigned)st->mode, (unsigned)st->cal_count,
                alpha_s, s0_s, iqr_s, tau_s, snr_s,
                persist_saved ? "true" : "false", (unsigned long)ve_persist_last_seq()));
}

static void emit_ctrl_ack_json(uint32_t seq, uint8_t op, bool ok, const VeThresholdState *st) {
  char alpha_s[32], s0_s[32], iqr_s[32], tau_s[32], base_s[32];
  fmt_f6(alpha_s, sizeof(alpha_s), st->asset_alpha);
  fmt_f6(s0_s, sizeof(s0_s), st->cal_s0);
  fmt_f6(iqr_s, sizeof(iqr_s), st->cal_iqr);
  fmt_f6(tau_s, sizeof(tau_s), st->cal_tau_base);
  fmt_f6(base_s, sizeof(base_s), st->cfg.static_thr);
  emit(snprintf(s_line, sizeof(s_line),
                "{\"ctrl_ack\":true,\"seq\":%lu,\"op\":%u,\"ok\":%s,\"mode\":%u,"
                "\"cal\":%u,\"cal_n\":%u,\"cal_target\":%u,\"alpha\":%s,"
                "\"s0\":%s,\"iqr\":%s,\"tau_base\":%s,\"thr_static\":%s,\"snr_lut_n\":%u,"
                "\"db_m\":%u,\"db_k\":%u,\"cal_mute\":%s,"
                "\"persist_seq\":%lu,\"rx_ovr\":%lu,"
                "\"rx_ok\":%lu,\"crc_err\":%lu,\"to_err\":%lu,\"stack_peak\":%lu}\r\n",
                (unsigned long)seq, (unsigned)op, ok ? "true" : "false",
                (unsigned)st->mode, (unsigned)st->cal_status, (unsigned)st->cal_count,
                (unsigned)st->cal_target, alpha_s, s0_s, iqr_s, tau_s, base_s,
                (unsigned)st->cfg.lut_n, (unsigned)st->debounce_m, (unsigned)st->debounce_k,
                st->cal_mute ? "true" : "false",
                (unsigned long)ve_persist_last_seq(), (unsigned long)uart_rx_overruns(),
                (unsigned long)s_stream_frames, (unsigned long)s_crc_errors,
                (unsigned long)s_timeout_errors, (unsigned long)board_stack_peak_bytes()));
}

static void emit_inference_json(uint32_t seq, int sc, int label, const InferenceResult *res,
                                const VeThresholdDecision *dec, uint32_t c_feat, uint32_t c_inf,
                                bool stream) {
  char score_s[32], thr_s[32], snr_s[24];
  fmt_f6(score_s, sizeof(score_s), res->score);
  fmt_f6(thr_s, sizeof(thr_s), dec->threshold);
  fmt_f2(snr_s, sizeof(snr_s), dec->snr_db);
  int n = snprintf(s_line, sizeof(s_line),
                   "{\"seq\":%lu,\"sc\":%d,\"label\":%d,\"score\":%s,\"thr\":%s,"
                   "\"snr\":%s,\"bin\":%u,\"mode\":%u,\"cal\":%u,\"anomaly\":%s,"
                   "\"feat_cyc\":%lu,\"inf_cyc\":%lu,%s\"q_out\":[",
                   (unsigned long)seq, sc, label, score_s, thr_s, snr_s,
                   (unsigned)dec->snr_bin, (unsigned)dec->mode, (unsigned)dec->cal_status,
                   dec->anomaly ? "true" : "false",
                   (unsigned long)c_feat, (unsigned long)c_inf,
                   stream ? "\"stream\":true," : "");
  n += append_i8(s_line + n, sizeof(s_line) - n, res->q_out, FEAT_DIM);
  n += snprintf(s_line + n, sizeof(s_line) - n, "]}\r\n");
  emit(n);
}

static void handle_ctrl_frame(const uint8_t *frame) {
  const uint32_t seq = read_u32_le(frame + 2);
  const uint8_t op = frame[6];
  const uint8_t flags = frame[7];
  const uint16_t param_u16 = read_u16_le(frame + 8);
  const float param_f0 = read_f32_le(frame + 10);
  const float param_f1 = read_f32_le(frame + 14);
  const float param_f2 = read_f32_le(frame + 18);
  const uint16_t got_crc = read_u16_le(frame + VE_CTRL_BODY_LEN);
  const uint16_t exp_crc = crc16_ccitt(frame, VE_CTRL_BODY_LEN);
  if (got_crc != exp_crc) {
    ++s_crc_errors;
    emit(snprintf(s_line, sizeof(s_line),
                  "{\"stream\":true,\"seq\":%lu,\"error\":\"crc\",\"got\":%u,\"exp\":%u}\r\n",
                  (unsigned long)seq, (unsigned)got_crc, (unsigned)exp_crc));
    return;
  }

  bool ok = true;
  if (op == VE_OP_SET_MODE) {
    ok = (ve_thr_set_mode(&s_thr, (VeThresholdMode)flags) == 0);
  } else if (op == VE_OP_CAL_START) {
    ok = (ve_thr_cal_start(&s_thr, param_u16, param_f0, param_f1, param_f2,
                           (VeCalibTargetMode)flags) == 0);
  } else if (op == VE_OP_CAL_RESET) {
    ve_thr_cal_reset(&s_thr);
    board_watchdog_kick();
    ok = (ve_persist_erase() == 0);
    board_watchdog_kick();
  } else if (op == VE_OP_GET_STATE) {
    ok = true;
  } else if (op == VE_OP_SET_DEBOUNCE) {
    const uint8_t m = (uint8_t)(param_u16 & 0xFFu);
    const uint8_t k = (uint8_t)((param_u16 >> 8) & 0xFFu);
    const bool cal_mute = (flags & 0x01u) != 0u;
    ok = (ve_thr_set_debounce(&s_thr, m, k, cal_mute) == 0);
  } else if (op == VE_OP_SET_CAL) {
    ok = (ve_thr_set_cal(&s_thr, param_f0, param_f1, param_f2, (VeCalibTargetMode)flags) == 0);
    if (ok) {
      board_watchdog_kick();
      ok = (ve_persist_save(&s_thr, nullptr) == 0);
      board_watchdog_kick();
    }
  } else if (op == VE_OP_FLASH_SAVE) {
    board_watchdog_kick();
    ok = (ve_persist_save(&s_thr, nullptr) == 0);
    board_watchdog_kick();
  } else if (op == VE_OP_FLASH_ERASE) {
    board_watchdog_kick();
    ok = (ve_persist_erase() == 0);
    board_watchdog_kick();
  } else {
    ok = false;
  }
  emit_ctrl_ack_json(seq, op, ok, &s_thr);
}

static void stream_loop(float *feats, InferenceResult *res) {
  emit(snprintf(s_line, sizeof(s_line),
                "{\"stream_ready\":true,\"frame_bytes\":%d,\"ctrl_bytes\":%d}\r\n",
                VE_FRAME_TOTAL_LEN, VE_CTRL_TOTAL_LEN));
  VeThresholdDecision dec;
  for (;;) {
    board_watchdog_kick();
    /* 同步帧头：0x56 0x45 ('V','E' 数据帧) 或 0x56 0x43 ('V','C' 控制帧) */
    uint8_t magic1 = 0u;
    int state = 0;
    while (state < 2) {
      if (state == 0) {
        const uint8_t b = uart_read_byte();
        if (b == VE_FRAME_MAGIC0) state = 1;
      } else {
        const int bi = uart_read_byte_timeout(VE_RX_BYTE_TIMEOUT_CYC);
        if (bi < 0) {
          state = 0;
          continue;
        }
        const uint8_t b = (uint8_t)bi;
        if (b == VE_FRAME_MAGIC1 || b == VE_CTRL_MAGIC1) {
          magic1 = b;
          state = 2;
        } else if (b != VE_FRAME_MAGIC0) {
          state = 0;
        }
      }
    }
    s_rx_frame[0] = VE_FRAME_MAGIC0;
    s_rx_frame[1] = magic1;

    if (magic1 == VE_CTRL_MAGIC1) {
      const int expect = VE_CTRL_TOTAL_LEN - 2;
      const int got = uart_read_exact_timeout(s_rx_frame + 2, expect, VE_RX_BYTE_TIMEOUT_CYC);
      if (got < expect) {
        ++s_timeout_errors;
        emit(snprintf(s_line, sizeof(s_line),
                      "{\"stream\":true,\"seq\":0,\"error\":\"timeout\",\"got\":%d,\"exp\":%d}\r\n",
                      got + 2, VE_CTRL_TOTAL_LEN));
        continue;
      }
      handle_ctrl_frame(s_rx_frame);
      continue;
    }

    const int expect = VE_FRAME_TOTAL_LEN - 2;
    const int got = uart_read_exact_timeout(s_rx_frame + 2, expect, VE_RX_BYTE_TIMEOUT_CYC);
    if (got < expect) {
      ++s_timeout_errors;
      emit(snprintf(s_line, sizeof(s_line),
                    "{\"stream\":true,\"seq\":0,\"error\":\"timeout\",\"got\":%d,\"exp\":%d}\r\n",
                    got + 2, VE_FRAME_TOTAL_LEN));
      continue;
    }

    const uint32_t seq = read_u32_le(s_rx_frame + 2);
    const uint8_t label = s_rx_frame[6];
    const uint8_t sc = s_rx_frame[7];
    const uint16_t got_crc = read_u16_le(s_rx_frame + VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN);
    const uint16_t exp_crc = crc16_ccitt(s_rx_frame, VE_FRAME_HDR_LEN + VE_FRAME_PAYLOAD_LEN);
    if (got_crc != exp_crc) {
      ++s_crc_errors;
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
    if (rc == 0) {
      ve_thr_evaluate(&s_thr, feats, res->score, &dec);
      res->anomaly = dec.anomaly;
    }
    const uint32_t t2 = cycles_now();
    if (rc) {
      emit(snprintf(s_line, sizeof(s_line),
                    "{\"stream\":true,\"seq\":%lu,\"error\":\"invoke\",\"rc\":%d}\r\n",
                    (unsigned long)seq, rc));
      continue;
    }
    ++s_stream_frames;
    emit_inference_json(seq, (int)sc, (int)label, res, &dec, t1 - t0, t2 - t1, true);
    if (dec.cal_just_done) {
      board_watchdog_kick();
      const int ps_rc = ve_persist_save(&s_thr, nullptr);
      board_watchdog_kick();
      emit_cal_done_json(seq, &s_thr, ps_rc == 0);
    }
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
  board_stack_paint();
  board_init();
  RegisterDebugLogCallback(tflm_log);

  int rc_f = features_init();
  int rc_i = inference_init();
  const VeThresholdConfig thr_cfg = ve_thr_default_config();
  ve_thr_init(&s_thr, &thr_cfg, (VeThresholdMode)VE_DEFAULT_THR_MODE);

  VeCalPersistRecord saved_cal;
  bool persist_loaded = false;
  if (ve_persist_load(&saved_cal)) {
    if (ve_persist_apply_to_state(&saved_cal, &s_thr) == 0) {
      persist_loaded = true;
    }
  }

  char thr_s[32];
  fmt_f6(thr_s, sizeof(thr_s), VE_THRESHOLD);
#ifdef VE_SKIP_SELFTEST
  const int n_selftest = 0;
#else
  const int n_selftest = VE_N_TEST_VECTORS;
#endif
  emit(snprintf(s_line, sizeof(s_line),
                "{\"boot\":true,\"fw\":\"%s\",\"n\":%d,\"threshold\":%s,"
                "\"thr_mode\":%u,\"snr_lut_n\":%u,\"clk\":\"%s\",\"cpu_hz\":%lu,"
                "\"apb1_hz\":%lu,\"pll_168m\":%s,\"iwdg\":%s,\"rst\":\"%s\","
                "\"rx_buf\":%u,\"stack_size\":%lu,"
                "\"persist_loaded\":%s,\"persist_seq\":%lu,"
                "\"arena_used\":%u,\"arena_size\":%u,\"rc\":[%d,%d]}\r\n",
                VE_FW_VERSION, n_selftest, thr_s,
                (unsigned)s_thr.mode, (unsigned)s_thr.cfg.lut_n,
                cycles_source(), (unsigned long)VE_CPU_HZ,
                (unsigned long)board_apb1_hz(), board_pll_active() ? "true" : "false",
                board_iwdg_active() ? "true" : "false", board_reset_cause(),
                (unsigned)VE_UART_RX_BUF_SIZE, (unsigned long)board_stack_size_bytes(),
                persist_loaded ? "true" : "false", (unsigned long)ve_persist_last_seq(),
                (unsigned)inference_arena_used(), (unsigned)inference_arena_size(), rc_f, rc_i));
  if (rc_f || rc_i) {
    emit(snprintf(s_line, sizeof(s_line), "{\"done\":true,\"error\":\"init\"}\r\n"));
    for (;;) {
    }
  }

  float feats[FEAT_DIM];
  InferenceResult res;

#ifndef VE_SKIP_SELFTEST
  VeThresholdDecision dec;
  uint64_t sum_feat = 0, sum_inf = 0;
  uint32_t max_inf = 0, max_feat = 0;
  int tp = 0, fp = 0, tn = 0, fn = 0, errors = 0;

  for (int i = 0; i < VE_N_TEST_VECTORS; ++i) {
    board_watchdog_kick();
    const uint32_t t0 = cycles_now();
    features_extract(g_test_vectors[i], feats);
    const uint32_t t1 = cycles_now();
    const int rc = inference_run(feats, &res);
    if (rc == 0) {
      ve_thr_evaluate(&s_thr, feats, res.score, &dec);
      res.anomaly = dec.anomaly;
    }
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
    if (dec.anomaly) label ? ++tp : ++fp;
    else label ? ++fn : ++tn;

    emit_inference_json((uint32_t)i, sc, label, &res, &dec, c_feat, c_inf, false);
  }

  const int done = VE_N_TEST_VECTORS - errors;
  emit(snprintf(s_line, sizeof(s_line),
                "{\"done\":true,\"n\":%d,\"errors\":%d,\"tp\":%d,\"fp\":%d,\"tn\":%d,\"fn\":%d,"
                "\"feat_cyc_avg\":%lu,\"feat_cyc_max\":%lu,\"inf_cyc_avg\":%lu,\"inf_cyc_max\":%lu,"
                "\"stack_peak\":%lu,\"stack_size\":%lu}\r\n",
                done, errors, tp, fp, tn, fn,
                (unsigned long)(done ? sum_feat / done : 0), (unsigned long)max_feat,
                (unsigned long)(done ? sum_inf / done : 0), (unsigned long)max_inf,
                (unsigned long)board_stack_peak_bytes(), (unsigned long)board_stack_size_bytes()));
#endif

  stream_loop(feats, &res);
}
