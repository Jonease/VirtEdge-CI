/* 由 training/train.py 自动生成，请勿手改。 */
#pragma once
#include <stdint.h>

#define VE_N_TEST_VECTORS 300
#define VE_WINDOW 1024
#define VE_N_SCENARIOS 5

#ifdef __cplusplus
extern "C" {
#endif
extern const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW];
extern const uint8_t g_test_labels[VE_N_TEST_VECTORS];
extern const uint8_t g_test_scenarios[VE_N_TEST_VECTORS];
#ifdef __cplusplus
}
#endif
