#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 主频假设：真实硬件 168 MHz；Renode 中 SysTick 频率与 CPU MIPS 均配置为 168。 */
#define VE_CPU_HZ 168000000u

void board_init(void);
void uart_write(const char *buf, int len);
uint8_t uart_read_byte(void);
void uart_read_exact(uint8_t *buf, int len);
/* 带字节间周期超时的串口接收：单字节超时返回 -1；定长读返回实际接收字节数（< len 表示中途超时）。 */
int uart_read_byte_timeout(uint32_t timeout_cycles);
int uart_read_exact_timeout(uint8_t *buf, int len, uint32_t byte_timeout_cycles);

/* 周期计数器：优先使用 DWT->CYCCNT；若仿真器未实现（读数不变），回退到 SysTick 扩展计数。 */
void cycles_init(void);
uint32_t cycles_now(void);
const char *cycles_source(void);

#ifdef __cplusplus
}
#endif
