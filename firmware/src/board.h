#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 主频假设：真实硬件 168 MHz（启用 -DVE_HW_PLL_168MHZ=ON）；Renode 中 SysTick 与 CPU MIPS 按 168 建模。 */
#define VE_CPU_HZ 168000000u
/* USART2 中断接收环形缓冲大小（2 的幂，可同时容纳近 2 帧完整 2058 B 振动帧）。 */
#define VE_UART_RX_BUF_SIZE 4096u

void board_init(void);
uint32_t board_apb1_hz(void);
int board_pll_active(void);
int board_iwdg_active(void);
const char *board_reset_cause(void);
void board_watchdog_kick(void);

/* 8 KB 主栈高水印涂色与峰值检测（必须在 board_init 之前调用 paint）。 */
void board_stack_paint(void);
uint32_t board_stack_size_bytes(void);
uint32_t board_stack_peak_bytes(void);

void uart_write(const char *buf, int len);
uint8_t uart_read_byte(void);
void uart_read_exact(uint8_t *buf, int len);
/* 带字节间周期超时的串口接收：单字节超时返回 -1；定长读返回实际接收字节数（< len 表示中途超时）。 */
int uart_read_byte_timeout(uint32_t timeout_cycles);
int uart_read_exact_timeout(uint8_t *buf, int len, uint32_t byte_timeout_cycles);
uint32_t uart_rx_overruns(void);

/* 周期计数器：优先使用 DWT->CYCCNT；若仿真器未实现（读数不变），回退到 SysTick 扩展计数。 */
void cycles_init(void);
uint32_t cycles_now(void);
const char *cycles_source(void);

#ifdef __cplusplus
}
#endif
