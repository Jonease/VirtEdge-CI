#include "board.h"

#include "stm32f4xx.h"

/* ------------------------------------------------------------------ UART：USART2，PA2/PA3，AF7 */
static void uart_init(void) {
  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
  RCC->APB1ENR |= RCC_APB1ENR_USART2EN;
  (void)RCC->APB1ENR;

  GPIOA->MODER &= ~(GPIO_MODER_MODER2 | GPIO_MODER_MODER3);
  GPIOA->MODER |= (2u << GPIO_MODER_MODER2_Pos) | (2u << GPIO_MODER_MODER3_Pos);
  GPIOA->AFR[0] &= ~((0xFu << GPIO_AFRL_AFSEL2_Pos) | (0xFu << GPIO_AFRL_AFSEL3_Pos));
  GPIOA->AFR[0] |= (7u << GPIO_AFRL_AFSEL2_Pos) | (7u << GPIO_AFRL_AFSEL3_Pos);

  /* 复位后默认 HSI 16 MHz，APB1 = 16 MHz -> 115200 bps */
  USART2->BRR = (uint16_t)((16000000u + 115200u / 2u) / 115200u);
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;
}

void uart_write(const char *buf, int len) {
  for (int i = 0; i < len; ++i) {
    while (!(USART2->SR & USART_SR_TXE)) {
    }
    USART2->DR = (uint8_t)buf[i];
  }
  while (!(USART2->SR & USART_SR_TC)) {
  }
}

uint8_t uart_read_byte(void) {
  while (!(USART2->SR & USART_SR_RXNE)) {
  }
  return (uint8_t)(USART2->DR & 0xFFu);
}

void uart_read_exact(uint8_t *buf, int len) {
  for (int i = 0; i < len; ++i) {
    buf[i] = uart_read_byte();
  }
}

int uart_read_byte_timeout(uint32_t timeout_cycles) {
  const uint32_t start = cycles_now();
  while (!(USART2->SR & USART_SR_RXNE)) {
    if ((uint32_t)(cycles_now() - start) >= timeout_cycles) {
      return -1;
    }
  }
  return (int)(USART2->DR & 0xFFu);
}

int uart_read_exact_timeout(uint8_t *buf, int len, uint32_t byte_timeout_cycles) {
  for (int i = 0; i < len; ++i) {
    const int b = uart_read_byte_timeout(byte_timeout_cycles);
    if (b < 0) return i;
    buf[i] = (uint8_t)b;
  }
  return len;
}

/* ------------------------------------------------------------------ 周期计数 */
static volatile uint32_t s_systick_wraps;
static int s_use_dwt;

void SysTick_Handler(void) { ++s_systick_wraps; }

void cycles_init(void) {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  for (volatile int i = 0; i < 64; ++i) {
  }
  s_use_dwt = DWT->CYCCNT != 0;

  if (!s_use_dwt) {
    SysTick->LOAD = 0x00FFFFFFu;
    SysTick->VAL = 0;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;
  }
}

uint32_t cycles_now(void) {
  if (s_use_dwt) return DWT->CYCCNT;
  uint32_t w1, w2, v;
  do {
    w1 = s_systick_wraps;
    v = SysTick->VAL;
    w2 = s_systick_wraps;
  } while (w1 != w2);
  return (w1 << 24) + (0x00FFFFFFu - v);
}

const char *cycles_source(void) { return s_use_dwt ? "dwt" : "systick"; }

void board_init(void) {
  uart_init();
  cycles_init();
}
