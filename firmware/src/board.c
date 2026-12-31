#include "board.h"

#include "stm32f4xx.h"

#define VE_UART_RX_BUF_MASK (VE_UART_RX_BUF_SIZE - 1u)
#define VE_UART_BAUD 115200u

#ifndef VE_HSE_HZ
#define VE_HSE_HZ 8000000u
#endif

#define VE_STACK_CANARY 0xA5A5A5A5u

extern uint32_t __stack_start[];
extern uint32_t __stack_end[];

static uint32_t s_apb1_hz = 16000000u;
static int s_pll_active = 0;
static const char *s_reset_cause = "por";

__attribute__((noinline)) void board_stack_paint(void) {
  const uintptr_t lo = (uintptr_t)__stack_start;
  const uintptr_t sp = (uintptr_t)__get_MSP();
  /* 留出 64 字节安全裕量，避免触碰当前栈帧 */
  if (sp <= lo + 64u) return;
  uintptr_t hi = (sp - 64u) & ~(uintptr_t)3u;
  if (hi > (uintptr_t)__stack_end) hi = (uintptr_t)__stack_end;
  volatile uint32_t *p = (volatile uint32_t *)lo;
  volatile uint32_t *end = (volatile uint32_t *)hi;
  while (p < end) {
    *p++ = VE_STACK_CANARY;
  }
}

uint32_t board_stack_size_bytes(void) {
  return (uint32_t)((uintptr_t)__stack_end - (uintptr_t)__stack_start);
}

uint32_t board_stack_peak_bytes(void) {
  const volatile uint32_t *p = (const volatile uint32_t *)__stack_start;
  const volatile uint32_t *end = (const volatile uint32_t *)__stack_end;
  while (p < end && *p == VE_STACK_CANARY) {
    ++p;
  }
  return (uint32_t)((uintptr_t)end - (uintptr_t)p);
}

static void latch_reset_cause(void) {
  const uint32_t csr = RCC->CSR;
  if (csr & RCC_CSR_IWDGRSTF) s_reset_cause = "iwdg";
  else if (csr & RCC_CSR_WWDGRSTF) s_reset_cause = "wwdg";
  else if (csr & RCC_CSR_SFTRSTF) s_reset_cause = "sw";
  else if (csr & RCC_CSR_PORRSTF) s_reset_cause = "por";
  else if (csr & RCC_CSR_PINRSTF) s_reset_cause = "pin";
  else if (csr & RCC_CSR_LPWRRSTF) s_reset_cause = "lpwr";
  else s_reset_cause = "unknown";
  RCC->CSR |= RCC_CSR_RMVF;
}

const char *board_reset_cause(void) { return s_reset_cause; }

#ifdef VE_HW_IWDG
static void iwdg_init_4s(void) {
  IWDG->KR = 0x5555u; /* 解锁 PR / RLR 写保护 */
  IWDG->PR = 4u;      /* /64 -> 32 kHz / 64 = 500 Hz */
  IWDG->RLR = 2000u;  /* 2000 ticks -> ~4.0 s 超时 */
  uint32_t wait = 100000u;
  while ((IWDG->SR & (IWDG_SR_PVU | IWDG_SR_RVU)) && wait > 0u) {
    --wait;
  }
  IWDG->KR = 0xAAAAu;
  IWDG->KR = 0xCCCCu;
}
#endif

void board_watchdog_kick(void) {
#ifdef VE_HW_IWDG
  IWDG->KR = 0xAAAAu;
#endif
}

int board_iwdg_active(void) {
#ifdef VE_HW_IWDG
  return 1;
#else
  return 0;
#endif
}

/* ------------------------------------------------------------------ 可选真板 168 MHz PLL 时钟 */
#ifdef VE_HW_PLL_168MHZ
static void clock_init_pll_168mhz(void) {
  RCC->APB1ENR |= RCC_APB1ENR_PWREN;
  (void)RCC->APB1ENR;
  PWR->CR |= PWR_CR_VOS; /* Scale 1：168 MHz 必需 */

  /* 优先尝试 STM32F4 Discovery 8 MHz 外部晶振 HSE，超时则回退 HSI 16 MHz 锁相至 168 MHz */
  RCC->CR |= RCC_CR_HSEON;
  uint32_t wait = 200000u;
  while (!(RCC->CR & RCC_CR_HSERDY) && wait > 0u) {
    --wait;
  }
  const int use_hse = (RCC->CR & RCC_CR_HSERDY) != 0u;
  const uint32_t pllm = use_hse ? (VE_HSE_HZ / 1000000u) : 16u; /* VCO 输入 = 1 MHz */
  const uint32_t plln = 336u;                                   /* VCO 输出 = 336 MHz */
  const uint32_t pllp = 0u;                                     /* PLLP = /2 -> SYSCLK = 168 MHz */
  const uint32_t pllq = 7u;                                     /* PLLQ = /7 -> 48 MHz */
  const uint32_t pllsrc = use_hse ? RCC_PLLCFGR_PLLSRC_HSE : RCC_PLLCFGR_PLLSRC_HSI;

  RCC->PLLCFGR = (pllm << RCC_PLLCFGR_PLLM_Pos) |
                 (plln << RCC_PLLCFGR_PLLN_Pos) |
                 (pllp << RCC_PLLCFGR_PLLP_Pos) |
                 (pllq << RCC_PLLCFGR_PLLQ_Pos) |
                 pllsrc;

  RCC->CR |= RCC_CR_PLLON;
  wait = 200000u;
  while (!(RCC->CR & RCC_CR_PLLRDY) && wait > 0u) {
    --wait;
  }
  if (!(RCC->CR & RCC_CR_PLLRDY)) {
    return;
  }

  /* 168 MHz @ 2.7-3.6V：5 Wait States + 预取 + ICache + DCache */
  FLASH->ACR = FLASH_ACR_PRFTEN | FLASH_ACR_ICEN | FLASH_ACR_DCEN | FLASH_ACR_LATENCY_5WS;

  /* AHB=168 MHz (/1), APB1=42 MHz (/4), APB2=84 MHz (/2) */
  RCC->CFGR = (RCC->CFGR & ~(RCC_CFGR_HPRE | RCC_CFGR_PPRE1 | RCC_CFGR_PPRE2 | RCC_CFGR_SW)) |
              RCC_CFGR_HPRE_DIV1 | RCC_CFGR_PPRE1_DIV4 | RCC_CFGR_PPRE2_DIV2 | RCC_CFGR_SW_PLL;
  wait = 200000u;
  while (((RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_PLL) && wait > 0u) {
    --wait;
  }
  if ((RCC->CFGR & RCC_CFGR_SWS) == RCC_CFGR_SWS_PLL) {
    SystemCoreClock = VE_CPU_HZ;
    s_apb1_hz = VE_CPU_HZ / 4u; /* 42 MHz */
    s_pll_active = 1;
  }
}
#endif

uint32_t board_apb1_hz(void) { return s_apb1_hz; }
int board_pll_active(void) { return s_pll_active; }

/* ------------------------------------------------------------------ UART：USART2，PA2/PA3，AF7 + RXNE 环形缓冲 */
static uint8_t s_rx_ring[VE_UART_RX_BUF_SIZE];
static volatile uint16_t s_rx_head = 0u;
static volatile uint16_t s_rx_tail = 0u;
static volatile uint32_t s_rx_overruns = 0u;

void USART2_IRQHandler(void) {
  uint32_t sr = USART2->SR;
  while (sr & (USART_SR_RXNE | USART_SR_ORE)) {
    const int has_data = (sr & USART_SR_RXNE) != 0u;
    if (sr & USART_SR_ORE) {
      ++s_rx_overruns;
    }
    const uint8_t b = (uint8_t)(USART2->DR & 0xFFu);
    if (has_data) {
      const uint16_t head = s_rx_head;
      const uint16_t next = (uint16_t)((head + 1u) & VE_UART_RX_BUF_MASK);
      if (next != s_rx_tail) {
        s_rx_ring[head] = b;
        __DMB();
        s_rx_head = next;
      } else {
        ++s_rx_overruns;
      }
    }
    sr = USART2->SR;
  }
}

static void uart_init(void) {
  s_rx_head = 0u;
  s_rx_tail = 0u;
  s_rx_overruns = 0u;

  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
  RCC->APB1ENR |= RCC_APB1ENR_USART2EN;
  (void)RCC->APB1ENR;

  GPIOA->MODER &= ~(GPIO_MODER_MODER2 | GPIO_MODER_MODER3);
  GPIOA->MODER |= (2u << GPIO_MODER_MODER2_Pos) | (2u << GPIO_MODER_MODER3_Pos);
  GPIOA->AFR[0] &= ~((0xFu << GPIO_AFRL_AFSEL2_Pos) | (0xFu << GPIO_AFRL_AFSEL3_Pos));
  GPIOA->AFR[0] |= (7u << GPIO_AFRL_AFSEL2_Pos) | (7u << GPIO_AFRL_AFSEL3_Pos);

  /* 按实际 APB1 时钟计算 115200 bps 分频（默认 HSI 16 MHz -> 139；PLL 42 MHz -> 365） */
  USART2->BRR = (uint16_t)((s_apb1_hz + VE_UART_BAUD / 2u) / VE_UART_BAUD);
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE | USART_CR1_RXNEIE;

  NVIC_SetPriority(USART2_IRQn, 1u);
  NVIC_EnableIRQ(USART2_IRQn);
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
  while (s_rx_head == s_rx_tail) {
    board_watchdog_kick();
  }
  __DMB();
  const uint16_t tail = s_rx_tail;
  const uint8_t b = s_rx_ring[tail];
  __DMB();
  s_rx_tail = (uint16_t)((tail + 1u) & VE_UART_RX_BUF_MASK);
  return b;
}

void uart_read_exact(uint8_t *buf, int len) {
  for (int i = 0; i < len; ++i) {
    buf[i] = uart_read_byte();
  }
}

int uart_read_byte_timeout(uint32_t timeout_cycles) {
  const uint32_t start = cycles_now();
  while (s_rx_head == s_rx_tail) {
    board_watchdog_kick();
    if ((uint32_t)(cycles_now() - start) >= timeout_cycles) {
      return -1;
    }
  }
  __DMB();
  const uint16_t tail = s_rx_tail;
  const uint8_t b = s_rx_ring[tail];
  __DMB();
  s_rx_tail = (uint16_t)((tail + 1u) & VE_UART_RX_BUF_MASK);
  return (int)b;
}

int uart_read_exact_timeout(uint8_t *buf, int len, uint32_t byte_timeout_cycles) {
  for (int i = 0; i < len; ++i) {
    const int b = uart_read_byte_timeout(byte_timeout_cycles);
    if (b < 0) return i;
    buf[i] = (uint8_t)b;
  }
  return len;
}

uint32_t uart_rx_overruns(void) { return s_rx_overruns; }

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
  latch_reset_cause();
#ifdef VE_HW_PLL_168MHZ
  clock_init_pll_168mhz();
#endif
  uart_init();
  cycles_init();
#ifdef VE_HW_IWDG
  iwdg_init_4s();
#endif
}
