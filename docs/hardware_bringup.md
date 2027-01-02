# STM32F407VG 物理真板烧录与联调手册

本手册面向将 VirtEdge-CI 固件从 Renode 虚拟仿真迁移到 **STM32F407G-DISC1 / STM32F407VG 物理开发板** 的实机部署流程。

## 1. 硬件接线（USART2 + ST-Link SWD）

| 信号 | STM32F407VG 引脚 | 复用功能 / 连接目标 | 说明 |
|---|---|---|---|
| `USART2_TX` | `PA2` | AF7 → USB-TTL `RX` | 115200 bps, 8N1（JSONL 遥测上行） |
| `USART2_RX` | `PA3` | AF7 → USB-TTL `TX` | 115200 bps, 8N1（`'VE'` 2058 B 数据帧 + `'VC'` 24 B 控制帧） |
| `GND` | `GND` | USB-TTL `GND` | 共地必需 |
| `SWDIO / SWCLK` | `PA13 / PA14` | 板载 ST-Link/V2-1 | 烧录与调试（STM32F407G-DISC1 默认短接 CN3） |

> **晶振与时钟**：STM32F407G-DISC1 板载 8 MHz 外部晶振（HSE）。启用 `-DVE_HW_PLL_168MHZ=ON` 后，[`clock_init_pll_168mhz`](../firmware/src/board.c) 会优先锁定 HSE 8 MHz 至 **SYSCLK 168 MHz / APB1 42 MHz / APB2 84 MHz**（5 WS + Prefetch + ICache/DCache）；若开发板未焊 HSE，超时后自动回退 HSI 16 MHz 锁相至 168 MHz，并自动按实际 APB1 频率计算 `USART2->BRR`。

## 2. 编译真板生产固件

```bash
# 1. 拉取第三方固件依赖（CMSIS-DSP / cmsis_device_f4 / TFLM + CMSIS-NN）
bash firmware/scripts/fetch_deps.sh

# 2. 编译真板生产镜像：跳过内置 300 窗自测 + 开启 168 MHz PLL + 开启 4 秒独立看门狗 IWDG
cmake -S firmware -B firmware/build_hw \
  -DVE_SKIP_SELFTEST=ON \
  -DVE_HW_PLL_168MHZ=ON \
  -DVE_HW_IWDG=ON
cmake --build firmware/build_hw -j

# 3. 核对 Flash / RAM 预算（预期：Flash ~70 KB / 896 KB，RAM ~27.5 KB / 128 KB）
python3 tools/check_resources.py --elf firmware/build_hw/virtedge.elf
```

> 若使用非 8 MHz HSE（如 25 MHz 外部晶振），可在 CMake 追加 `-DCMAKE_C_FLAGS="-DVE_HSE_HZ=25000000u"`。

## 3. 烧录到 STM32F407VG

Flash 分区由 [`firmware/linker/stm32f407vg.ld`](../firmware/linker/stm32f407vg.ld) 锁定为：
- `0x08000000 – 0x080DFFFF`（`896 KB`，Sectors 0–10）：固件代码与模型权重；
- `0x080E0000 – 0x080FFFFF`（`128 KB`，Sector 11）：掉电持久化按设备校准槽（固件升级不擦除该扇区即可保留已校准参数）。

使用 OpenOCD 或 `st-flash` 烧录：

```bash
# 方式 A：OpenOCD（推荐，仅擦写 ELF 覆盖的扇区，不破坏 Sector 11 校准数据）
openocd -f board/stm32f4discovery.cfg \
  -c "program firmware/build_hw/virtedge.elf verify reset exit"

# 方式 B：stlink-tools
st-flash --reset write firmware/build_hw/virtedge.bin 0x08000000
```

## 4. 启动物理串口桥接与离线看板

```bash
# 1. 启动本地 Mosquitto（1883 / WS 9001）
mosquitto -c host/mosquitto.conf -d

# 2. 启动双向桥接（直连物理串口，POSIX 原生 termios 原始 8N1 透传，支持拔插自动重连）
python3 host/bridge.py \
  --serial /dev/ttyUSB0 --baud 115200 \
  --mqtt-host localhost --mqtt-port 1883 \
  --device stm32f407-board01

# 3. 启动同源离线看板（浏览器访问 http://localhost:8080/?device=stm32f407-board01）
python3 host/dashboard_server.py --port 8080 --mqtt-host localhost --mqtt-port 1883
```

## 5. 上电自检清单

在看板或串口日志中核对首行 `boot` JSON 与 `get_state` 响应：
1. `"pll_168m":true, "apb1_hz":42000000, "clk":"dwt"` — 确认已切换 168 MHz PLL 且真板 DWT 硬件周期计数器生效；
2. `"iwdg":true, "rst":"por"`（或 `"pin"`）— 确认 4 秒看门狗已激活且非异常看门狗复位（`"iwdg"`）；
3. `"rx_buf":4096, "rx_ovr":0` — 确认 USART2 中断接收环形缓冲无溢出；
4. `"stack_peak" < 6144`（总栈 `8192 B`）— 确认运行峰值栈水位留有充足安全余量；
5. 在看板执行一次 **启动基线校准 (N=20)** 后断电重启，确认 `boot` 中 `"persist_loaded":true, "persist_seq":>=1` 自动恢复设备基线。
