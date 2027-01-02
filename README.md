# VirtEdge-CI

零硬件虚拟 MCU 上的 INT8 轴承异常检测与虚拟 HIL CI。

项目在 Renode 仿真的 STM32F407VG（Cortex-M4F）上运行 TFLite Micro + CMSIS-NN INT8 全量化自编码器，对 CWRU 轴承振动数据做无监督异常检测。固件支持 **300 窗多场景自测**、**UART RX 二进制帧实时流式推理** 与 **片上自适应阈值（无监督 SNR 分档查找表 LUT + 按设备在线基线校准）**：虚拟 MCU 通过 USART2 双向与宿主机桥接通讯，结果经 Mosquitto MQTT 推送到实时 Web 看板，并支持在看板上实时切换工况、注入故障、模拟异构基线偏移、调节环境底噪 SNR，以及下发 `'VC'` 控制帧在线切换阈值策略或触发设备基线校准。GitHub Actions 无头运行整条虚拟 HIL 与双向 MQTT 链路，自动校验 Flash/RAM/Arena 占用、Golden 逐位一致性、跨负载与加噪分场景 F1/ROC-AUC、CRC-16 流式推理、片上 SNR LUT 与按设备在线校准闭环及周期回归。

![VirtEdge-CI 实时看板（虚拟 STM32F407 经 UART RX 实时推理：-6 dB 片上 SNR LUT 动态抬升阈值零误报 → 2.0× 异构基线在线校准 N=20 → 联合自适应故障检测）](docs/dashboard_live.png)

## 架构

```
CWRU 48 kHz (统一抽取至 12 kHz，0-2 hp 训练 / 3 hp 完整留出)
   └─ training/train.py (噪声增强 + 3 折 LOLO 阈值与 SNR LUT 标定)
         └─► INT8 自编码器 (.tflite / model_data.cc) + model_config.h (含 SNR LUT) + golden.json + 300 条 test_vectors.c
                                │
                                ▼
Renode STM32F407VG ──► CMSIS-DSP 1024 点 RFFT (36 维特征) ──► TFLM + CMSIS-NN INT8 推理 ──► 片上 SNR LUT / 按设备 IQR 校准
        ▲                                                                                                │
        │  USART2 RX: 2058 B 数据帧 ('VE') + 24 B 控制帧 ('VC') + CRC16                                    │ USART2 TX: JSONL
        └──────────────────────────────── host/bridge.py (TCP 3456) ◄────────────────────────────────────┘
                                                   ▲  │
                       rx/frame & mcu_cmd (MQTT)   │  ▼  boot / inference / summary / stream_ready / ctrl_ack / cal_done
                                          Mosquitto (1883 / WS 9001)
                                            ▲              │
                              cmd (MQTT)    │              ▼
                  host/streamer.py ◄────────┴──────► host/dashboard_server.py + host/dashboard/index.html
```

## 目录结构

| 目录 / 文件 | 说明 |
|---|---|
| `training/` | 多数据集零泄漏加载器（`datasets/`：CWRU、UORED-VAFCLS、XJTU-SY、NASA IMS、Paderborn KAt 适配器）、36 维特征提取参考实现（`features.py`）、自适应阈值与无监督 SNR LUT 参考实现（`threshold.py`）、7 模型基线与体积估算（`baselines.py`）、对比与 5 维消融套件（`benchmark.py`）、跨负载/跨轴承 INT8 训练与导出（`train.py`），以及入库产物（`artifacts/`，含 `benchmark_results.json` 与 `hil_{uored,xjtu}.json`） |
| `firmware/` | STM32F407VG 裸机固件（CMake + `arm-none-eabi-gcc`，热路径 DSP/CMSIS-NN `-O3` + 全局 `-Os`）：USART2 `RXNE` 中断驱动 4 KB 环形接收缓冲（含 25 ms 字节间超时自愈、溢出与错帧自诊断计数）、8 KB 主栈高水印峰值检测（`0xA5A5A5A5` 涂色扫描）、`RCC->CSR` 复位源上报、可选真板 168 MHz PLL 时钟（`-DVE_HW_PLL_168MHZ=ON`）与 4 秒独立看门狗（`-DVE_HW_IWDG=ON`）、Flash Sector 11 (`0x080E0000`, 128 KB) 磨损均衡 + CRC-16 掉电持久化校准槽（`src/persist.{h,c}`，掉电撕裂自动回退 `seq-1`）、DWT/SysTick 周期计数、Flash 半表 Hann 窗 + CMSIS-DSP 1024 点 RFFT（36 维特征）、TFLM + CMSIS-NN INT8 推理、片上自适应阈值（`src/threshold.{h,c}`：SNR LUT / 按设备在线 IQR 校准 / M-of-K 告警防抖 / 校准期静音 / `SET_CAL` 参数恢复）、零堆 JSON 输出、半字节查表 CRC-16 `'VE'`/`'VC'` 双帧流式循环（可选 `-DVE_SKIP_SELFTEST=ON` 跳过内置自测） |
| `renode/` | Renode 平台配置（`virtedge.repl`）、仿真启动脚本（`virtedge.resc`）和 Robot Framework HIL 测试（`virtedge.robot`） |
| `host/` | 双帧二进制协议（`protocol.py`：2058 B `'VE'` 数据帧 + 24 B `'VC'` 控制帧，支持 `SET_MODE / CAL_START / CAL_RESET / GET_STATE / SET_DEBOUNCE / SET_CAL / FLASH_SAVE / FLASH_ERASE`）、同时支持 Renode TCP 与物理串口（`--serial /dev/ttyACM0 --baud 115200`，POSIX 原生 raw `termios` 零额外依赖）及断线自动重连的双向桥接（`bridge.py`）、实时振动推流与流控（`streamer.py`，支持 SNR 与异构基线偏移模拟）、同源 HTTP/MQTT 看板服务（`dashboard_server.py`，含多设备发现与 `/api/export` CSV/JSON 导出）、全离线静态化实时看板（`dashboard/index.html` + `dashboard/vendor/`，展示 Flash Sector 11 代次/`rx_ovr`/168M PLL 状态并支持一键写入/擦除 Flash 与离线导出）、Mosquitto 配置（`mosquitto.conf`）、共用轻量 `Dockerfile` 与带健康检查的一键编排（`docker-compose.yml`） |
| `tools/` | Flash/RAM/Arena/主栈高水印门限检查（`check_resources.py`）、Golden 与自适应阈值对齐评估（`evaluate.py`）、基线 Δ 对比报告生成（`render_report.py`）、跨数据集临时目录虚拟 HIL 验证器（`verify_cross_dataset_hil.py`）、Renode Flash Sector 11 跨 CPU 复位恢复与 168 MHz PLL/IWDG 启动专项门禁（`verify_flash_reboot.py`）、对比/消融绘图脚本（`plot_benchmarks.py`）、自测与双向流式/突发/Flash 持久化/自诊断/校准/防抖/超时端到端 MQTT 校验（`verify_e2e_mqtt.py`、`verify_e2e_stream.py`）与性能基线（`baseline.json`） |
| `tests/` | `pytest` 单元测试与门禁负向测试（61 项，由 51 个测试函数经参数化展开）：覆盖片上自适应阈值（宿主 `gcc -Werror` 编译真实 `threshold.c` 与 Python 逐帧交叉校验、M-of-K 防抖、校准期静音与 `SET_CAL`）、Flash Sector 11 掉电持久化（宿主 `gcc -Werror` 编译真实 `persist.c` 模拟 NOR Flash 物理约束、磨损均衡、写撕裂回退与扇区回绕）、`bridge.py` 真实 loopback TCP 断线自动重连与 Linux `pty` 物理串口 8N1 原始二进制透传、看板多设备发现/CSV 导出与离线资产检查、多数据集零泄漏切分、Paderborn `.mat` 解析、ADC 尺度不变性、`>1 LSB` 漂移、周期退化、分场景 F1 跌落、Flash/RAM/Arena/主栈高水印超限、CRC-16 错帧与 `'VE'/'VC'` 双帧协议 |
| `docs/` | 看板真实运行截图（`dashboard_live.png`）、STM32F407VG 物理真板烧录与串口联调手册（[`hardware_bringup.md`](docs/hardware_bringup.md)）、完整多数据集对比与消融实验报告（[`benchmark_report.md`](docs/benchmark_report.md)）及 5 张高清图表（`figures/`） |
| `.github/workflows/` | 自动虚拟 HIL CI（`ci.yml`，含去重触发与 `concurrency`、`pip` 缓存、`pytest`、绘图冒烟、三套 STM32F407VG 固件门禁：双模式 + `-DVE_SKIP_SELFTEST=ON` 纯流式 + `-DVE_HW_PLL_168MHZ=ON -DVE_HW_IWDG=ON` 真板镜像、Renode Flash Sector 11 跨复位持久化与 PLL/IWDG 启动验证、双向流式/突发 0 溢出/持久化/自诊断/防抖/超时/校准 E2E、Job Summary 与 PR 基线 Δ 幂等评论）与手动重新训练工作流（`train.yml`） |

## 评估协议与关键发现

为了避免单数据集同分布评测“过于干净”掩盖真实部署风险，训练与评测遵循严格的无泄漏、100% 无监督设定（完整多数据集协议与审计细节见 [`docs/benchmark_report.md`](docs/benchmark_report.md)）：

1. **统一采样率与防泄漏切分**：全部数据集经零相位多相抗混叠下采样至 12 kHz；CWRU 正常数据按时间顺序切分（`[0:75%]` 训练 / `[75%:88%]` 早停 / `[88%:100%]` 同域测试），`ref_rms`（`0.0636 g`）与 LOLO 标定均严格排除 `[88%:100%]` 测试尾段与未见 `3 hp`。
2. **跨负载域泛化（0–2 hp → 未见 3 hp）**：训练、特征归一化、INT8 校准与阈值标定仅使用 `0 / 1 / 2 hp` 正常数据；`3 hp` 正常（`100.mat`）与全部 9 类 `3 hp` 故障完全留出作为未见工况测试集。
3. **固定底噪 SNR 压力测试**：环境白噪声功率以 `0–2 hp` 训练正常基线 RMS（`0.0636 g`）为参考，对正常与故障窗口叠加相同强度的背景底噪（避免按各自窗口 RMS 加噪导致故障能量被人为放大）。
4. **噪声增强 + 跨折无监督标定 + 片上自适应阈值**：
   - 同域验证 `q99` 在未见 `3 hp` 负载上虽能区分故障（AUC = 1.0），但域偏移会导致误报率（FPR）飙升至 `93.6%–100%`；
   - 引入环境噪声（15/10/5 dB）与 ±12% 幅值扰动增强，并在 `{0, 1, 2} hp` 内做 3 折 **Leave-One-Load-Out (LOLO)** 标定 INT8 阈值（`3.2189`，全程零 `3 hp`、零故障标签），跨负载误报率即降至 `0.00%`；
   - 在跨多只实体轴承（UORED-VAFCLS / XJTU-SY）上，受控消融进一步证实**稳健分折中位 LOBO `q95`** 可抵御个别高基线离群轴承，将 XJTU 5 折部署 F1 由 `0.330` 跃升至 `0.765`（真实 STM32 HIL 实测由 `0.125` 跃升至 `0.8462`）；
   - **片上双机制自适应阈值（零权重改动）**：
     - **无监督 SNR 分档 LUT**：零额外 FFT，复用 32 维频带能量中最安静的 4 个频带均值估算环境底噪 SNR（对局部故障共振峰免疫），按查表动态切换阈值；在不改动任何模型权重的前提下，将 CWRU 3 hp 有效抗噪边界从 `-3 dB` 下探至 **`-6 dB`**（`-6 dB` 下 FPR 由 `100.0%` 降至 `0.85%`，F1 升至 `0.9981`），并解决 UORED 5 dB 噪声得分压缩问题；
     - **按设备在线稳健基线校准（Per-Asset IQR）**：投运初期采集前 `N` 帧（4–128 窗，512 B 静态 RAM，零堆分配）无故障归一化得分，以 `r50 + k·max(IQR, 0.10·r50, 0.02)` 算出设备倍率 `α`，支持独立 `ASSET` 与联合 `ASSET_SNR`（`τ = α · τ_lut(SNR)`）模式；在 2.5× 异构高基线偏移下可将未见 3 hp 误报率由 `93.63%` 降至 `0.00%` 同时保持 `100%` 故障召回。

### 离线全量跨负载 3 hp 噪声压力曲线（去泄漏模型，float32 vs INT8 静态 vs INT8 + SNR LUT，N = 1,303）

| 3 hp 环境底噪 SNR | float32 AUC | float32 F1 / FPR | INT8 AUC | INT8 静态 F1 / FPR | **INT8 + SNR LUT F1 / FPR** | INT8 正常中位分 / 故障 5% 分 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | **1.0000 / 0.00%** | 0.81 / 13.37 |
| 15 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | **1.0000 / 0.00%** | 0.68 / 10.62 |
| 10 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | **1.0000 / 0.00%** | 0.61 / 8.84 |
| 5 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | **1.0000 / 0.00%** | 0.48 / 6.62 |
| 0 dB | 1.0000 | 0.9483 / 0.00% | 1.0000 | 0.9991 / 0.00% | **1.0000 / 0.00%** | 0.69 / 5.83 |
| -3 dB | 0.9998 | 0.8821 / 0.00% | 1.0000 | 1.0000 / 0.00% | **0.9981 / 0.00%** | 1.95 / 6.85 |
| -6 dB | 0.9837 | 0.9196 / 0.42% | 1.0000 | 0.9004 / 100.0% | **0.9981 / 0.85%** | 5.26 / 9.99 |
| -9 dB | 0.9150 | 0.9079 / 90.7% | 0.9998 | 0.9004 / 100.0% | 0.9004 / 100.0% | 11.19 / 15.41 |

> **量化与自适应边界观察**：单静态阈值在 `-6 dB` 处因噪声抬升基线产生 100% 误报；启用片上无监督 SNR 分档 LUT 后，不修改模型权重即可将有效抗噪工作区间由 `-3 dB` 下探至 **`-6 dB`**（`F1 = 0.9981 / FPR = 0.85%`）；至 `-9 dB` 以下时，正常窗口特征大面积触及 INT8 输入饱和界（`[-4.59, +5.77]`），需结合 INT16 激活或扩展校准集进一步下探。

## 多数据集对比试验与消融总览（4 数据集 × 7 模型）

为验证方法在真实自然退化、跨实体轴承与跨工况下的可信度，项目在 **CWRU**、**UORED-VAFCLS**（20 只独立轴承，CC BY 4.0）、**XJTU-SY**（15 只全寿命加速退化轴承 × 3 工况）与 **NASA IMS**（3 组 100% 非加速自然工业失效）上统一评估了 7 种无监督检测器（另有已就绪并通过单元测试的 **Paderborn KAt** 适配器），并执行了 5 维受控消融（详见 **[`docs/benchmark_report.md`](docs/benchmark_report.md)**）：

| 模型 | 体积 / MACs | CWRU 3hp 0dB<br>AUC / F1 / FPR | UORED 5-Fold CB<br>AUC / 400N / FPR | XJTU 5-Fold CB<br>AUC / 0dB AUC / F1 | XJTU 3-Fold LOCO<br>AUC / q99 F1 / FPR | NASA IMS LORO<br>pAUC@0.1 / F1 / 自然失效捕获 | 5 基准均值<br>AUC / F1 |
|---|---:|---|---|---|---|---|---|
| `Time-4D` | 0.08 KB / 20 | 1.000 / 0.996 / 3.8% | 0.761 / 0.829 / 10.7% | 0.956 / 0.956 / 0.896 | 0.959 / 0.912 / 2.8% | 0.710 / 0.396 / 3/4 *(漏 Set3 B3)* | 0.887 / **0.783** |
| `PCA-6` | 0.98 KB / 432 | 1.000 / 0.985 / 0.0% | 0.758 / 0.806 / 9.1% | 0.945 / 0.967 / 0.785 | 0.941 / 0.865 / 8.7% | 0.664 / 0.482 / 3/4 *(漏 Set1 B3)* | 0.865 / 0.703 |
| `Mahalanobis-36` | 5.20 KB / 1,332 | 1.000 / 1.000 / 0.0% | 0.740 / 0.776 / 14.0% | 0.949 / 0.965 / 0.782 | 0.954 / 0.818 / 1.2% | 0.719 / 0.531 / — | 0.872 / 0.720 |
| `IForest-100` *(超预算)* | **156.8 KB** / 800 | 0.963 / 0.900 / **100%** | 0.696 / 0.701 / 9.0% | **0.984** / 0.950 / **0.918** | **0.984** / **0.940** / 1.4% | 0.583 / **0.085** *(几乎失效)* | 0.858 / 0.608 |
| `OC-SVM(RBF)` *(非SIMD)* | 35.4 KB / **8,820** | 1.000 / 0.900 / **100%** | **0.848** / **0.870** / 11.6% | 0.971 / 0.960 / 0.875 | 0.967 / **0.000** / 0.0% | 0.729 / 0.392 / — | **0.895** / 0.687 |
| `AE-FP32` | 10.0 KB / 2,448 | 1.000 / 0.980 / 0.0% | 0.808 / 0.841 / **4.7%** | 0.918 / 0.969 / 0.706 | 0.925 / 0.793 / 2.2% | 0.683 / 0.489 / — | 0.870 / 0.685 |
| **`AE-INT8` (部署)** | **9.2 KB / 2,448** | **1.000 / 1.000 / 0.0%** | **0.809 / 0.843 / 4.7%** | 0.927 / **0.969** / 0.765 | 0.953 / **0.925 / 2.7%** | **0.730 / 0.533 / 4/4 (0%早报, 11–91h)** | **0.885 / 0.718** |

![多数据集对比结果](docs/figures/fig1_multi_dataset_comparison.png)

![边缘部署帕累托权衡](docs/figures/fig5_mcu_pareto_efficiency.png)

## 虚拟 HIL 实测结果（STM32F407VG @ Renode 1.15.3）

仓库默认固件内置 CWRU 5 场景 × 60 条平衡测试向量（共 300 条，9 类故障分层抽样），默认启用片上无监督 SNR 分档 LUT，完成后自动进入 UART RX 实时流式 + `'VC'` 控制帧模式；同时使用 [`tools/verify_cross_dataset_hil.py`](tools/verify_cross_dataset_hil.py) 在独立临时目录零改动固件源码验证了 **UORED-VAFCLS** 与 **XJTU-SY** 跨轴承模型（原始波形不入库，严守许可证合规）：

| 实测数据集（未见测试域） | 固件本体 Flash | INT8 模型 | 总 RAM / Arena / 栈峰值 | Golden `q_out` 最大误差 | 平均特征 / 推理周期（168 MHz 估算） | 虚拟 MCU 实测检测表现 | 门禁 |
|---|---:|---:|---:|---:|---:|---|:-:|
| **CWRU**（默认 CI，真板就绪 + 可靠性加固，300 窗） | 70,568 B *(纯流式 69,976 B / PLL+IWDG 70,328 B)* | 9,392 B | **27,540 B** / 2,260 B / **1,632 B** *(8 KB 栈 19.9%)* | **0 LSB**（100%，10,800 输出；阈值误差 5.4e-7） | **77,305 cyc** (≈460 µs) / **16,539 cyc** (≈98 µs) | 5 场景全部 `F1 = 1.0000 / AUC = 1.0000 / FPR = 0%`；双向流式 10/10 **0 LSB**、CRC/超时自愈与自诊断 ✓、SNR LUT ✓、2.5× 在线校准（FP 4→0 / TP 4/4）✓、2/3 防抖 ✓、`SET_CAL` ✓、**Sector 11 跨复位持久化 ✓**、**4,116 B 双帧突发 `rx_ovr=0` ✓**、**168 MHz PLL + 4s IWDG 启动 ✓** | **PASS** |
| **UORED-VAFCLS**（离线 HIL 归档，v1.0.0 单静态，Fold 0，120 窗） | 62,132 B | 9,376 B | 27,808 B / 2,260 B / — | **0 LSB**（100%，4,320 输出） | 80,650 cyc (≈480 µs) / 18,608 cyc (≈111 µs) | Clean: `AUC = 0.8933 / F1 = 0.7368`；5 dB: `AUC = 0.9144 / FPR = 0% / F1 = 0.2353` *(现已内置自动 LOBO SNR LUT 导出与片上查表，本地重跑 `verify_cross_dataset_hil.py` 即可刷新至 F1 ~0.75)* | **PASS** |
| **XJTU-SY**（离线 HIL 归档，v1.0.0 单静态，Fold 0，120 窗） | 62,132 B | 9,376 B | 27,808 B / 2,260 B / — | **0 LSB**（100%，4,320 输出） | 80,648 cyc (≈480 µs) / 18,611 cyc (≈111 µs) | Clean: `AUC = 1.0000 / F1 = 0.8889 / FPR = 0%`；5 dB: `AUC = 1.0000 / F1 = 0.8000 / FPR = 0%` | **PASS** |

> **边界与门限说明**：
> - **门限与分区**：链接脚本将 1 MB Flash 划分为 `896 KB` 代码区（Sectors 0–10）+ `128 KB` 掉电校准持久化区（Sector 11 @ `0x080E0000`）；门限为固件本体 Flash ≤ 256 KB、总 Flash ≤ 1 MB（默认 CWRU 含 300 向量总 Flash `685,568 B`）、RAM ≤ 64 KB（当前实占 `27,540 B`，含 4 KB USART2 中断接收环形缓冲）、Arena ≤ 8 KB（配额 `3,072 B`，实占 `2,260 B`）、**主栈高水印 ≤ 6,144 B（8 KB 栈 75%，实占 `1,632 B` = 19.9%）**、Golden ≤ 1 LSB、阈值对齐 ≤ 1e-3、周期相对基线 ≤ +10%。
> - **CI 自动化 vs 离线归档**：GitHub Actions 每次 Push（`main`）/ PR 自动运行 **61 项 `pytest` 单测**（51 个测试函数，含真实 `threshold.c` / `persist.c` 宿主 C 单测、`bridge.py` loopback TCP 与 `pty` 物理串口测试、看板多设备/CSV 导出检查及 5 个数据集零泄漏切分校验）、绘图冒烟测试、**三套 STM32F407VG 固件编译门禁（双模式 + `-DVE_SKIP_SELFTEST=ON` 纯流式 + `-DVE_HW_PLL_168MHZ=ON -DVE_HW_IWDG=ON` 真板生产镜像）+ Renode HIL + 主栈高水印门禁 + Sector 11 跨复位持久化与 PLL/IWDG 启动门禁 + 双向 MQTT/流式/突发 0 溢出/自诊断/超时/防抖/在线校准 E2E**；因原始数据集总计 >6 GB、UORED 需 Mendeley 浏览器下载且 XJTU-SY 不可再分发原始波形，4 数据集对比结果与 UORED/XJTU 跨轴承 HIL 指标为本地离线跑完后入库脱敏汇总 JSON（[`docs/benchmark_report.md`](docs/benchmark_report.md) 第 6.2 节）。
> - **真板移植**：完整硬件接线、OpenOCD / `st-flash` 烧录与 `bridge.py --serial` 联调步骤见 [`docs/hardware_bringup.md`](docs/hardware_bringup.md)。

## 快速开始

### 1. 编译固件

```bash
# 拉取固定 commit 的 CMSIS-DSP / cmsis_device_f4 并生成带 CMSIS-NN 的 TFLM 源码树
bash firmware/scripts/fetch_deps.sh

# 交叉编译 STM32F407VG 双模式固件（需要 gcc-arm-none-eabi 与 cmake）
cmake -S firmware -B firmware/build
cmake --build firmware/build -j

# 可选：跳过内置自测，编译仅占 ~70.0 KB Flash / 27.5 KB RAM 的纯流式生产固件
# cmake -S firmware -B firmware/build_stream -DVE_SKIP_SELFTEST=ON
# cmake --build firmware/build_stream -j

# 可选：物理 STM32F407VG 真板固件（跳过自测 + 168 MHz PLL + 4s 独立看门狗 IWDG，详见 docs/hardware_bringup.md）
# cmake -S firmware -B firmware/build_hw_pll -DVE_SKIP_SELFTEST=ON -DVE_HW_PLL_168MHZ=ON -DVE_HW_IWDG=ON
# cmake --build firmware/build_hw_pll -j
```

### 2. 运行门禁单测、虚拟 HIL 测试与基线对比报告

```bash
# 运行全部 61 项正向/负向门禁、自适应阈值与 Flash 持久化宿主 C 单测、TCP/PTY 串口与多数据集零泄漏单测
python3 -m pytest -v tests/

mkdir -p build
renode-test -r build/robot renode/virtedge.robot

python3 tools/check_resources.py \
  --elf firmware/build/virtedge.elf \
  --uart-log build/uart_output.jsonl \
  --out build/resources.json

python3 tools/evaluate.py \
  --uart-log build/uart_output.jsonl \
  --golden training/artifacts/golden.json \
  --baseline tools/baseline.json \
  --resources build/resources.json \
  --out build/eval.json \
  --markdown build/summary.md

python3 tools/render_report.py \
  --resources build/resources.json \
  --eval build/eval.json \
  --baseline tools/baseline.json \
  --out build/pr_report.md
```

### 3. 本地一键启动虚拟 MCU + 实时流式推流 + 离线交互看板

先完成步骤 1 生成 `firmware/build/virtedge.elf`，然后：

```bash
cd host && docker compose up --build
```

浏览器打开 `http://localhost:8080`（所有前端脚本已内置 `host/dashboard/vendor/`，**无需外网 CDN 即可完全离线运行**；默认自动适配同源 `/api/state`，纯静态托管时直连 `ws://localhost:9001`）。虚拟 STM32F407 跑完 300 窗自测后自动切换到 `UART RX 流式就绪`，即可在页面顶部实时切换 **自动巡检 / 正常 (3 hp) / 注入故障 (3 hp)**、**环境底噪 SNR** 与 **异构轴承偏移 (1.0× / 2.0× / 2.5×)**，并通过 **MCU 片上自适应阈值控制条** 切换 `static / snr_lut / asset / asset_snr` 策略、调整 **M-of-K 告警防抖**（`1/1` / `2/3` / `3/3`）、一键触发 **按设备基线校准 (N=20)** 或 **恢复已缓存基线 (`SET_CAL`)**，观察虚拟 MCU 动态阈值线实时自适应贴合。

### 4. 重新训练、复现多数据集对比试验与跨数据集 HIL（可选）

默认 CWRU 模型产物与多数据集汇总指标已入库（`training/artifacts/` 与 `firmware/model/`），日常构建和 CI 无需训练。如需复现：

```bash
pip install -r training/requirements.txt

# 重新训练默认 CWRU 去泄漏模型
python3 training/train.py --data ~/data/cwru --download

# 运行 4 数据集 × 7 模型对比与 5 维消融并重绘图表
python3 training/benchmark.py \
  --cwru ~/data/cwru --uored ~/data/uored --xjtu ~/data/xjtu --ims ~/data/ims \
  --stage all --out training/artifacts/benchmark_results.json
python3 tools/plot_benchmarks.py \
  --input training/artifacts/benchmark_results.json \
  --metrics training/artifacts/metrics.json \
  --out-dir docs/figures

# 在独立临时目录验证 UORED / XJTU 跨轴承 STM32F407VG 虚拟 HIL（不改动仓库固件）
python3 tools/verify_cross_dataset_hil.py \
  --dataset uored --data ~/data/uored --work-dir /tmp/hil_uored --out training/artifacts/hil_uored.json
python3 tools/verify_cross_dataset_hil.py \
  --dataset xjtu --data ~/data/xjtu --work-dir /tmp/hil_xjtu --out training/artifacts/hil_xjtu.json
```

## 许可证与第三方声明

- **本项目源码**：采用 [MIT License](LICENSE) 开源。
- **构建时拉取的第三方固件依赖**（`firmware/scripts/fetch_deps.sh`，不随本仓库源码分发）：[TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro)（含 CMSIS-NN）、[ARM CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP) 与 [STMicroelectronics cmsis_device_f4](https://github.com/STMicroelectronics/cmsis_device_f4) 均采用 **Apache License 2.0**；仿真工具 [Renode](https://renode.io/) 采用 BSD-3-Clause。
- **内置离线看板前端依赖**（`host/dashboard/vendor/`）：[Chart.js](https://www.chartjs.org/) 4.4.7 与 [MQTT.js](https://github.com/mqttjs/MQTT.js) 5.10.1 均采用 **MIT License**。
- **公开轴承数据集**：本仓库**不包含任何原始公开数据集文件**，仅保留默认 CWRU 派生量化测试向量（`firmware/model/test_vectors.c`，源自 Case Western Reserve University 公开学术数据）及各数据集脱敏评估汇总指标（`training/artifacts/*.json`）。外部复现所需数据集均受其原发布方许可约束：
  - **CWRU**：Case Western Reserve University Bearing Data Center（学术公开数据）；
  - **UORED-VAFCLS**：Sehri, Dumond & Bouchard (*Data in Brief* 49:109327, 2023)，**CC BY 4.0**；
  - **XJTU-SY**：西安交通大学 / 昇阳科技（Wang et al., *IEEE Trans. Reliability* 2020），未声明再分发许可，本仓库严禁入库其原始波形；
  - **NASA IMS**：NASA Prognostics Data Repository / IMS Center（公开科研数据）；
  - **Paderborn KAt**：Lessmeier et al. (PHME 2016)，**CC BY-NC 4.0**（非商业署名，本仓库仅含数据加载适配器代码）。
