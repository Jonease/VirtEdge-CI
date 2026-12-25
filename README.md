# VirtEdge-CI

零硬件虚拟 MCU 上的 INT8 轴承异常检测与虚拟 HIL CI。

项目在 Renode 仿真的 STM32F407VG（Cortex-M4F）上运行 TFLite Micro + CMSIS-NN INT8 全量化自编码器，对 CWRU 轴承振动数据做无监督异常检测。虚拟 MCU 通过 USART2 逐窗输出 JSON，宿主机桥接转发到 Mosquitto MQTT，并在纯静态 Web 看板上实时展示。GitHub Actions 无头运行整条虚拟 HIL 与端到端 MQTT 链路，自动校验 Flash/RAM/Arena 占用、Golden 逐位一致性、跨负载与加噪分场景 F1/ROC-AUC 及周期回归。

## 架构

```
CWRU 48 kHz (统一抽取至 12 kHz，0-2 hp 训练 / 3 hp 完整留出)
   └─ training/train.py (噪声增强 + 3 折 LOLO 阈值标定)
         └─► INT8 自编码器 (.tflite / model_data.cc) + golden.json + 5 场景 300 条 test_vectors.c
                                │
                                ▼
Renode STM32F407VG ──► CMSIS-DSP 1024 点 RFFT (36 维特征) ──► TFLM + CMSIS-NN INT8 推理
                                │
                          USART2 JSONL (TCP 3456)
                                │
                                ▼
                       host/bridge.py ──► Mosquitto (1883 / WS 9001) ──► host/dashboard/index.html
                                │
                       GitHub Actions CI (renode-test + check_resources + evaluate + E2E MQTT)
```

## 目录结构

| 目录 / 文件 | 说明 |
|---|---|
| `training/` | CWRU 数据下载与统一 12 kHz 下采样（`cwru.py`）、36 维特征提取参考实现（`features.py`）、跨负载噪声增强训练与 LOLO 无监督阈值标定（`train.py`），以及入库的模型、指标与 golden（`artifacts/`） |
| `firmware/` | STM32F407VG 裸机固件（CMake + `arm-none-eabi-gcc`）：寄存器级 USART2 与 DWT/SysTick 周期计数、CMSIS-DSP 1024 点 RFFT 特征提取、TFLM + CMSIS-NN INT8 推理、零堆 JSON 输出 |
| `renode/` | Renode 平台配置（`virtedge.repl`）、仿真启动脚本（`virtedge.resc`）和 Robot Framework HIL 测试（`virtedge.robot`） |
| `host/` | 串口到 MQTT 桥接（`bridge.py`）、Mosquitto 配置（`mosquitto.conf`）、纯静态 mqtt.js + Chart.js 看板（`dashboard/index.html`）与本地一键编排（`docker-compose.yml`） |
| `tools/` | Flash/RAM/Arena 门限检查（`check_resources.py`）、Golden 对齐与分场景 F1/AUC/周期回归评估（`evaluate.py`）、基线 Δ 对比报告生成（`render_report.py`）、端到端 MQTT 校验（`verify_e2e_mqtt.py`）与性能基线（`baseline.json`） |
| `tests/` | `pytest` 单元测试与门禁负向测试：验证 `>1 LSB` 漂移、周期退化、分场景 F1 跌落、Flash/RAM/Arena 超限与串口协议异常均能可靠触发失败 |
| `.github/workflows/` | 自动虚拟 HIL CI（`ci.yml`，含 `pytest`、Job Summary 与 PR 基线 Δ 幂等评论）与手动重新训练工作流（`train.yml`） |

## 评估协议与关键发现

为了避免 CWRU 同分布评测“过于干净”掩盖真实部署风险，训练与评测遵循严格的无泄漏、100% 无监督设定：

1. **统一采样率与防泄漏切分**：CWRU 正常基线数据仅有 48 kHz 采样，统一选用 48 kHz 驱动端正常与故障数据并抗混叠下采样到 12 kHz；正常数据按时间顺序切分，避免滑窗重叠泄漏。
2. **跨负载域泛化（0–2 hp → 未见 3 hp）**：训练、特征归一化、INT8 校准与阈值标定仅使用 `0 / 1 / 2 hp` 正常数据；`3 hp` 正常（`100.mat`）与全部 9 类 `3 hp` 故障完全留出作为未见工况测试集。
3. **固定底噪 SNR 压力测试**：环境白噪声功率以 `0–2 hp` 正常基线 RMS（`0.0636 g`）为参考，对正常与故障窗口叠加相同强度的背景底噪（避免按各自窗口 RMS 加噪导致故障能量被人为放大）。
4. **噪声增强 + LOLO 阈值标定**：
   - 若仅用干净 `0–2 hp` 正常数据训练并取同域验证集 99 分位作阈值，在未见 `3 hp` 负载上虽能区分正常与故障（AUC = 1.0），但域偏移会导致误报率（FPR）飙升至接近 100%；
   - 改为仅在 `0–2 hp` 正常训练集上引入环境噪声（15/10/5 dB）与 ±12% 幅值扰动增强，并在 `{0, 1, 2} hp` 内做 3 折 **Leave-One-Load-Out (LOLO)** INT8 交叉验证取 99 分位标定阈值（`3.0958`，全程零 `3 hp`、零故障标签），跨负载误报率即降至 0%。

### 离线全量跨负载 3 hp 噪声压力曲线（float32 vs INT8，N = 1,303）

| 3 hp 环境底噪 SNR | float32 AUC | float32 F1 / FPR | INT8 AUC | INT8 F1 / FPR | INT8 正常中位分 / 故障 5% 分 |
|---|---:|---:|---:|---:|---:|
| clean | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | 0.76 / 13.25 |
| 15 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | 0.65 / 10.83 |
| 10 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | 0.57 / 9.11 |
| 5 dB | 1.0000 | 1.0000 / 0.00% | 1.0000 | 1.0000 / 0.00% | 0.47 / 7.08 |
| 0 dB | 1.0000 | 0.9910 / 0.00% | 1.0000 | 0.9995 / 0.00% | 0.59 / 5.87 |
| -3 dB | 1.0000 | 0.9539 / 0.00% | 1.0000 | 0.9995 / 0.42% | 1.73 / 6.66 |
| -6 dB | 0.9921 | 0.8751 / 0.00% | 1.0000 | 0.9004 / 100.0% | 4.87 / 9.15 |
| -9 dB | 0.8945 | 0.8823 / 28.8% | 0.9993 | 0.9004 / 100.0% | 10.34 / 14.01 |

> **量化边界观察**：在 `clean` 至 `-3 dB` 范围内 INT8 与 float32 表现一致；到 `-6 dB` 以下时，强环境噪声使正常窗口的标准化特征超出 INT8 输入动态范围（`[-4.59, +5.77]`）发生饱和截断，导致 INT8 误报率比 float32 更早抬升（`-6 dB` 起触顶），清晰划出了当前 INT8 模型与阈值的有效抗噪工作区间（≥ -3 dB）。

## 虚拟 HIL 实测结果（STM32F407VG @ Renode 1.15.3）

固件内置 5 场景 × 60 条平衡测试向量（共 300 条，9 类故障分层抽样），每次 CI 在 Renode 中无头跑完：

| 指标 | 实测值 | 门限 |
|---|---:|---:|
| 固件本体 Flash（代码 + TFLM + CMSIS-DSP + 9.3 KB 模型，不含内置测试向量） | 61,548 B (~60.1 KB) | ≤ 256 KB |
| 总 Flash（含 615.0 KB 300 条测试向量） | 676,548 B (~660.7 KB) | ≤ 1 MB |
| 总 RAM（data + bss，含 8 KB 栈与 4 KB Arena） | 25,760 B (~25.2 KB) | ≤ 64 KB |
| TFLM Tensor Arena 实占 | 2,260 / 4,096 B | ≤ 8 KB |
| MCU vs Python Golden `q_out` 最大绝对误差（300 × 36 = 10,800 输出） | **0 LSB**（100% 逐位一致） | ≤ 1 LSB |
| 虚拟 MCU 分场景表现（`in_domain_clean` / `3hp clean` / `5 dB` / `0 dB` / `-3 dB`） | F1 = 1.00 / 1.00 / 1.00 / 1.00 / 0.9836（全部 AUC = 1.00） | 分场景门限全绿 |
| 平均特征提取 / INT8 推理周期（Renode SysTick @ 168 MHz 估算） | 80,648 cyc (≈480 µs) / 18,610 cyc (≈111 µs) | 相对基线 ≤ +10% |

> Renode 为功能级仿真而非周期精确模型，周期数用于版本间性能回归监控，按 168 MHz 换算的微秒仅供参考。

## 快速开始

### 1. 编译固件

```bash
# 拉取固定 commit 的 CMSIS-DSP / cmsis_device_f4 并生成带 CMSIS-NN 的 TFLM 源码树
bash firmware/scripts/fetch_deps.sh

# 交叉编译 STM32F407VG 固件（需要 gcc-arm-none-eabi 与 cmake）
cmake -S firmware -B firmware/build
cmake --build firmware/build -j
```

### 2. 运行门禁单测、虚拟 HIL 测试与基线对比报告

```bash
# 运行门禁正向/负向单元测试（无需 ARM 工具链与 TensorFlow）
pytest -v tests/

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

### 3. 本地一键启动 MQTT + 虚拟 MCU + 看板

先完成步骤 1 生成 `firmware/build/virtedge.elf`，然后：

```bash
cd host && docker compose up
```

浏览器打开 `http://localhost:8080` 查看实时异常分数、阈值线、场景标签、周期统计与推理事件流（看板通过 `ws://localhost:9001` 直连 Mosquitto）。

### 4. 重新训练与导出模型（可选）

模型产物已入库（`training/artifacts/` 与 `firmware/model/`），日常构建和 CI 无需训练。如需重新训练：

```bash
pip install -r training/requirements.txt
python3 training/train.py --data ~/data/cwru --download
```
