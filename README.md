# VirtEdge-CI

零硬件虚拟 MCU 上的 INT8 轴承异常检测与虚拟 HIL CI。

项目在 Renode 仿真的 STM32F407VG（Cortex-M4F）上运行 TFLite Micro + CMSIS-NN INT8 全量化自编码器，对 CWRU 轴承振动数据做无监督异常检测。虚拟 MCU 通过 USART2 逐窗输出 JSON，宿主机桥接转发到 Mosquitto MQTT，并在纯静态 Web 看板上实时展示。GitHub Actions 无头运行整条虚拟 HIL 与端到端 MQTT 链路，自动校验 Flash/RAM/Arena 占用、Golden 逐位一致性、F1/ROC-AUC 检测指标与周期回归。

## 架构

```
CWRU 48 kHz (下采样至 12 kHz)
   └─ training/train.py ──► INT8 自编码器 (.tflite / model_data.cc) + golden.json + test_vectors.c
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
| `training/` | CWRU 数据下载与统一 12 kHz 下采样（`cwru.py`）、36 维特征提取参考实现（`features.py`）、仅用正常数据训练的自编码器与全整型 INT8 量化导出（`train.py`），以及入库的模型与 golden（`artifacts/`） |
| `firmware/` | STM32F407VG 裸机固件（CMake + `arm-none-eabi-gcc`）：寄存器级 USART2 与 DWT/SysTick 周期计数、CMSIS-DSP 1024 点 RFFT 特征提取、TFLM + CMSIS-NN INT8 推理、零堆 JSON 输出 |
| `renode/` | Renode 平台配置（`virtedge.repl`）、仿真启动脚本（`virtedge.resc`）和 Robot Framework HIL 测试（`virtedge.robot`） |
| `host/` | 串口到 MQTT 桥接（`bridge.py`）、Mosquitto 配置（`mosquitto.conf`）、纯静态 mqtt.js + Chart.js 看板（`dashboard/index.html`）与本地一键编排（`docker-compose.yml`） |
| `tools/` | Flash/RAM/Arena 门限检查（`check_resources.py`）、Golden 对齐与 F1/AUC/周期回归评估（`evaluate.py`）、端到端 MQTT 校验（`verify_e2e_mqtt.py`）与性能基线（`baseline.json`） |
| `.github/workflows/` | 自动虚拟 HIL CI（`ci.yml`）与手动重新训练工作流（`train.yml`） |

## 基准实测结果（STM32F407VG @ Renode 1.15.3）

| 指标 | 实测值 | 门限 |
|---|---:|---:|
| 固件本体 Flash（代码 + TFLM + CMSIS-DSP + 9.3 KB 模型，不含内置测试向量） | 61,508 B (~60.1 KB) | ≤ 256 KB |
| 总 RAM（data + bss，含 8 KB 栈与 4 KB Arena） | 25,760 B (~25.2 KB) | ≤ 64 KB |
| TFLM Tensor Arena 实占 | 2,260 / 4,096 B | ≤ 8 KB |
| MCU vs Python Golden `q_out` 最大绝对误差（200 × 36 输出） | 0 LSB（100% 逐位一致） | ≤ 1 LSB |
| 检测效果（200 条正常/故障平衡测试向量） | F1 = 1.0000 · ROC-AUC = 1.0000 | F1 ≥ 0.90 · AUC ≥ 0.95 |
| 平均特征提取 / INT8 推理周期（Renode SysTick @ 168 MHz 估算） | 80,728 cyc (≈480 µs) / 18,607 cyc (≈111 µs) | 相对基线 ≤ +10% |

> **说明**：
> - CWRU 正常基线数据仅有 48 kHz 采样，训练脚本统一使用 48 kHz 驱动端正常与故障数据并抗混叠下采样到 12 kHz，避免采样率差异泄漏；按时间顺序切分正常数据的 train/val/test 避免重叠窗泄漏；但 CWRU 单套健康轴承与人工 EDM 缺陷区分度较高，实际工业现场数据上的指标会低于本基准。
> - Renode 为功能级仿真而非周期精确模型，周期数用于版本间性能回归监控，按 168 MHz 换算的微秒仅供参考。

## 快速开始

### 1. 编译固件

```bash
# 拉取固定 commit 的 CMSIS-DSP / cmsis_device_f4 并生成带 CMSIS-NN 的 TFLM 源码树
bash firmware/scripts/fetch_deps.sh

# 交叉编译 STM32F407VG 固件（需要 gcc-arm-none-eabi 与 cmake）
cmake -S firmware -B firmware/build
cmake --build firmware/build -j
```

### 2. 运行虚拟 HIL 测试与评估

```bash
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
```

### 3. 本地一键启动 MQTT + 虚拟 MCU + 看板

先完成步骤 1 生成 `firmware/build/virtedge.elf`，然后：

```bash
cd host && docker compose up
```

浏览器打开 `http://localhost:8080` 查看实时异常分数、阈值线、周期统计与推理事件流（看板通过 `ws://localhost:9001` 直连 Mosquitto）。

### 4. 重新训练与导出模型（可选）

模型产物已入库（`training/artifacts/` 与 `firmware/model/`），日常构建和 CI 无需训练。如需重新训练：

```bash
pip install -r training/requirements.txt
python3 training/train.py --data ~/data/cwru --download
```
