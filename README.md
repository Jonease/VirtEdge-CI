# VirtEdge-CI

零硬件虚拟 MCU 上的 INT8 轴承异常检测与虚拟 HIL CI。

项目在 Renode 仿真的 STM32F407（Cortex-M4F）上运行 TFLite Micro INT8 量化模型，对轴承振动数据做异常检测。虚拟 MCU 通过 UART 输出 JSON 结果，宿主机程序桥接转发到 MQTT，并在 Web 看板上展示。GitHub Actions 无头运行整条链路，检查模型的资源占用、推理延迟与检测效果。

## 组成

- `firmware/` 虚拟 MCU 固件：特征提取与 INT8 推理
- `renode/` Renode 仿真脚本
- `host/` 串口到 MQTT 的桥接与看板
