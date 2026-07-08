# 项目概述

构建一个**解析 + 校准混合**的训练性能仿真系统，用于评估大模型在不同 GPU / 昇腾集群上的训练性能。

## 解决的问题
- 给定模型 / 集群 / 并行策略，**预先**估算 MFU、吞吐、单 iter 时间、显存占用
- 在不真正提交大规模训练前，比较不同并行策略的优劣（DP/TP/PP/EP/SP/CP × ZeRO × 调度 × 重计算）
- 识别瓶颈：计算 / 通信 / 气泡 / 显存 swap / host

## 覆盖的模型机制
- 注意力：MHA / GQA / **MLA**
- FFN：稠密 SwiGLU / **MoE（含共享专家 + 路由专家）**
- 训练特性：MTP、激活重计算（none / selective / full / fine-grained）
- 精度：FP8 / BF16 / FP16 / FP32 混合精度

## 覆盖的并行
- 数据并行 DP（含 ZeRO 0/1/2/3）
- 张量并行 TP + 序列并行 SP
- 上下文并行 CP（长序列）
- 流水线并行 PP（GPipe / 1F1B / Interleaved / **ZB-1P / ZB-2P / DualPipe**）
- 专家并行 EP

## 覆盖的硬件
- NVIDIA：A100、H100、H100 NVL72（NVLink Switch）、（预留 B200）
- 华为昇腾：A3 384 超节点、950DT 1024 超节点（灵衢 1.0 / 2.0）
- 网络：NVLink、PCIe、IB NDR、RoCE、灵衢

## 输出
- iter_time / MFU / HFU / MBU（含 P50 / P95）
- tokens/s（区分 active / total）
- 三轨时间线（TensorCore / Vector / Comm）
- 瓶颈定位（最瓶颈算子 / 最瓶颈 GPU / 类别占比）
- 显存峰值与降级情况
- **confidence 标签**贯穿全链路

## 设计哲学
- **解析模型**给结构化、可解释的预测（默认 ±25% 误差）
- **校准回路**用真实 profiler trace 把误差压到 ±10%
- **不确定性传播**：低置信度配置不出绝对结论，仅做对比
