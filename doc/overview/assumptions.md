# 关键假设与简化

## 1. 已显式建模（旧版"简化"现在已纳入）
- ✅ Kernel launch overhead：按硬件分级显式建模（见 op_model.md §1.3）
- ✅ 利用率随形状变化：`util = f(M, N, K, dtype, hw)`（见 op_model.md §1.2）
- ✅ MoE 专家负载不均衡：`load_balance_factor + skew` 双参数（见 comm_model.md §5.2）
- ✅ FlashAttention 真实访存（O(B·H·S·d) 而非 O(B·H·S²)）
- ✅ MLA 注意力机制：低秩压缩 + RoPE 解耦
- ✅ 反向计算 FLOPs / Memory：独立公式（op_model.md §4）
- ✅ 1F1B 激活峰值仅 pp 个 microbatch，非全部
- ✅ FP32 master weight：显存独立计入
- ✅ Sequence Parallelism / Context Parallelism
- ✅ DualPipe / Zero-Bubble PP 调度
- ✅ NIC 共享与并发通信竞争
- ✅ 通信-计算重叠按事件类型动态判定，非全局常数
- ✅ 输出 P50 / P95 区间，不只单点估计

## 2. 仍简化的部分
- ⚠️ 不做周期精确仿真：分析模型粒度到 kernel 级，不到 SM cycle 级
- ⚠️ 不建模 cache miss、TLB miss 等微架构细节，由 calibration 隐式吸收
- ⚠️ 不显式模拟 GPU 内 CUDA Graph 优化，但提供 launch_overhead 调小开关
- ⚠️ Dataloader / checkpoint I/O：用固定 host_overhead 概括，不深入文件系统建模
- ⚠️ 网络拥塞：用 NIC 共享 + 并发组数粗略表达；不模拟 fat-tree 路径冲突或自适应路由
- ⚠️ 失败注入 / 断点续训：暂不建模

## 3. 限制与适用边界
- 适用 **训练态稳态吞吐评估**，不评估冷启动 / 编译时间
- 适用 **同构集群**，异构集群（如 H100+H200 混跑）暂不支持
- 适用 **静态并行策略**，不评估动态切分（如 Megatron 自适应 batching）
- 推理场景 (KV cache, prefill/decode, speculative decoding) 不在当前模块范围

## 4. 误差预期（v0.3）
| 模式 | 典型误差范围 |
|---|---|
| 纯解析公式（无任何外部数据） | ±25% |
| **builtin 基准库（无需 trace，开箱即用）** | **±12-15%** |
| builtin + 同硬件 trace 校准 | ±8-10% |
| builtin + 同 model+cluster trace 校准 | ±5% |

误差通过 `confidence` 标签显式传递给用户，禁止 low-confidence 结果用于硬性决策。

## 5. v0.3 新增已建模项（gaps_v0.3 已合入）
- ✅ DSA（DeepSeek Sparse Attention）
- ✅ Sliding window / chunked attention / iRoPE
- ✅ MoE capacity factor + token drop
- ✅ FP8 scaling overhead
- ✅ Vocabulary parallelism
- ✅ TP 反向 grad-W AllReduce
- ✅ PP send/recv 双缓冲显存
- ✅ PP stage 计算不均衡均衡器
- ✅ 内存碎片化系数
- ✅ 千卡级 straggler tax
- ✅ HBM 带宽争抢
- ✅ Aux-free balancing 默认值
- ✅ NCCL 2.24 风格动态算法选择
- ✅ Self-sufficient 模式（无需用户 trace）
