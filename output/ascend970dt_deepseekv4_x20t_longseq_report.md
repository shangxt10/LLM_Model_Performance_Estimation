# Ascend_970DT_8192 DeepSeekV4/X-20T 长序列训练仿真报告

集群：`Ascend_970DT_8192`；序列长度：4K / 16K / 32K / 128K；固定 token_budget=67,108,864；单 die HBM=14.4 TB/s、288 GB。

说明：
- 本报告采用固定 token_budget 口径，长序列下 auto_pick 会相应调整每步 batch/并行策略。
- 覆盖 BF16 与 Paper 两条路径；Paper 路径使用 `paper_amp_dtype=fp4`。
- KV cache 为 MQA/CSA-HCA 的 K/V cache 等价估算；训练显存主要由 activation/recompute 状态决定，所以同时给出 attention/KV 状态节省上界。

## 图表

![ascend970dt_longseq_bf16_iter](ascend970dt_longseq_bf16_iter.png)

![ascend970dt_longseq_bf16_mfu](ascend970dt_longseq_bf16_mfu.png)

![ascend970dt_longseq_bf16_memory](ascend970dt_longseq_bf16_memory.png)

![ascend970dt_longseq_paper_iter](ascend970dt_longseq_paper_iter.png)

![ascend970dt_longseq_paper_mfu](ascend970dt_longseq_paper_mfu.png)

![ascend970dt_longseq_paper_memory](ascend970dt_longseq_paper_memory.png)

![ascend970dt_longseq_kv_mirror](ascend970dt_longseq_kv_mirror.png)

## 128K 长序列总览

| 精度 | 模型 | iter ms | MFU BF16 | native MFU | MBU | 显存 GB | 状态 | 计算占比 | 通信占比 | 策略 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| BF16 | DeepSeekV4-Pro-BF16 | 378285.8 | 12.61% | 12.61% | 3.44% | 67.8 | 安全 | 13.8% | 86.2% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=bf16, nmb=32 |
| BF16 | DeepSeekV4-X-20T-v1-BF16（基准模型） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 424.6 GB > 288.0 GB capacity |
| BF16 | DeepSeekV4-X-20T-v2-BF16（超稀疏） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 423.0 GB > 288.0 GB capacity |
| BF16 | DeepSeekV4-X-20T-v3-BF16（高激活） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 423.2 GB > 288.0 GB capacity |
| BF16 | DeepSeekV4-X-20T-v4-BF16（Engram） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 425.7 GB > 288.0 GB capacity |
| BF16 | DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 424.6 GB > 288.0 GB capacity |
| BF16 | DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | - | - | - | - | - | 不可行 | - | - | Strategy invalid:   OOM: 424.6 GB > 288.0 GB capacity |
| Paper | DeepSeekV4-Pro-Paper | 104802.8 | 45.51% | 11.38% | 8.65% | 32.4 | 安全 | 29.6% | 70.4% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| Paper | DeepSeekV4-X-20T-v1-Paper（基准模型） | 457347.9 | 7.06% | 1.76% | 1.23% | 111.4 | 安全 | 12.5% | 87.5% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |
| Paper | DeepSeekV4-X-20T-v2-Paper（超稀疏） | 405037.8 | 6.65% | 1.66% | 1.32% | 111.0 | 安全 | 11.1% | 88.9% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |
| Paper | DeepSeekV4-X-20T-v3-Paper（高激活） | 2053063.4 | 4.89% | 1.22% | 0.96% | 111.1 | 安全 | 11.1% | 88.9% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |
| Paper | DeepSeekV4-X-20T-v4-Paper（Engram） | 457347.9 | 7.06% | 1.76% | 1.23% | 111.7 | 安全 | 12.5% | 87.5% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |
| Paper | DeepSeekV4-X-20T-v5-Paper（KV Mirror 15%） | 456656.8 | 7.03% | 1.76% | 1.23% | 111.4 | 安全 | 12.4% | 87.6% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |
| Paper | DeepSeekV4-X-20T-v6-Paper（KV Mirror 25%） | 456242.4 | 7.01% | 1.75% | 1.23% | 111.4 | 安全 | 12.4% | 87.6% | TP=1, PP=8, EP=32, DP=32, CP/SP=32/32, attn_tp=1, moe_tp=1, moe_ep=32, zero=1, recompute=sublayer, amp=fp4, nmb=4 |

## KV Mirror / Engram 长序列内存分析

| 精度 | seq_len | 模型 | Engram 单 die 显存 | KV Mirror 复用 | KV cache 基线估算 | KV cache 节省估算 | attention/KV 状态节省上界 |
|---|---:|---|---:|---:|---:|---:|---:|
| BF16 | 4K | DeepSeekV4-X-20T-v4-BF16（Engram） | 0.98 GB | 0.0% | 0.369 GB | 0.000 GB | 0.00 GB |
| BF16 | 4K | DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 0.00 GB | 15.6% | 0.369 GB | 0.058 GB | 3.11 GB |
| BF16 | 4K | DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 0.00 GB | 25.0% | 0.369 GB | 0.092 GB | 4.98 GB |
| Paper | 4K | DeepSeekV4-X-20T-v4-Paper（Engram） | 0.24 GB | 0.0% | 0.092 GB | 0.000 GB | 0.00 GB |
| Paper | 4K | DeepSeekV4-X-20T-v5-Paper（KV Mirror 15%） | 0.00 GB | 15.6% | 0.092 GB | 0.014 GB | 3.11 GB |
| Paper | 4K | DeepSeekV4-X-20T-v6-Paper（KV Mirror 25%） | 0.00 GB | 25.0% | 0.092 GB | 0.023 GB | 4.98 GB |
| BF16 | 16K | DeepSeekV4-X-20T-v4-BF16（Engram） | 0.98 GB | 0.0% | 1.476 GB | 0.000 GB | 0.00 GB |
| BF16 | 16K | DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 0.00 GB | 15.6% | 1.476 GB | 0.231 GB | 3.11 GB |
| BF16 | 16K | DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 0.00 GB | 25.0% | 1.476 GB | 0.369 GB | 4.98 GB |
| Paper | 16K | DeepSeekV4-X-20T-v4-Paper（Engram） | 0.24 GB | 0.0% | 0.369 GB | 0.000 GB | 0.00 GB |
| Paper | 16K | DeepSeekV4-X-20T-v5-Paper（KV Mirror 15%） | 0.00 GB | 15.6% | 0.369 GB | 0.058 GB | 3.11 GB |
| Paper | 16K | DeepSeekV4-X-20T-v6-Paper（KV Mirror 25%） | 0.00 GB | 25.0% | 0.369 GB | 0.092 GB | 4.98 GB |
| BF16 | 32K | DeepSeekV4-X-20T-v4-BF16（Engram） | 0.98 GB | 0.0% | 0.738 GB | 0.000 GB | 0.00 GB |
| BF16 | 32K | DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 0.00 GB | 15.6% | 0.738 GB | 0.115 GB | 0.15 GB |
| BF16 | 32K | DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 0.00 GB | 25.0% | 0.738 GB | 0.185 GB | 0.25 GB |
| Paper | 32K | DeepSeekV4-X-20T-v4-Paper（Engram） | 0.24 GB | 0.0% | 0.654 GB | 0.000 GB | 0.00 GB |
| Paper | 32K | DeepSeekV4-X-20T-v5-Paper（KV Mirror 15%） | 0.00 GB | 15.6% | 0.654 GB | 0.102 GB | 0.42 GB |
| Paper | 32K | DeepSeekV4-X-20T-v6-Paper（KV Mirror 25%） | 0.00 GB | 25.0% | 0.654 GB | 0.164 GB | 0.68 GB |
| BF16 | 128K | DeepSeekV4-X-20T-v4-BF16（Engram） | 0.00 GB | 0.0% | 0.000 GB | 0.000 GB | 0.00 GB |
| BF16 | 128K | DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 0.00 GB | 15.6% | 0.000 GB | 0.000 GB | 0.00 GB |
| BF16 | 128K | DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 0.00 GB | 25.0% | 0.000 GB | 0.000 GB | 0.00 GB |
| Paper | 128K | DeepSeekV4-X-20T-v4-Paper（Engram） | 0.24 GB | 0.0% | 1.745 GB | 0.000 GB | 0.00 GB |
| Paper | 128K | DeepSeekV4-X-20T-v5-Paper（KV Mirror 15%） | 0.00 GB | 15.6% | 1.745 GB | 0.273 GB | 0.28 GB |
| Paper | 128K | DeepSeekV4-X-20T-v6-Paper（KV Mirror 25%） | 0.00 GB | 25.0% | 1.745 GB | 0.436 GB | 0.45 GB |

## 结论

- 4K 到 128K 的 sweep 可以观察 attention/KV 相关压力是否从 MoE 通信中浮现出来。
- 如果 v5/v6 在 128K 仍只带来很小收益，说明当前瓶颈仍主要在 MoE/EP/A2A 通信，而不是 KV 或 indexer 侧。
- v4 的 Engram 主要表现为单 die 持久显存增加；由于按稀疏表建模且不参与稠密 optimizer 扫描，长序列下 iter_time 仍应接近 v1。
- 芯片设计上，若长序列下 MBU/HBM contention 明显上升，应优先增加 HBM 带宽和容量；若通信占比仍高，优先增强互联、A2A offload 和跨 superpod 带宽；只有计算占比显著上升时，继续增加 Cube/FP4/FP8 峰值才会直接提高 MFU。

CSV: `output/ascend970dt_deepseekv4_x20t_longseq_simulation.csv`
