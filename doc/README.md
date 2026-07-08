# 文档目录

大模型训练性能建模与仿真系统的完整文档。 跟代码 (`llmperf/`) 一一对应,
作为 source-of-truth 解释每个模块的物理建模 / 算法 / 决策。

**RR 修 (2026-05-27)**: 原 `design/` + `doc/` 合并到 `doc/`, 按主题分 6 个
子目录。 顶层只留**入门 / 命名约定 / 索引**, 其余设计文档进子目录。

---

## 📖 入门

- **[仿真原理.md](仿真原理.md)** — **中文 user-facing 入门**: 从单算子 roofline →
  通信 collective → 计算图组装 → PP/通信注入 → 多 stream 调度 → metrics →
  autopick sweep 的完整数据流, 一篇读完就懂 simulator 怎么算出 MFU/iter 数字
- **[notice.md](notice.md)** — 跨文档/代码/dashboard 必须遵守的命名约定
  (e.g. `attn_dp` / `moe_dp` 不准裸用 `dp`, ZeRO stage shard 公式口径等)

---

## 阅读顺序 (设计文档)

### 第一部分: 概览 (`overview/`)
1. **[overview/overview.md](overview/overview.md)** — 项目目标
2. **[overview/architecture.md](overview/architecture.md)** — 系统架构
3. **[overview/workflow.md](overview/workflow.md)** — 工作流程
4. **[overview/structure.md](overview/structure.md)** — 代码目录结构
5. **[overview/assumptions.md](overview/assumptions.md)** — 已建模与未建模的边界

### 第二部分: 配置 schema (`configs/`)
6. **[configs/model_configs.md](configs/model_configs.md)** — 模型配置 (含 MLA / MoE / MTP)
7. **[configs/cluster_configs.md](configs/cluster_configs.md)** — 集群配置 (NVLink / 灵衢 / IB)
8. **[configs/config_validation_report.md](configs/config_validation_report.md)** —
   历史配置溯源 (参考用, 新配置在 model_configs.md / cluster_configs.md 内带 confidence)

### 第三部分: 核心建模 (`modeling/`)
9. **[modeling/op_model.md](modeling/op_model.md)** — 算子建模
   (平滑 roofline + 反向 + MLA + FA 真实访存)
10. **[modeling/comm_model.md](modeling/comm_model.md)** — 通信建模
    (Ring/RHD/DBT/NVLS + DualPipe + a2a skew)
11. **[modeling/comm_placement.md](modeling/comm_placement.md)** — 通信 placement
    (EP a2a / TP / DP grad AR 的 tier 分配)
12. **[modeling/parallel_strategy.md](modeling/parallel_strategy.md)** — 并行策略
    (TP/SP/CP/PP/DP/EP + ZeRO + 拓扑搜索)
13. **[modeling/simulator.md](modeling/simulator.md)** — 仿真引擎:
    v2 DAG 事件驱动 (§1, inner/outer 两层调度, overlap 从多 stream 涌现, **唯一仿真路径**)
    + per-tensor MemoryObject lifecycle / FSDP 显存 (§2–§3)。

### 第四部分: 校准 / 指标 (`calibration/`)
14. **[calibration/metrics.md](calibration/metrics.md)** — MFU / HFU / MBU / 瓶颈分析
15. **[calibration/calibration.md](calibration/calibration.md)** —
    内置基准库 + 可选 trace 校准 (self-sufficient 模式)
16. **[calibration/calibration_2026Q2.md](calibration/calibration_2026Q2.md)** —
    v2 DAG simulator 校准实测 (2026 Q2)

### 第五部分: Dashboard / 可视化 (`dashboards/`)
17. **[dashboards/visualization.md](dashboards/visualization.md)** —
    全链路五轨时间线 + 拓扑分布
18. **[dashboards/module_dashboards.md](dashboards/module_dashboards.md)** —
    每个模块独立 web 调试页 (v0.3 新)

### 第六部分: 路线图 / Gaps (`roadmap/`)
19. **[roadmap/gaps_v0.3.md](roadmap/gaps_v0.3.md)** —
    第二轮精度审查发现的剩余漏洞清单 (v0.3 新)
20. **[roadmap/modeling_gaps_2026Q2.md](roadmap/modeling_gaps_2026Q2.md)** —
    2026 Q2 建模 gap 清单 (calibration sweep 发现的偏差点)
21. **[roadmap/next_steps.md](roadmap/next_steps.md)** — 实施路线图
22. **[roadmap/dag_v2_outer_loop.md](roadmap/dag_v2_outer_loop.md)** —
    DAG v2 outer loop 设计 (跨 microbatch 调度)
23. **[roadmap/fsdp_no_pp_gaps.md](roadmap/fsdp_no_pp_gaps.md)** —
    FSDP-no-PP (pp=1) 仿真原理优化空间评估 (通信/overlap 保真度 + grad accum no_sync)

---

## 快速导航

| 类别 | 子目录 | 关键文档 |
|---|---|---|
| **入门** | 顶层 | 仿真原理 / notice |
| **概览** | overview/ | overview / architecture / workflow / structure / assumptions |
| **配置** | configs/ | model_configs / cluster_configs |
| **建模** | modeling/ | op_model / comm_model / parallel_strategy / simulator |
| **校准** | calibration/ | calibration / metrics / calibration_2026Q2 |
| **可视化** | dashboards/ | visualization / module_dashboards |
| **路线图** | roadmap/ | gaps_v0.3 / modeling_gaps_2026Q2 / next_steps / fsdp_no_pp_gaps |

---

## 关键设计决策 (v0.3, 含 v0.2 全部)

### v0.3.1 新增
| 决策 | 文档 |
|---|---|
| **Chiplet / MCM 多 die 封装建模** (910C 双 910B die + 200 GB/s SerDes) | configs/cluster_configs §1, modeling/comm_model §1.1, modeling/parallel_strategy §5.2, roadmap/gaps_v0.3 §8a |
| 通信新增最内层 intra_package | modeling/comm_model §1 |
| 仿真单元从"卡"细化为"die" | configs/cluster_configs schema |

### v0.3 新增
| 决策 | 文档 |
|---|---|
| **Self-sufficient 模式** (无需用户 trace) | calibration/calibration |
| 内置基准库 + 自适应外推 | calibration/calibration |
| **每模块独立 web 调试页** | dashboards/module_dashboards |
| DSA (DeepSeek Sparse Attention) 独立建模 | modeling/op_model §3.3a, configs/model_configs §3.2 |
| Sliding window / chunked attention | modeling/op_model §3.3b |
| iRoPE (Llama 4) 层级 attention pattern | modeling/op_model §3.3b, configs/model_configs §3.5 |
| Capacity factor + token drop (MoE) | modeling/op_model §3.5 (隐含), modeling/comm_model §5.2 |
| FP8 scaling overhead 显式建模 | modeling/op_model §3.7 |
| Vocabulary parallelism + LM head | modeling/op_model §3.6, modeling/parallel_strategy §3.6 |
| Embedding lookup util (稀疏 gather) | modeling/op_model §3.6 |
| TP 反向 grad-W AllReduce 边 | modeling/op_model §4.1a |
| PP send/recv 双缓冲显存 | modeling/comm_model §6.5b, modeling/parallel_strategy §3.5b |
| PP stage 计算不均衡均衡器 | modeling/parallel_strategy §3.3 |
| 内存碎片化系数 | modeling/parallel_strategy §3.5c |
| 千卡级 straggler tax | modeling/simulator §1.5 |
| HBM 带宽争抢 | modeling/simulator §1.4 |
| NCCL 2.24 风格动态算法选择 (无阈值表) | modeling/comm_model §4.5 |
| Aux-free balancing 默认值 (DeepSeek 风格) | modeling/comm_model §5.2 |
| 模型/集群配置 web 校对 (HF config.json) | configs/model_configs, configs/cluster_configs |
| GB200 NVL72 / B200 / H200 / Atlas 950 8192 | configs/cluster_configs |
| FA-3 与 FA-2 util 区分 | modeling/op_model §1.2 |

### v0.2 保留

| 决策 | 文档 |
|---|---|
| 平滑 roofline 替代 `max(t_flops, t_mem)` | modeling/op_model §1.1 |
| util 作为 (M, N, K, dtype, hw) 函数 | modeling/op_model §1.2 |
| MLA 注意力独立建模 (区别于 MHA/GQA) | modeling/op_model §3.3 |
| FlashAttention HBM 访存 O(B·H·S·d) | modeling/op_model §3.2 |
| 反向计算独立公式与 FA 反向重算 | modeling/op_model §4 |
| Ring AllReduce 公式 `(n-1)/n` 修正 | modeling/comm_model §4.1 |
| DualPipe / ZB-1P / ZB-2P 调度 | modeling/comm_model §6 |
| 通信-计算重叠按事件类型动态判定 | modeling/comm_model §7 / modeling/simulator §1.6 |
| SP / CP 显式建模 | modeling/parallel_strategy §2 |
| 1F1B 激活峰值 = pp 而非 num_microbatches | modeling/parallel_strategy §3.4 |
| FP32 master weights 显式计入显存 | modeling/parallel_strategy §3.2 |
| 拓扑感知策略搜索剪枝 | modeling/parallel_strategy §5 |
| 多 stream 事件驱动 + P50/P95 输出 | modeling/simulator §1, §4 |
| MFU / HFU / MBU 三利用率 | calibration/metrics §1 |
| MoE active vs total params 分离 | calibration/metrics §3.2 |
| Profiler trace 校准回路 | calibration/calibration |
| 全链路 confidence 传播 | calibration/metrics §5 |
