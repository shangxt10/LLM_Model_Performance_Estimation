# FSDP-no-PP（pp=1）仿真原理优化空间评估

> **范围**：`pp=1` 的纯 FSDP / ZeRO（+ TP / EP / HSDP，可能带 grad accumulation）训练。
> **目的**：系统记录该场景下 simulator 物理建模的差距与改进路线。**本文只评估、给路线，
> 不改 simulator 代码**（落地留后续单独任务）。
> 相关原理见 [`../modeling/simulator.md`](../modeling/simulator.md) §1（v2 DAG 架构）/ §2–§3（显存）。

---

## 0. 范围界定：为什么 pp=1 是独立场景

pp=1 是该工具的高频场景（DeepSeek 类纯 EP+FSDP、大 DP 训练）。它与 pp>1 的关键差异：

- **无 PP bubble**：outer 流水公式（ramp/steady/cooldown）整个失效，
  `outer_iter_time` 在 `pp==1` 直接退化（[outer_schedule.py:226](../../llmperf/core/outer_schedule.py)）。
- **outer 退化为 `iter = single_mb_time × nmb`**（[outer_schedule.py:396](../../llmperf/core/outer_schedule.py)，
  `nmb = num_microbatches × grad_accum_steps`）——每个 microbatch 当**完全相同的串行重复**。
- **inner single-stage DAG 即全部**：iter_time / MFU 的保真度 100% 由 inner 单 mb DAG +
  「× nmb」决定，没有 outer 公式兜底。
- **通信几乎全是 FSDP 的 AG / RS**（DeepSeek 类再加 EP all-to-all），无 PP p2p。

> **核心结论**：pp=1 下，**通信暴露与 overlap 的保真度直接决定 iter_time / MFU 准确性**。
> v2 的 overlap 是多 stream 涌现（§1.3），其乐观点（comm 无 NIC fair-share、prefetch
> channel 不互斥）在此场景被放大——这是优化空间的最高优先级所在。

---

## A. 通信 / overlap 保真度（最高优先级）

### A1. comm 无 NIC fair-share

- **现状**：v2 `run_dag` 里 comm 节点不占独占 stream、彼此可并发，但**不瓜分 NIC 带宽**——
  多个 collective 同时活跃时各自拿满 nominal 带宽（[simulator_dag.py:70](../../llmperf/core/simulator_dag.py) 注释明示）。
- **物理差距**：真实 NIC（每 rank 有限根线 / 有限注入带宽）下，N 个并发 collective 总带宽受限，
  彼此 stretch。simulator 当成「无限并发」。
- **影响**：**系统性低估暴露通信、高估 overlap** → iter_time 偏短、MFU 偏高。pp=1 + 大 DP 下
  每 iter 一轮全局 AG/RS，并发度高，偏差最大。
- **改进建议**：把 comm 纳入 Phase F fair-share 资源池（类比 HBM contention），让 NIC /
  tier_link 成为 max-min 瓜分对象（`run_dag_with_contention` 已有 HBM 的框架，
  [simulator_dag.py:1442](../../llmperf/core/simulator_dag.py)；`_build_shared_demand`
  [:1238](../../llmperf/core/simulator_dag.py) 已含 tier_link demand，缺真正 stretch）。
- **代码位置**：`simulator_dag.py` `run_dag` / `_earliest_stream_avail`（:870）/
  `run_dag_with_contention`（:1442）/ `resource_pool.py`。

### A2. prefetch channel 与 inline comm 互不互斥（P0）

- **现状**：ZeRO-3 AG prefetch 走 `comm_prefetch` channel，inline collective（a2a / AR / RS）
  走 `comm`，**两 channel 完全不互斥**（[simulator_dag.py:929/990/1031/1047](../../llmperf/core/simulator_dag.py)）。
- **物理差距**：PyTorch FSDP `limit_all_gathers=True` 正是限制 prefetch AG 与暴露通信抢同一
  NIC；simulator 把它们当成两条独立无限带宽通道。
- **影响**：**高估 AG overlap、低估暴露通信**。pp=1 FSDP 每层 fwd 都要 AG 权重，prefetch
  与当前层 inline 通信高度并发 → 此假设直接抬高 MFU。
- **改进建议**：两 channel 共享一个 NIC 带宽池（与 A1 同一池），或显式建模
  `limit_all_gathers` 的并发上限（部分互斥）。
- **代码位置**：`_earliest_stream_avail` / `_advance_stream_avail` 的 `comm_prefetch` 分支
  （[simulator_dag.py:882–990](../../llmperf/core/simulator_dag.py)）。

### A3. AG 并发 cap=2 硬编码

- **现状**：ZeRO-3 `_MAX_CONCURRENT_AG_WEIGHTS` 硬编码（PRE=2 / POST=1，
  [compute_graph_v2.py:275–291](../../llmperf/core/compute_graph_v2.py)，用于 :482 的 pending AG gate）。
- **物理差距**：真实 in-flight AG 层数由 compute/comm 比 + 显存预算动态决定，不是常数 2。
- **影响**：cap 偏小 → 低估 prefetch overlap（iter 偏长）；偏大 → 高估（iter 偏短）+ 低估
  PARAM_FULL 显存峰值。
- **改进建议**：cap 随 (per-layer compute 时长 / AG 时长) 与剩余 HBM 预算自适应；与 A2 的
  channel 竞争模型协同。
- **代码位置**：[compute_graph_v2.py:275–291, :482](../../llmperf/core/compute_graph_v2.py)。

### A4. ~~v1 hide-ratio 启发式~~（已弃用，Phase 1 起不可达）

> ✅ **Phase 1（2026-05）已解决前提**：CLI 不再默认 v1（默认 `v2_latest`，`simulator_version:"v1"`
> 报错），FSDP-no-PP 唯一路径就是 v2。本条记录的 v1 系数模型已弃用、Phase 2 物理删，仅作历史参考。

- ~~**现状**：v1 用 `_zero3_ag_overlap_cap` / `_zero3_rs_overlap_cap`
  （`simulator.py:233–234`），由 `prefetch_depth` 推导：pp=1（single-mb）→ `prefetch_depth = 1.0`，
  `zero3_eff_budget = compute_budget × 1.0`，`cap = min(0.85 ceiling, eff_budget/comm_nominal)`~~。
- ~~**物理差距**：纯系数近似，重叠程度被 ceiling 0.85 与 compute_budget 比值粗略钳制~~。
- **现状**：FSDP-no-PP 的 overlap 由 v2 多 stream 调度涌现（不再有系数 cap）；A1–A3 是其精度改进方向。

---

## B. FSDP 粒度：per-layer vs per-FlatParameter / bucket

- **现状**：ZeRO-3 AG / RS 按 **per-layer** 注入（`_inject_zero3_layer_comm`,
  [parallel_mapper.py:271](../../llmperf/core/parallel_mapper.py)）；DP grad AR / RS 用
  `bucket_count = per_rank_iter_bytes / 25MB`（[parallel_mapper.py:434–440](../../llmperf/core/parallel_mapper.py)）建模 bucketing。
- **物理差距**：真实 FSDP 按 **FlatParameter / communication bucket** 流水，粒度比 layer 更细，
  AG/RS 与 compute 的重叠更平滑、PARAM_FULL 峰值更低（按 bucket 而非整层 reshard）。
- **影响**：layer 粒度让 overlap 呈「阶梯」而非平滑，PARAM_FULL 显存峰值偏高（整层 vs 单 bucket）。
- **改进建议**：per-bucket AG/RS 节点流水（simulator.md §3.9 已把 per-bucket grad RS 列为 Phase G+）。
- **代码位置**：[parallel_mapper.py:271, :434–440](../../llmperf/core/parallel_mapper.py)；
  显存侧 simulator.md §3.3（reshard_after_forward）。

---

## C. 梯度累积（pp=1 + nmb>1）的 no_sync 行为（P0，选项外发现）

- **现状**：`iter = single_mb_time × nmb`（[outer_schedule.py:396–422](../../llmperf/core/outer_schedule.py)），
  每个 microbatch **完全相同地串行重复**——包括每个 mb 都做一遍 grad ReduceScatter。
- **物理差距**：FSDP grad accumulation 中间 microbatch 用 `no_sync()`（**不做 grad RS**，
  grad 本地累加），**仅最后一个 mb 做 RS**；而权重 AG 每个 mb 的 fwd 都要重做。
  即：AG 该 ×nmb，RS 不该 ×nmb。
- **影响**：当前对中间 mb 的 grad RS **系统性多算 (nmb−1) 次**。pp=1 下 grad accum 是放大有效
  batch 的主要手段，nmb 常较大（4 / 8 / 16）→ 通信量高估显著、iter 偏长。
- **改进建议**：pp=1 outer scale 区分 AG（× nmb）与 RS（× 1，仅末 mb）；或在 single-mb DAG
  外层显式建模「nmb−1 个 no_sync mb + 1 个 sync mb」。
- **代码位置**：[outer_schedule.py:396–422](../../llmperf/core/outer_schedule.py)（pp=1 scale 分支）。

---

## D. 显存峰值时序

- **现状**：grad RS 在 bwd 中的流式触发已部分建模（BBBB 修了 `dp_shard_factor` 的 GRAD_SHARD
  size，simulator.md §2 BBBB 注；EEE/FFF/HHHH 已大幅改进 lifecycle）；PARAM_FULL reshard
  时机按 per-layer（simulator.md §3.3）。
- **物理差距**：GRAD_FULL→GRAD_SHARD、PARAM_FULL 的峰值**时间线**仍偏粗（layer 粒度，见 B）；
  per-bucket 会改变峰值形状。
- **影响**：显存峰值估计的「时刻」不够精确，但量级已较准（simulator.md §3.7 端到端验证 peak
  与 memory_model 同量级）。**相对成熟，优先级中**。
- **改进建议**：与 B（bucket 粒度）一起做；单独价值有限。
- **代码位置**：`simulator_dag.py` `_instantiate_output`（:447）/ `_on_op_deactivate`（:714）；
  simulator.md §2.x / §3.3。

---

## E. 系统级修正与 v1 / v2 一致性

### E1. straggler tax 是否对 FSDP-no-PP 校准过

- **现状**：`tax = 0.03 + log10(n_gpus) × 0.015`（simulator.md §1.5；v2 在 outer entry 统一加，
  `_apply_straggler_tax_v2` [outer_schedule.py:329](../../llmperf/core/outer_schedule.py)）。
- **物理差距**：该公式的标定背景偏 PP 场景；FSDP-no-PP 的同步特性不同（每 iter 一次全局 AG/RS
  barrier，慢卡传播方式与 PP 流水不同）。
- **影响**：大 DP（8192 rank）下 tax ≈ 9%，直接乘到 iter——若标定口径不符，是固定偏置。
- **改进建议**：用 FSDP-no-PP 实测重标定 base/scale，或区分 PP / FSDP 两套系数。
- **代码位置**：[outer_schedule.py:329](../../llmperf/core/outer_schedule.py)；simulator.md §1.5。

### E2. HBM 带宽争抢默认关闭

- **现状**：`V2RunOptions.enable_hbm_contention` 默认 **False**（[simulator_dag.py:1078](../../llmperf/core/simulator_dag.py)）。
- **物理差距**：ZeRO-3 AG 写 full weight（PARAM_FULL）与 compute 读 HBM 的带宽争抢被忽略。
- **影响**：pp=1 FSDP 每层 AG 都搬大权重过 HBM，与 compute 争抢明显 → 默认关时计算偏快。
- **改进建议**：FSDP-no-PP 评测默认开 `enable_hbm_contention=True`（已有 Phase F 路径，
  [simulator_dag.py:1442](../../llmperf/core/simulator_dag.py)）；校准 stretch 系数。
- **代码位置**：[simulator_dag.py:1073–1130, :1442](../../llmperf/core/simulator_dag.py)；simulator.md §1.4。

### E3. ~~v1 vs v2 不一致风险~~（✅ Phase 1 已解决）

> ✅ **Phase 1（2026-05）已消除此风险**：CLI 与 dashboard 默认都走 `v2_latest`，
> `simulator_version:"v1"` 报错 → 不再存在「CLI 看到 v1 数字、dashboard 看到 v2 数字」的分裂。

- ~~**现状**：CLI 默认 v1 / dashboard 默认 v2_latest，两者 FSDP overlap 机制完全不同~~ → 已统一为 v2。
- **现状**：CLI 与 dashboard 同源走 v2（dashboard 经 `dashboards/_runtime.py` 额外注入
  contention / lifecycle 默认，是已知的可配置差异点，非仿真器版本差异）。
- **代码位置**：[cli/run.py:94–156](../../llmperf/cli/run.py)；`dashboards/_runtime.py`；
  simulator.md §0 / §1.6。

---

## F. 精度 / 搜索 / MoE 等其他方向

### F1. 低精度通信量（FP8 / BF16）

- **现状**：`comm_model` 以 `bytes_per_rank` 为入参（[comm_model.py:501+](../../llmperf/models/comm_model.py)），
  本身 dtype-agnostic；通信量由 caller（`parallel_mapper`）算。
- **待核实**：caller 是否对 FP8 grad（DeepSeek FP8 训练）AG/RS 用减半的 bytes，还是统一按 BF16/FP32。
- **影响**：若未区分，FP8 训练的通信量被高估 ~2×。
- **改进建议**：核实 `parallel_mapper` 通信 bytes 是否随 grad / param comm dtype 缩放。
- **代码位置**：`parallel_mapper.py` 通信注入处（:271 / :434+）传给 `comm_model` 的 bytes。

### F2. autopick 对 FSDP 维度的覆盖

- **现状**：autopick 枚举 zero_stage / offload / hsdp_group_size 等（`configs/autopick_candidates.py`）。
- **明确不进 autopick**：`backward_prefetch`（BACKWARD_PRE/POST）是 memory-time lever，
  **不进** cartesian sweep（simulator.md §3.4：PRE 永远 MFU ≥ POST，sweep 无意义；
  避免 D4「dangling autopick dim」反模式）。
- **改进建议**：确认 FSDP 关键维度（zero_stage / offload / hsdp_group_size / mbs）均在 sweep；
  `backward_prefetch` 保持 run-config 手设。
- **代码位置**：[configs/autopick_candidates.py](../../llmperf/configs/autopick_candidates.py)；simulator.md §3.4。

### F3. MoE EP all-to-all 与 FSDP AG/RS 的网络竞争

- **现状**：pp=1 DeepSeek 类的大头通信是 EP all-to-all + FSDP AG/RS，二者都走 NIC。
- **物理差距**：与 A1 同源——a2a 与 AG/RS 并发时不瓜分 NIC 带宽。
- **影响**：DeepSeek 类大 EP 模型在 pp=1 下通信暴露被低估最严重。
- **改进建议**：A1 的 NIC fair-share 落地后，a2a / AG / RS 自然进同一池竞争。
- **代码位置**：与 A1 同（`simulator_dag.py` comm 调度）；a2a 注入在 `parallel_mapper`。

### F4. 校准支撑

- **现状**：v2 DAG 校准见 [`../calibration/calibration_2026Q2.md`](../calibration/calibration_2026Q2.md)；
  golden 15 个 smoke（多为 pp>1 / DSV3 paper）。
- **差距**：FSDP-no-PP（pp=1 z=3 大 DP）的 golden / calibration 覆盖与 confidence 标定。
- **改进建议**：补 pp=1 z=3 的 golden case + 公开 MFU 对照。

---

## 优先级建议

| 优先级 | 方向 | 理由 |
|---|---|---|
| **P0** | A2（prefetch channel 竞争）、A1（comm fair-share）、C（grad accum no_sync） | 直接决定 FSDP 通信暴露的准确性，pp=1 下影响最大 |
| **P1** | B（bucket 粒度）、E2（HBM 争抢默认开）、A3（cap 自适应）、E3（v1/v2 一致性校准） | 二阶精度 + 路径一致性 |
| **P2** | D（峰值时序细化）、E1（straggler 校准）、F 系列 | 相对成熟或局部 |

---

## 评估验证方法

1. **v1 ↔ v2 交叉对比**：用 `DSV3-Paper × {NV_H800_IB_2048, Ascend_950DT_8192}` 的 pp=1 z=3 配置，
   对比 v1 / v2 的 iter_time、MFU、通信占比，定位 overlap 高估幅度（A1/A2/E3）。
   - CLI：`llmperf run -c <cfg> --simulator-version v1` vs `--simulator-version v2_latest`。
2. **HBM contention on/off**：v2 加 `--v2-enable-hbm-contention` 对比，量化 E2 影响。
3. **grad accum 敏感性**：固定 global batch，扫 nmb ∈ {1, 4, 8}，看 iter 是否随 nmb 线性
   （当前会因 C 的多算 RS 而超线性）。
4. **与 baseline 对照**：与 [`../calibration/calibration_2026Q2.md`](../calibration/calibration_2026Q2.md)
   及公开 MFU 数据（DSV3 paper FP8 ~33–34%）对照，确认偏差方向与量级。

---

## 不在本文范围

- 不修改任何 `llmperf/` 仿真代码（A–F 仅评估与路线）。
- 不重写已准确的建模文档（op_model / comm_model / parallel_strategy）。
- 具体落地（fair-share / no_sync / bucket 流水）留后续单独任务。
