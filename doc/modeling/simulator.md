# 仿真引擎模块详细设计

## 0. 总览：v2 DAG 事件驱动仿真器

**v2 DAG 仿真器是 llmperf 唯一的仿真路径**（Phase 1 起，2026-05）：CLI 与 dashboard 默认都走
`v2_latest`（`DEFAULT_VERSION`，`llmperf/core/simulator_versions.py`）。早期的 v1 hide-ratio
解析模型（曾在 `core/simulator.py`，用静态系数近似通信-计算重叠）已于 **Phase 2 物理删除**；
显式 `simulator_version: "v1"` 直接报错（v1 已移出 `KNOWN_VERSIONS`，`resolve_version` 给清晰
迁移提示）。

**v2 核心思想**（`core/simulator_dag.py` + `core/outer_schedule.py`）：**事件驱动 DAG** 调度，
overlap 从**多 stream 并发涌现**——不乘任何 hide-ratio 系数。dashboard 经 `dashboards/_runtime.py`
额外注入 contention / lifecycle 默认，最接近物理。

| 维度 | v2 仿真器 |
|---|---|
| 调度模型 | 事件驱动 DAG，earliest-start + critical-path 优先 |
| overlap | 多 stream `stream_avail` 时间戳并发涌现（无静态 overlap 系数） |
| PP / microbatch | inner（单 stage 单 mb DAG）+ outer（闭式 1F1B/ZB/DualPipe）两层 |
| 显存 | 可选 per-tensor MemoryObject lifecycle |
| 资源争抢 | straggler tax + 可选 Phase F fair-share（HBM stretch；NIC 留后续） |

**本文结构**：

- **§1** v2 DAG 调度架构（inner/outer 两层、事件驱动主循环、多 stream、Phase F HBM 争抢、
  straggler tax 等系统级修正、关键路径/瓶颈识别）。
- **§2** per-tensor MemoryObject lifecycle（显存子系统）。
- **§3** FSDP 显存优化覆盖（对齐 PyTorch FSDP 真实物理）。

FSDP-no-PP 场景的精度差距评估见
[`../roadmap/fsdp_no_pp_gaps.md`](../roadmap/fsdp_no_pp_gaps.md)。

---

## 1. v2 DAG 仿真器架构（事件驱动 / inner-outer / stream 涌现 overlap）

v2 不靠任何静态重叠系数，而是**真正调度一张 DAG**，overlap 从多 stream 并发自然涌现。端到端入口
`outer_schedule.simulate_v2_pipelined`（`outer_schedule.py:355`），内部分 inner / outer 两层。

### 1.1 inner / outer 两层解耦

v2 不展开 `pp × nmb` 个 (stage, microbatch) 的完整 DAG（会炸图），而是：

1. **inner**：只 build **一个代表 stage 的单 microbatch DAG**（pp>1 取 middle stage
   `pp//2`，避开 stage 0 / last 的 embed / lm_head 不均衡，`outer_schedule.py:433`），
   事件驱动调度后抽出 5 个量（`InnerMetrics`，`outer_schedule.py:36`）：
   `t_fwd_stage` / `t_bwd_stage` / `t_w_stage` / `per_mb_step` / `t_pair_window`，
   由 `InnerMetrics.from_simulation`（`outer_schedule.py:53`）从 timeline 的 phase span 提取。
2. **outer**：把 5 个量代入**闭式流水公式**算整个 iter（`outer_iter_time`，
   `outer_schedule.py:202`），按 schedule 分支：`_iter_1f1b` / `_iter_zb_h1` /
   `_iter_dualpipe` / `_iter_dualpipe_v`（252 / 267 / 279 / 297）。每个公式 = ramp +
   steady + cooldown(+ v_bubble)；steady 段用 `_steady_per_mb`（181）含 cross-stage
   hide η（`_CROSS_STAGE_HIDE_ETA = 0.8`，178）让相邻 mb 的 comm 藏进 compute。

**pp=1 退化**（FSDP-no-PP 场景核心）：`outer_iter_time` 在 `pp==1` 直接退化
（`outer_schedule.py:226`），实际走 `simulate_v2_pipelined` 的 pp=1 分支
（`outer_schedule.py:396`）：跑一次 single-mb DAG，再 `iter = single_mb_time × nmb`
（`nmb = num_microbatches × grad_accum_steps`，386），把每个 microbatch 当成
**完全相同的串行重复**，flops / mem 同步 × nmb 让 metrics 拿到 cluster total。
（D25 修：早期 pp=1 直接返回 single-mb iter，没 × nmb，导致 6N MFU > 100%。）

> **FSDP-no-PP 的精度含义**：pp=1 下 outer 公式整个失效，iter 完全由 inner single-mb DAG
> 的保真度 +「× nmb 串行假设」决定。grad accumulation 的 `no_sync` 语义（中间 mb 不做 grad
> ReduceScatter）在此被忽略 → 见 [`../roadmap/fsdp_no_pp_gaps.md`](../roadmap/fsdp_no_pp_gaps.md) §C。

### 1.2 事件驱动主循环（run_dag）

`run_dag`（`simulator_dag.py:57`）是 inner 调度核心，`O(E log E)` 最小堆：

```
ready = MinHeap(entry_nodes, key=(earliest_start, -critical_path_remaining, seq))
while ready:
    nid = pop()                                  # 同 earliest 时 critical-path 长的先调
    t_data   = max(end of deps)                  # 数据就绪
    t_stream = earliest_stream_avail(node)       # 独占 stream 就绪（含 FA mutex）
    t_start  = max(t_data, t_stream, earliest)
    t_end    = t_start + node.duration           # nominal duration，不乘 hide-ratio
    advance_stream_avail(node, t_end)            # 推进该 node 占用的 stream
    for child in children: if deps all done: push(child)
iter_time = max(t_end)
```

关键点：
- **node.duration 是 nominal**（来自 `OpModel` / `CommModel`），调度**不乘任何重叠系数**。
- **critical-path 优先**（`_compute_critical_path`，186）：同 earliest-start 时，剩余关键
  路径长的节点先抢 stream，逼近 nsys scheduler 行为，减少 critical-path stretch。
- **overlap 是涌现的**：两个节点只要 deps 满足且占用**不同 stream**，时间窗自然交叠——
  不靠任何静态重叠系数表。

### 1.3 多 stream + FA mutex + comm channel

每个 (rank, StreamKind) 一条 `stream_avail` 时间戳（`simulator_dag.py:78`）。stream 种类：
`tensorcore` / `flash_attn` / `vector` / `comm` / `comm_prefetch` / `copy(h2d/d2h)` / `host_dispatch`。

- **FA mutex**：FlashAttention 同时占 `tensorcore + vector + flash_attn` 三条 stream
  （`_earliest_stream_avail` 877–907 / `_advance_stream_avail` 941–968），物理对应 FA kernel
  同时吃 cube + vector engine，期间该 rank 的 gemm / norm 不能并发。
- **comm 不 mutex**：comm 节点不占独占 stream、彼此可并发（NIC 多 stream），但**没有 NIC
  fair-share**——多个 collective 并发时各拿满 nominal 带宽，不瓜分（`simulator_dag.py:70`
  注释明示）。这是 v2 default 的「重叠上限基线」。
- **comm vs comm_prefetch 双 channel**：ZeRO-3 AG prefetch（`extras["prefetch"]`）走
  `comm_prefetch`，inline collective（a2a / AR / RS）走 `comm`，**两 channel 互不互斥**
  （929 / 990 / 1031 / 1047）→ prefetch AG 与暴露通信被当成可完全并发（对应 PyTorch
  `limit_all_gathers` 想限制的那条路径，simulator 未限）。

### 1.4 ResourceDemand + Phase F fair-share / HBM 带宽争抢

默认 `run_dag` 不建模共享资源争抢。打开 `V2RunOptions.enable_hbm_contention=True`
（`simulator_dag.py:1073`）走 `run_dag_with_contention`（1442）：

- 节点声明 **ResourceDemand**（`dag_types.py`），`_build_shared_demand`（1238）把 comm /
  compute 对 HBM / PCIe / tier_link 的 bytes 需求挂到资源池（`resource_pool.py`）。
- **时间步进 + max-min fair-share**：活跃节点在共享池上按 drain 时间瓜分带宽，节点 duration
  由 drain 决定（不再是固定 nominal）→ HBM 被 comm + compute 同时访时计算被 stretch。
- MVP 只 stretch **HBM**；**NIC fair-share 仍未实现**（留 tier_link pool）。

**HBM 带宽瓜分模型**：通信 kernel（NCCL send/recv buffer 走 HBM）与计算 kernel 同窗口活跃且都
访 HBM 时，带宽被瓜分，计算被拉长：

```
comm_hbm_share   = (comm_bytes / comm_duration) / peak_hbm_bw
hbm_bw_effective = peak_hbm_bw / (1 + comm_hbm_share)
# 用 hbm_bw_effective 重新估算同窗口 compute.duration
```

默认假设 comm 占用 HBM 带宽 5–15%、计算延长 5–15%，可通过 calibration 拟合。

### 1.5 系统级修正：straggler tax（千卡级）

inner iter 之上，outer entry 统一加 **straggler tax**：千卡级训练实测 iter time = max(per-step
time)，慢卡拖累全员。

```
straggler_tax(num_gpus) = base_tax + log10(num_gpus) * scale_factor
默认: base=0.03, scale=0.015
# 8 GPU = 4.5%, 1024 = 7.5%, 8192 = 9%, 15488 = 9.4%
```

作用于最终输出：`iter_time *= (1 + straggler_tax)`，仿真器报告里单列此项占比
（`_apply_straggler_tax_v2`，`outer_schedule.py:329`）。`enable_straggler_tax` 默认 True，
pp=1 / pp>1 都**只在 outer entry 加一次**（不在 inner `run_dag_with_contention` 避免 per-stage
重复；测试直调 inner 不受影响）。8192-GPU 集群 tax ≈ 8.87%，对应 `mfu.py` 的千卡级修正注释。

HBM 争抢见 §1.4。

### 1.6 v2 overlap 机制与已知乐观点

v2 的 overlap 不来自静态系数，而是多 stream `stream_avail` 时间窗自然交叠（§1.2–§1.3）：调度
真正 pop 一张 DAG，可调项是 **stream / mutex / channel 拓扑**（而非某个重叠系数）。

已知乐观点（可能高估 overlap）：

| 机制 | 现状 | 影响 |
|---|---|---|
| comm NIC fair-share | **未实现**：多 collective 并发各拿满 nominal 带宽，不瓜分 | 高估通信并发 |
| prefetch channel | `comm_prefetch` 与 `comm` 不互斥（`limit_all_gathers` 未建模） | 高估 AG/暴露通信重叠 |

这两点在 FSDP-no-PP（通信几乎全是 AG / RS）场景影响最大，详见
[`../roadmap/fsdp_no_pp_gaps.md`](../roadmap/fsdp_no_pp_gaps.md)。

### 1.7 关键路径与瓶颈识别

仿真结束后从 DAG 抽出关键路径与瓶颈分类（喂给 `SimulationResult.bottleneck_class` 与可视化）：

```
critical_path = longest path from src to sink in DAG (按 event.end - event.start 加权)
bottleneck_class = argmax_{c ∈ {compute, comm, bubble, memcpy, host}}
                       sum(duration of events on critical path with class c)
```

报告内容：关键路径上的事件序列、每类资源占比（可视化）、最瓶颈算子（贡献最大的单个 op）、
最瓶颈 GPU（busy_time 最长）。

---

## 2. MemoryObject lifecycle (EEE + FFF, 2026-05)

旧路径 (aggregate bytes): simulator 用 `occupied_bytes_delta += per_layer` 累加显存,
跟 PyTorch profiler 粒度不一致, fwd 阶段 op 间共享 tensor 时 over-count, 也无法物理建模
`limit_all_gathers` / `BACKWARD_PRE` / `offload_activations` 等"按需调度"机制。

EEE-1 ~ EEE-5 重构成 **per-tensor MemoryObject lifecycle**:

### 2.1 抽象 (EEE-1, `llmperf/core/memory_object.py`)

```python
class TensorType(Enum):
    PARAM_SHARD = "param_shard"   # ZeRO 切分后 persistent param
    PARAM_FULL  = "param_full"    # ZeRO-3 AG 拉回的 full layer weight
    GRAD_FULL   = "grad_full"     # bwd 累的 full grad (pre-RS)
    GRAD_SHARD  = "grad_shard"    # RS 后 shard grad
    OPTIM_STATE = "optim_state"   # Adam m/v + master FP32
    ACTIVATION  = "activation"    # fwd op output, bwd 消费
    COMM_BUFFER = "comm_buffer"   # collective 临时 buffer
    RECOMPUTE_TMP = "recompute_tmp"

class TensorOwner(Enum):
    GPU = "gpu"        # 在 HBM
    HOST = "host"      # 在 CPU pinned (offload)

class MemoryObject:
    obj_id: str
    tensor_type: TensorType
    size_bytes: float
    owner: TensorOwner
    ref_count: int
    ...
```

### 2.2 MemoryPool (EEE-1, `llmperf/core/resource_pool.py`)

`alloc / add_ref / release_ref / swap / force_free`, 跟 HBM/host capacity 配合:
- alloc 超容量 raise `MemoryAllocError`
- swap 改 owner GPU↔HOST (offload d2h / prefetch h2d)
- release_ref **ACTIVATION 持久化** (EEE-3 Phase 2): ref-1 不立即 free, 留 iter 末
  `force_cleanup_transient` (跟 PyTorch autograd graph 一致, 防 fwd 阶段 next-layer
  fwd 提前 free → d2h swap silent fail)
- FFF-A 加 phase-aware free: bwd 阶段 ACTIVATION + ref==0 + GPU → `force_free` 立即释放,
  解决 bwd 88 层累 2.9 TB 必然 OOM

### 2.3 Node inputs/outputs 声明 (EEE-2)

`ComputeNode / DagNode` 加 `inputs: tuple[str, ...]` + `outputs: tuple[str, ...]`,
每 op emit 时显式声明消费 / 产生的 MemoryObject obj_id (用 helper `act_name(L, suffix)` /
`param_name(L, comp)` / `grad_name(L, comp)`)。 bwd op IO 通过 `_bwd_io_from_fwd` 从 fwd
auto-derive (autograd graph 反向)。

### 2.4 Simulator hook (EEE-3, `simulator_dag.py:_on_op_activate / _on_op_deactivate`)

- `op.activate`: alloc outputs (新 ACTIVATION 在 GPU) + add_ref inputs (锁住防 free)
- `op.deactivate`: release_ref inputs (FFF-A: bwd 阶段额外 force_free ACTIVATION)
- 特殊 op_class: `d2h` swap GPU→HOST (release GPU bytes), `h2d` swap HOST→GPU,
  AG/RS in-place sync (inputs == outputs, 不 alloc 新 obj)
- alloc 失败 (`MemoryAllocError`) → push 到 `mem_blocked` heap, 等 op deactivate 触发
  `_release_mem_blocked()` retry; deadlock 防御: running 空 + ready 空 + mem_blocked
  非空 → `RuntimeError`

### 2.5 Offload backpressure dep chain (FFF-B2, `compute_graph_v2.py:_inject_offload_copy_nodes`)

加 `_MAX_INFLIGHT_OFFLOAD_LAYERS = 2` 配合 ZeRO-3 `_MAX_CONCURRENT_AG_WEIGHTS = 2`
(BBB-P2), 跟 PyTorch FSDP 真实 in-flight 层数一致:

- **fwd 侧**: `fwd_first_compute[L+2].deps += d2h_fwd[L]` —— 强制 scheduler 让 fwd L+2
  必须等 d2h L 完成 (= GPU 端 activation L 已 swap to host) 才能 alloc 新 activation,
  避免 critical-path heap 总挑 fwd 撞 OOM
- **bwd 侧**: `h2d_bwd[L].deps += bwd_last_compute[L+2]` —— prefetch h2d L 必须等 layer
  L+2 的 bwd 完成 (释放 act_(L+2) GPU buffer)

只在 `enable_memory_lifecycle=True` 时加 (FFF-B1 flag 透传链: `cli/run.py` cfg →
`V2RunOptions.enable_memory_lifecycle` → `simulator_dag.simulate_v2` /
`outer_schedule.simulate_v2_pipelined` → `build_v2_graph` → `convert_v1_graph_to_dag` →
`_inject_offload_copy_nodes`), 旧 aggregate-bytes 路径完全不受影响 (golden test +
calibration baseline 不变)。

### 2.6 host_offload_bytes + Host OOM 检测 (EEE-4)

`MemoryBreakdown.host_offload_bytes = pre_offload_act × (1 - offload_layers_eff /
layers_per_stage)` (offload_layers_eff=2)。 `validate_strategy` 比
`cluster.host_memory_per_gpu_bytes` (**2026-05-29 字段从 GPUSpec 移到 ClusterConfig**
— host 配比是集群级属性, 不是 die 算力规格; default 192 GB, B300=384 GB, 昇腾全系
统一 192 GB), 超 → memory_status="host_oom" + reject。 跟 HBM OOM 同等策略,
dashboard 也 banner 显示。

### 2.7 capacity sanity (FFF cap=2 + BBB-P1 协同)

超大 MoE 模型 (88 layer / 1024 expert, 10T param 量级) pp=1 + offload 跑通验证 (peak < 92 GB HBM):
- BBB-P1 让 PARAM_FULL[L+1] 在 fwd_last[L+1] 完时已 release
- 同时驻留: PARAM_FULL[L+2] (~14 GB) + activation[L+1] (~33 GB) + 新 alloc
  activation[L+2] (~33 GB) = ~80 GB < 92 GB ✓
- 边界 case (单层 > 40 GB / PARAM_FULL 巨大) 靠 EEE-3 yield 路径动态降速 (alloc 失败 →
  mem_blocked → 等其它 op deactivate → retry), 不死锁

### 2.8 未在范围 (Phase G+)

- PARAM_FULL offload (ZeRO-3 OFFLOAD): 现假设 PARAM_FULL 永驻 GPU
- multi-tensor activation page (whole-tensor 粒度)
- NUMA-aware host memory pool
- fwd 阶段 phase-aware free (现保持 EEE-3 Phase 2 行为)

---

## 3. FSDP 显存优化覆盖扩功能 (HHHH, 2026-05-29)

EEE/FFF 搭好了 lifecycle 抽象, 但跟 PyTorch FSDP 真实物理对比仍有 5 个缺口
(NCCL transient buffer / Optim state size / reshard 降级 / backward_prefetch
/ multi-mb inflight)。 HHHH-1~5 系列填补这 5 个缺口, 让 simulator 反映 PyTorch
FSDP `BackwardPrefetch.BACKWARD_PRE / POST` + `limit_all_gathers` +
`reshard_after_forward=True` + ZeRO-1 Adam/Muon optim state 等真实显存行为。

### 3.1 HHHH-1: NCCL collective transient buffer (`COMM_BUFFER`)

**问题**: AAAA 让 comm output size=0 (in-place alias) 防 double-count, 但漏算
NCCL ring AR / AG / RS / A2A 实际需要的临时工作空间。 8192-rank 大集群多
collective concurrent 时 buffer 累 ~100 MB-1 GB 漏算。

**修法** (`simulator_dag.py:_nccl_buffer_bytes` helper):
- ring AllReduce: 2 × chunk (double-buffer)
- AllGather / ReduceScatter / AllToAll: 1 × chunk
- chunk = wire_bytes / n_ranks; 1 MB floor (NCCL kernel min footprint)

`_on_op_activate` comm 分支 alloc `_nccl_buf__{node_id}` COMM_BUFFER obj;
`_on_op_deactivate` force_free。 lifecycle 跟 collective dur 一致。

### 3.2 HHHH-2: Optim state 精确 (Adam 3× fp32 / Muon 1× fp32)

**问题**: 之前 OPTIM_STATE 是 dead code (无 obj_id 匹配该 type), Adam 的
master + m + v 全漏算 (实际 12 bytes/param)。

**修法**:
- `compute_graph._emit_optimizer_step` 给每个 optim 节点 emit
  `outputs=("optim_state_adamw/muon",)` + `extras["optimizer"]`
- `_classify_tensor_type` 识别 `optim_state_*` / `optim_*` → OPTIM_STATE
- `_instantiate_output` OPTIM_STATE 分支: size = mul × P × 4 (Adam mul=3, Muon
  mul=1 — NS state-free 简化), 强制 dtype=fp32
- `local_params` 已被 caller 按 ZeRO/TP 切分, OPTIM_STATE 自然 / N 隐式正确

### 3.3 HHHH-3: reshard_after_forward 精确化 (PARAM_FULL ↔ PARAM_SHARD)

**问题**: ZeRO-3 AG output 之前归 PARAM_SHARD + AAAA aliasing size=0, ZeRO-3
单 die 持 full layer weight 的瞬态显存 (~14 GB × cap=2 = 28 GB peak) 完全没建模。

**修法**:
- `_classify_tensor_type` 加 `param_full_*` → PARAM_FULL (transient, 不在
  `_PERSISTENT_TYPES`)
- `parallel_mapper._inject_zero3_layer_comm` 改 AG output 为
  `param_full_layer_weights` (input 仍 `param_layer_weights` = PARAM_SHARD)
- AAAA aliasing 排除 `allgather` (AG 是真新 alloc, 不是 in-place); AR/RS/A2A 仍 alias
- `_on_op_deactivate` 加 hook: last layer compute (per phase) 时 force_free
  PARAM_FULL — 模拟 PyTorch FSDP `reshard_after_forward=True` 降级

### 3.4 HHHH-4: backward_prefetch (BACKWARD_PRE / POST) 显式建模

**问题**: PyTorch FSDP `BackwardPrefetch` enum 控制 bwd AG 时机; simulator
BBB-P2 cap=2 隐式实现 PRE, 但用户没法切 POST (memory-time trade-off)。

**修法**:
- `ParallelStrategy.backward_prefetch: str = "BACKWARD_PRE"` 字段
- `compute_graph_v2.convert_v1_graph_to_dag`: cap 按 strategy 决定:
  - PRE (默认): `_MAX_CONCURRENT_AG_WEIGHTS = 2` (current + 1 prefetch)
  - POST: `_MAX_CONCURRENT_AG_WEIGHTS = 1` (无 prefetch overlap, mem 峰低)

**注**: `backward_prefetch` 是 ParallelStrategy 字段 (run config 直接设),
**不**进 autopick cartesian sweep — 它是 memory-time lever 不是 perf-max 维度
(PRE 永远 MFU ≥ POST, autopick 选 max-MFU 必选 PRE, sweep 无意义)。 用户要省
PARAM_FULL 显存切 POST 时在 run config yaml 设 `strategy.backward_prefetch:
BACKWARD_POST`。 (避免 D4 "dangling autopick dim" 反模式。)

### 3.5 HHHH-5: multi-mb in-flight activation scale (quick fix)

**问题**: PP > 1 + 1F1B / dualpipe 真实 in-flight `pp/2` 个 mb 同时持 fwd
activation, simulator single-mb DAG 偏低 ~pp/2 倍。

**修法 (方案 A, quick fix)**:
- `V2RunOptions.inflight_scale: float = 1.0` 字段
- `_instantiate_output` ACTIVATION fwd 阶段 size × inflight_scale (bwd 不缩放)
- `cli/run.py` 按 strategy 算: `dualpipe/dualpipe_v/1f1b` → `max(1, pp/2)`;
  其它 → 1.0

方案 B (彻底重构 outer schedule build N 个 mb DAG 并行模拟) 留 Phase G+。

### 3.6 HHHH-followup: HBM lane tooltip 加 7 类分类

`_collect_gpu_bytes_by_prefix` 改用 `obj.tensor_type` 准确分类 (vs 老版 name
parsing 4 类), 显示完整 7 类 (act/grad_act/param_full/param_shard/grad/
optim_state/_nccl_buf__), 让 dashboard tooltip 看清 HHHH-1/2/3 新建模显存分布。

### 3.7 端到端验证 (LLL-3)

DSV3-Paper × 4 cluster (Atlas/H800/H200/B300) pp=1 z=3 recompute=full +
offload=True 全部跑通, peak GPU ~10 GB << HBM cap (3.5%-12.5% 利用率), iter_time
1.8-3.1s。 不再 false-positive OOM, 跟 memory_model.estimate (~3 GB) 同量级。

Peak breakdown (paper config):
- grad_act_* (transient bwd grad): 7.7 GB (77%)
- param_full_* (ZeRO-3 AG, BBB-P2 cap=2): 1.2 GB (12%)
- act_* (fwd-persist for bwd): 1.1 GB (11%)
- optim_state_* (Adam 3× fp32, dp=8192 切): 25 MB (0.2%)
- _nccl_buf__* (NCCL transient): 1 MB (<0.1%)

### 3.8 LLL-4: recompute pass inter-layer serial chain

PyTorch checkpoint 真实物理: layer K 的 recompute 在 layer K+1 的 bwd 完成后
才 fire (bwd 逆序 K+1 → K → K-1)。 `compute_graph._emit_recompute_real` 已有
inter-layer gate (recompute_K.first.explicit_deps += last_bwd_of_layer_{K+1}),
防多 layer recompute 全 t=0 ready 抢 vector stream。 LLL-4 测试验证 gate 仍工作
不被未来 refactor 破坏。

### 3.9 留 Phase G+ (大改, 不在 HHHH 范围)

- **HHHH-6**: CPU param offload (ZeRO-Infinity) — `parallel_mapper` emit
  param h2d/d2h, MemoryPool host_capacity 同时容纳 param + activation (~400 LOC)
- **HHHH-5 方案 B**: outer schedule build N 个 mb 的 DAG 真实模拟 multi-mb
  并行 (~500 LOC, 跟 quick-fix 方案 A 互补)
- NVMe offload (DeepSpeed ZeRO-Infinity tier 2)
- per-layer 混合 recompute mode (DSV3 §3.5 paper)
- bucket-level grad RS per-bucket 真实串行模拟


## 11. PP 真实多 stage 多卡仿真 (DualPipe-V, 2026-05, opt-in)

**动机**: 此前 pp>1 走「单代表 stage 单 mb DAG + 闭式 bubble 公式 (`_iter_dualpipe_v`)」
—— timeline 看不到真实多卡流水, 显存只 1 个 die + `inflight_scale` 标量近似。 本节
真跑 **pp 个 stage × W 个 mb 的跨 stage DAG**, 让 timeline 展示真实多卡流水 + 每 die
独立显存。 PP 只保留 **DualPipe-V** (其余 schedule 仅 manual YAML / 闭式 fallback);
pp 限 **{1,2,4,8}** (真实多 stage DAG ~×pp·W 节点, pp=16 不可行 → 闭式 fallback)。

### 11.1 地基 (Phase 0)
- `DagNode.stage_idx` 字段: simulator 按它把每节点显存/调度路由到对应 die。
- **obj_id mb+stage 命名空间** (`convert_v1_graph_to_dag(namespace_activations=True)`):
  给 per-mb 瞬态 activation (`act_*`/`grad_act_*`) 加 `mb{i}/s{s}/` 前缀, 多 mb 同 layer
  activation 不撞 MemoryPool key; **param/optim/grad_param 不加前缀** (per-die 共享,
  避免 N× double-count)。 默认 off → 零回归。
- **4 向 PP p2p** (`map_strategy(pp_bidirectional_p2p=True)`): 补 `pp_recv_fwd`/
  `pp_send_bwd`, 跟原有 `pp_send_fwd`/`pp_recv_grad` 配齐; recv_fwd 产 `act_pp_recv_fwd`
  (= compute_graph stage 入口层消费的 obj)。
- `Dag.validate()` 改迭代 Kahn (15k 深链不再 RecursionError)。

### 11.2 多 stage/mb DAG builder (Phase 3, `build_v2_pipeline_dag`)
merge `pp×W` 个 (stage,mb) 子图 + 跨 stage 显式串:
- **fwd**: 末层 residual_ffn_fwd → `pp_send_fwd[s]` → `pp_recv_fwd[s+1]` → 入口层 rmsnorm1
- **bwd**: 入口层 bwd 产 grad → `pp_send_bwd[s+1]` → `pp_recv_grad[s]` → 末层 residual_ffn_bwd
- p2p 节点的 deps **整体替换** (convert 按 emission 顺序乱挂 → 一连 consumer 就
  fwd↔bwd 成环), 剥离 artifact 后无环。 warmup 对角真实涌现 (stage fwd 起点递增)。

### 11.3 接入 + scaling 原子修 (Phase 4, `simulate_v2_pipelined`, opt-in)
- `V2RunOptions.enable_pp_multistage` (默认 False, 仅 pp≤8); 失败/pp>8 → 闭式 fallback。
- iter = 真实 pipelined span 经**窗外推**: `iter = span(W) + (nmb-W)·b`,
  `b` = 瓶颈 stage 的 per-mb compute 时间 (稳态 inter-mb 间隔)。
- **scaling 原子**: pipeline DAG 已含全部 pp stage × W mb → timeline flops scale =
  **`nmb/W`** (不是单 stage 路径的 `pp·nmb`) → 防 pp× double-count; 且用真实
  per-stage flops 求和 (含 embed/lm_head 不均衡)。

### 11.4 每 die HBM + host 显存 (Phase 5, `_PerDieMemory`)
- 每 stage_idx 一个独立 `MemoryPool` (HBM + host); activate/deactivate/spill 按
  `node.stage_idx` 路由 → **per-die OOM** (各 die 各自查 cap) + per-die peak
  (breakdown `pp_die{s}_hbm/host_peak_gb`)。 删 `inflight_scale` hack (在飞 mb 是真节点)。
- pp=1 / 单 stage 退化单池 → 零回归。

### 11.5 最优选择性重计算 auto (Phase 5b)
`recompute="auto"` = 按 (省 activation / 加 recompute flops) 比值的 sweet spot:
重算便宜 vector/逐元素 op (rmsnorm/swiglu/rope/residual, flops≈0 但省整层 activation),
不碰 gemm/FA (matmul flops 大 + FA 不物化 s²)。 严格介于 sublayer 与 full。

### 11.6 整-PP MFU (Phase 6)
headline MFU 本就是**整-PP/整集群**口径 (`rank_multiplier=attn_dp×tp×sp` 不含 pp;
多 stage timeline × `nmb/W` → 无 pp× double-count); 含 bubble → ≤100%。
`per_stage_mfu()` 给 per-die MFU 诊断 (看 stage 不均衡瓶颈)。

### 11.7 timeline 多卡可视化 (Phase 7)
- **视图 A** `_build_pp_pipeline_gantt`: Y=pp 个 stage 一行一卡, 蓝 fwd/橙 bwd,
  块=每 (stage,mb,phase) 聚合, 块间空隙=真实 bubble, warmup 对角。
- **视图 C(a)** `_build_per_die_memory_bars`: 每 die HBM(撞 cap 标红)+host peak 柱状。
- dashboard「PP 流水总览（多卡·实验）」视图 (pp>1) 触发 opt-in 真跑。

### 11.8 校准 (Phase 8) + 默认策略
实测 DSV3 (H800×2048, zero=3 + offload + auto recompute) 真跑 vs 闭式:

| 配置 | 闭式 iter | 真跑 iter | ratio |
|---|---|---|---|
| pp=2 nmb=8  | 14851ms | 12570ms | 0.85 |
| pp=4 nmb=8  | 13172ms | 13558ms | 1.03 |
| pp=8 nmb=16 | 14706ms | 14103ms | 0.96 |

**结论**: 显存受限的真实配置 (zero=3+offload) 真跑 iter 与闭式**在 ±15% 内**, 两者皆
含 bubble。 **caveat**: `run_dag` 无显式 1F1B/DualPipe-V 排序边, 显存不受限时退化成
**GPipe-like** 调度 (bubble 偏大, e.g. full-recompute 配置真跑曾达 ~1.6× 闭式) —— 真实
1F1B 在飞窗需 **W ≥ pp** 才能涌现, 跟 tractability 的小 W 上限冲突。 故**默认仍走闭式**
(`_iter_dualpipe_v` 公式经 IIII 校准, 跟 paper §4.4 对得上); 真跑路径定位为 **opt-in 的
真实 per-die 显存 + 多卡 timeline 可视化**, 而非默认 iter_time 来源。

**未来 (Phase G+)**: 给 `build_v2_pipeline_dag` 加显式 DualPipe-V V-shape 排序边 (限在飞
mb 数), 让小 W 也能涌现 1F1B → 真跑 iter 可替换闭式作默认。
