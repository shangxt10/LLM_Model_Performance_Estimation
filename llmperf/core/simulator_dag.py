"""DAG-based simulator v2 — event-driven scheduler 主循环（Phase B 第一版）。

设计依据：plan §4
(C:/Users/Administrator/.claude/plans/stream-h2d-stream-purrfect-stallman.md)
+ doc/仿真原理.md §5。

**Phase B 简化版**（plan §8 Phase B 交付物）：
- 独占资源 (cube / vector / flash_attn / host_dispatch / copy) 用 stream avail
  时间戳调度，含 FA mutex（FA 占 cube + vector）
- 共享资源 (hbm / pcie / nic / tier) **本 phase 不做 fair share**，直接按 node
  duration 走（等价 v1 假设 demand/peak），让 v1↔v2 iter_time 差 < 5%（验证 DAG
  调度跟 hide-ratio 模型自洽）
- **不实现 straggler_tax**（用户决定砍掉）
- **不实现 kernel_launch host_dispatch 模拟**（Phase A 末加 host_dispatch stream
  但 Phase B 先不 emit launch_event 节点，留 Phase B+ / Phase F 加）
- **不实现 HBM contention fair share**（Phase F 才开）

主循环算法（plan §4 伪代码）：
```
ready = MinHeap[(earliest_start, node_id)]
done: dict[node_id, end_time]
stream_avail: dict[StreamId, float]

for entry in dag.entry_ids: ready.push(entry, 0.0)
while ready or active:
    next_node = ready.pop()
    t_data = max(done[d] for d in node.deps, default=0)
    t_stream = max(stream_avail of node 所占独占 stream)  # 含 FA mutex
    t_start = max(t_data, t_stream)
    t_end = t_start + node.duration
    done[node] = t_end
    advance stream_avail
    timeline.append(...)
    for child in dag.children_of(node):
        if all deps done: ready.push(child, ...)
```

输出 v2 SimulationResult 完全兼容 v1 schema（同 fields），让下游 metrics/mfu.py
不用改可以直接消费。
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.dag_types import Dag, DagNode, StreamId, StreamKind
from llmperf.core.sim_result import SimulationResult, TimelineEntry


# ─────────────────────── 主循环 ───────────────────────


def run_dag(
    dag: Dag,
    *,
    confidence: str = "medium",
) -> SimulationResult:
    """Schedule a DAG → SimulationResult。

    Args:
        dag: 来自 `compute_graph_v2.build_v2_graph(...)`
        confidence: 透传到 SimulationResult，影响下游 dashboard 标签

    实现说明：Phase B 简化版调度 + Phase F+ P0 comm 不 mutex。每个 node
    用 `node.duration` (来自 OpModel/CommModel nominal)，按 deps + stream avail
    排时间。**comm 节点不 mutex**（NIC 多 stream 可并发），但**没 NIC fair share**
    → 这是 v2 default path 的「无 contention 上限」基线（hide 满）。

    需要更精确的 NIC contention → 用 `run_dag_with_contention(opts.enable_hbm_contention=True)`
    走 Phase F MVP 路径（HBM stretch；NIC fair share 留 Phase F+ tier_link pool）。
    """
    # ── 状态初始化 ──
    done: dict[str, float] = {}                          # node_id → end_time
    stream_avail: dict[StreamId, float] = defaultdict(float)
    # **G-B (2026-05): critical path heap 优先**
    # heap = (earliest_start, -critical_path_remaining, tiebreak_seq, node_id):
    # 同 earliest 时, cp 大的 (路径长接近 sink) 先 pop, 让关键路径 op 抢 stream,
    # 减少 critical path stretch。 物理对应 nsys scheduler 倾向先发后续依赖多的 op。
    cp = _compute_critical_path(dag)
    ready: list[tuple[float, float, int, str]] = []
    seq = 0  # heap tiebreaker（避免比 node_id 字符串）

    # ── 入口节点 ──
    for nid in dag.entry_ids:
        heapq.heappush(ready, (0.0, -cp.get(nid, 0.0), seq, nid))
        seq += 1

    timeline: list[TimelineEntry] = []
    # phase breakdown：每个 phase 累加 critical-path 上的时间
    # Phase B 简化：直接累加各 phase 节点的 duration（多 stream 并发会 over-count，
    # 但跟 v1 simulator._aggregate_breakdown 同口径）
    breakdown_dur: dict[str, float] = defaultdict(float)

    iter_time = 0.0

    while ready:
        earliest, _neg_cp, _seq, nid = heapq.heappop(ready)
        node = dag.nodes[nid]

        # 1. data ready time（max of deps' end）
        t_data = max((done[d] for d in node.deps), default=0.0)

        # 2. stream avail（独占资源 + FA mutex；comm 不 mutex）
        t_stream = _earliest_stream_avail(node, stream_avail)

        # 3. start / end
        t_start = max(t_data, t_stream, earliest)
        t_end = t_start + node.duration
        done[nid] = t_end
        iter_time = max(iter_time, t_end)

        # 4. advance stream avail（FA mutex 推所有相关 stream；comm 不推）
        _advance_stream_avail(node, stream_avail, t_end)

        # 5. emit timeline entry（兼容 v1 schema）
        # W2 (2026-05-29): 给 comm 节点补 "裸 collective 时长" extras。plain run_dag
        # 无 HBM contention stretch, node.duration 即 comm_model 算的 nominal duration。
        # 跟 contention 路径 (run_dag_with_contention :1840-1841) 的 v2_nominal_duration
        # 同名, 让 comm_breakdown / dashboard 不区分路径都能读 nominal 派生 overlap/带宽。
        _entry_extras = dict(node.extras)
        if node.node_type == "comm":
            _entry_extras.setdefault("v2_nominal_duration", node.duration)
        timeline.append(TimelineEntry(
            name=node.node_id,
            phase=node.phase,
            op_class=node.op_class,
            node_type=node.node_type,
            stream=_v2_stream_to_v1(node.stream_kind),
            start=t_start,
            end=t_end,
            flops_useful=node.flops_useful,
            flops_hw=node.flops_hw,
            mem_bytes=node.mem_bytes,
            extras=_entry_extras,
        ))
        breakdown_dur[node.phase] += node.duration

        # 6. release downstream
        for child in dag.children_of(nid):
            child_node = dag.nodes[child]
            if all(d in done for d in child_node.deps):
                earliest_child = max(
                    (done[d] for d in child_node.deps), default=0.0,
                )
                # G-B: (earliest, -cp, seq, nid) — cp 大的同 earliest 先 pop
                heapq.heappush(
                    ready,
                    (earliest_child, -cp.get(child, 0.0), seq, child),
                )
                seq += 1

    # ── totals ──
    total_useful = sum(e.flops_useful for e in timeline)
    total_hw = sum(e.flops_hw for e in timeline)
    total_mem = sum(e.mem_bytes for e in timeline)
    total_comm = sum(
        (e.end - e.start) for e in timeline if e.node_type == "comm"
    )

    # bubble：iter_time 减所有 stream 的实际 busy 时间（取最大 stream busy 当
    # critical path baseline，差是 bubble。Phase B 简化版，Phase C/E 会精化）
    busy_per_stream: dict[str, float] = defaultdict(float)
    for e in timeline:
        busy_per_stream[e.stream] += (e.end - e.start)
    critical_busy = max(busy_per_stream.values(), default=0.0)
    bubble = max(0.0, iter_time - critical_busy)

    # bottleneck classification
    bottleneck = _classify_bottleneck(busy_per_stream, iter_time)

    return SimulationResult(
        iter_time_p50=iter_time,
        iter_time_p95=iter_time * 1.10,  # Phase B 简化 jitter；Phase E 加 _apply_jitter
        timeline=timeline,
        breakdown=dict(breakdown_dur),
        bottleneck_class=bottleneck,
        total_useful_flops=total_useful,
        total_hw_flops=total_hw,
        total_mem_bytes=total_mem,
        total_comm_time=total_comm,
        bubble_time=bubble,
        confidence=confidence,
    )


# ─────────────────────── helpers ───────────────────────


def _compute_critical_path(dag: Dag) -> dict[str, float]:
    """**G-B (2026-05)**: 算每个 node 到任意 exit 的 longest path duration
    (含 node 自己的 duration), 用作 heap tiebreak key 让关键路径 op 优先调度。

    算法: 反向拓扑序 (从 exit 往 entry) DP。
    每个 node 的 cp = node.duration + max(cp[child] for child in children(node))
    叶节点 cp = node.duration。

    复杂度: O(N + E), DAG 入口算一次。
    """
    cp: dict[str, float] = {}
    # 反向拓扑序: 用 Kahn 算法 (统计 out_degree, 从 exit 往 entry)
    out_deg: dict[str, int] = {}
    for nid, node in dag.nodes.items():
        out_deg[nid] = len(dag.children_of(nid))
    # 起点 = exit 节点 (out_deg=0)
    queue: list[str] = [nid for nid, d in out_deg.items() if d == 0]
    rev_topo: list[str] = []
    # 用 children → parent (反向) 推进; in_deg → 0 时 pop
    in_remaining: dict[str, int] = {
        nid: len(node.deps) for nid, node in dag.nodes.items()
    }
    # 反向 BFS: 从 exit 出发, 退一个 exit 把它从 children_of 推回去
    # 简化: 直接拓扑序 (entry → exit), 然后反向遍历算 cp
    topo_order: list[str] = []
    in_deg: dict[str, int] = dict(in_remaining)
    forward_queue: list[str] = [nid for nid, d in in_deg.items() if d == 0]
    while forward_queue:
        cur = forward_queue.pop(0)
        topo_order.append(cur)
        for child in dag.children_of(cur):
            in_deg[child] -= 1
            if in_deg[child] == 0:
                forward_queue.append(child)
    # 反向遍历算 cp
    for nid in reversed(topo_order):
        node = dag.nodes[nid]
        children = dag.children_of(nid)
        max_child_cp = max((cp.get(c, 0.0) for c in children), default=0.0)
        cp[nid] = float(node.duration) + max_child_cp
    return cp





# ────────────────────────────────────────────────────────────────────────
# **VV 修 (2026-05-27)**: HBM 容量利用率 — 事件驱动显存累加
# ────────────────────────────────────────────────────────────────────────
# 每个 DAG 节点 activate / deactivate 时算 +/- delta_bytes, simulator main loop
# 实时累加 occupied_bytes (相对 baseline 0), 输出 memory_occupancy_history。
# dashboard 端加 static baseline 再 / hbm_capacity = util。
import re as _re_mem

# **CCC 修 (2026-05-27)**: 加 `n{seq:05d}/` 段 — v2 build_v2_graph 实际给 node_id
# 格式是 `mb{mb}/s{stage}/n{seq:05d}/{v1_name}` (compute_graph_v2.py:267 加了 seq
# 防止 v1 graph 同名 node dedup 丢节点)。 旧 regex 没考虑这段 → ALL 6212 个
# compute / AG / offload 节点 layer parse=None → WW activation cap + BBB ZeRO-3
# weight 累加 hook 全部 silent broken, peak 显示 2400 GB 是因为 fwd hook return 0
# 但 ZeRO-3 AG 的 layer=None 路径...
# 关键: regex 加 `(?:n\d+/)?` 让 n{seq}/ 可选 (向后兼容旧 node_id 格式)。
_LAYER_RE_MEM = _re_mem.compile(
    r"^(?:mb\d+/s\d+/)?(?:n\d+/)?(?:offload/)?L(\d+)/"
)


def _layer_idx_from_node_name(name: str) -> int | None:
    """从 node_id 提取 layer index, 没找到返回 None。

    支持的 node_id 格式 (CCC 修 2026-05-27 更新):
    - `mb0/s0/n00123/L42/qkv_fwd` (v2 标准格式, 含 n{seq}/ 段)
    - `mb0/s0/n00123/offload/L7/d2h_fwd_0001` (offload 节点)
    - `mb0/s0/L42/qkv_fwd` (旧格式兼容)
    - `L42/qkv_fwd` (v1 graph 内部格式)
    """
    m = _LAYER_RE_MEM.match(name)
    return int(m.group(1)) if m else None


def _is_zero3_collective(node) -> bool:
    """**BBB-P0 (2026-05-27)**: ZeRO-3 AG/RS 检测 — extras['zero3']=True 标记。
    其它 collective (TP AR / MoE a2a / DP grad AR / HSDP xgroup AR) 不属此类。"""
    return bool(node.extras and node.extras.get("zero3"))


# **EEE-6c (2026-05-29)**: 旧 aggregate-bytes 显存核算 helper
# `_node_memory_delta_on_activate` / `_node_memory_delta_on_deactivate` 已删除。
# 它们用标量 occupied_bytes_delta 粗估 (per-layer activation 累加 + WW/BBB/DDD
# 各种 hook), 是 lifecycle (per-tensor MemoryPool) 之前的过渡路径。 现 lifecycle
# 已经过 JJJ/BBBB/AAAA/LLL-2~3/HHHH-1~5 系列修复稳定, 成为唯一显存核算路径。
# 见下方 `_on_op_activate` / `_on_op_deactivate`。


# ────────────────────────────────────────────────────────────────────────
# **EEE-3 修 (2026-05-27)**: per-tensor MemoryObject lifecycle hook (唯一路径)
# ────────────────────────────────────────────────────────────────────────
# **EEE-6c (2026-05-29)**: 旧 aggregate-bytes 路径已删, lifecycle 是唯一显存
# 核算路径。 V2RunOptions.enable_memory_lifecycle 现仅控制"是否追显存"
# (True=追, 生产默认; False=不追, history 空但不影响 iter_time/调度)。
#
# 设计要点:
# 1. `_make_memory_pool(cluster)`: 从 cluster.nodes[0].gpu_specs 读 HBM / host
#    capacity, 初始化 MemoryPool。
# 2. `_instantiate_output(obj_id, node)`: 根据 obj_id 前缀 (act_/param_/grad_)
#    推 TensorType + size, 返回 MemoryObject。 size 从 node.mem_bytes / extras
#    粗估 (精确推导留 EEE-3 后续优化)。
# 3. `_on_op_activate(node, mem_pool, t)`: op 开始 execute 时
#    - inputs ref+1 (锁住, 防 free)
#    - outputs alloc (新 tensor 进 pool)
#    - d2h / h2d 特殊: swap 现有 obj owner (不 alloc 新)
# 4. `_on_op_deactivate(node, mem_pool, t)`: op 完成时
#    - inputs ref-1 (= 0 时若非持久 → free)
#    - 部分 op (ZeRO-3 AG/RS) 触发 type 升降级 (PARAM_SHARD→PARAM_FULL 等)
#
# OOM yield + 死锁防御留 EEE-3 后续 (本次仅打基础, hook 触发 MemoryAllocError
# 让 caller 决定; main loop yield 实现下次做)。


from llmperf.core.memory_object import (   # noqa: E402
    MemoryAllocError,
    MemoryObject,
    TensorOwner,
    TensorType,
)
from llmperf.core.resource_pool import MemoryPool   # noqa: E402


def _make_memory_pool(cluster) -> MemoryPool:
    """初始化 MemoryPool: HBM cap 读 gpu_specs.memory_capacity (per die),
    host cap 读 cluster.host_memory_per_gpu_bytes (集群级, 2026-05-29 从
    GPUSpec 移到 ClusterConfig)。"""
    hbm = float(cluster.nodes[0].gpu_specs.memory_capacity)
    host = float(getattr(cluster, "host_memory_per_gpu_bytes", 192 * 1024**3))
    return MemoryPool(hbm_capacity=hbm, host_capacity=host)


class _PerDieMemory:
    """**Phase 5 (2026-05) 每 die 显存仿真**: 每个 PP stage (die) 一个独立
    MemoryPool (HBM + host DDR)。 真实多 stage DAG 里各 die 显存独立累计 / 独立
    OOM / 独立 offload host 池; pp=1 或单代表 stage (闭式路径) 时只有 1 个池 →
    完全退化成单 MemoryPool 行为 (零回归)。

    facade 暴露跟单 MemoryPool 兼容的只读接口, 让 run_dag_with_contention 里大量
    `_mem_pool.used_bytes/.objects/.hbm_capacity/...` 调用**不用改**:
    - `used_bytes(owner)` → **最忙 die** 的占用 (HBM cap lane / OOM 关心瓶颈 die);
      pp=1 时 = 唯一池。 同时顺带刷新 per-die 高水位 `peak_hbm/peak_host`。
    - `objects` → 合并所有 die (obj_id 经 Phase 0 namespace 跨 die 唯一, 不撞)。
    - `hbm_capacity/host_capacity` → per-die cap (各 die 相同)。

    写路径 (alloc/add_ref/release_ref/swap/force_*) 通过 `for_node(node)` 路由到
    `node.stage_idx` 对应的 die 池 —— caller 在 activate/deactivate/spill 处显式调。
    """

    def __init__(self, cluster):
        self._cluster = cluster
        self.pools: dict[int, MemoryPool] = {}
        self.peak_hbm: dict[int, float] = {}
        self.peak_host: dict[int, float] = {}
        # **Phase 7 C(b)**: 每 die 显存时序 stage_idx → [(t, gpu_bytes, host_bytes)]。
        self.history: dict[int, list] = {}
        self._hbm_cap = float(cluster.nodes[0].gpu_specs.memory_capacity)
        self._host_cap = float(
            getattr(cluster, "host_memory_per_gpu_bytes", 192 * 1024**3)
        )

    def record_history(self, t: float) -> None:
        """**Phase 7 C(b)**: 在时刻 t 给每个 die 记一笔 (t, GPU 占用, host 占用)。
        在 run_dag_with_contention 的 activate/deactivate 显存快照点调 (同
        memory_occupancy_history 的 cadence)。"""
        for s, p in self.pools.items():
            self.history.setdefault(s, []).append(
                (t, p.used_bytes(TensorOwner.GPU), p.used_bytes(TensorOwner.HOST))
            )

    def for_node(self, node) -> MemoryPool:
        s = int(getattr(node, "stage_idx", 0) or 0)
        p = self.pools.get(s)
        if p is None:
            p = _make_memory_pool(self._cluster)
            self.pools[s] = p
        return p

    def _record_peaks(self) -> None:
        for s, p in self.pools.items():
            g = p.used_bytes(TensorOwner.GPU)
            h = p.used_bytes(TensorOwner.HOST)
            if g > self.peak_hbm.get(s, 0.0):
                self.peak_hbm[s] = g
            if h > self.peak_host.get(s, 0.0):
                self.peak_host[s] = h

    def used_bytes(self, owner) -> float:
        self._record_peaks()
        return max((p.used_bytes(owner) for p in self.pools.values()), default=0.0)

    @property
    def objects(self) -> dict:
        merged: dict = {}
        for p in self.pools.values():
            merged.update(p.objects)
        return merged

    @property
    def hbm_capacity(self) -> float:
        return self._hbm_cap

    @property
    def host_capacity(self) -> float:
        return self._host_cap

    def force_cleanup_transient(self, t: float) -> None:
        for p in self.pools.values():
            p.force_cleanup_transient(t)


# **VVV 修 (2026-05-28)**: 把 mem_pool GPU 上 obj 按 prefix 分类, 给 dashboard
# HBM 容量 lane tooltip 显示 "act_* 80 GB / param_* 14 GB / ..." top 类型分布。
# 用户期望 hover 任何时刻都能看到累积哪类 tensor 占大头 (= 调研 OOM 根因)。

# **VVV 二修 (2026-05-28) + HHHH-1/2/3 后续 (2026-05-29)**: tooltip 要求所有标签
# 即使 0G 也始终展示, 不只 top 类型, 让用户能一眼对比各类 baseline。 排序按生命周期
# 重要性 (act 占大头 → 持久 param/optim → transient PARAM_FULL/COMM_BUFFER)。
_GPU_PREFIX_LABELS = (
    "act_* (fwd-persist)",     # fwd output activation (bwd 用必持有, recompute=full 减)
    "grad_act_*",              # activation gradient (transient bwd, FFF-A 即 free)
    "param_full_* (ZeRO-3 AG)", # HHHH-3: AG 拉的 full layer weight (BBB-P2 cap=2 in-flight)
    "param_* (shard)",         # PARAM_SHARD (persistent 跨 iter)
    "grad_* (param-grad)",     # param gradient (累 RS 前)
    "optim_state_* (Adam/Muon)", # HHHH-2: Adam 3× fp32 / Muon 1× fp32, persistent
    "_nccl_buf__* (transient)", # HHHH-1: NCCL ring AR/AG/RS/A2A 临时工作空间
)


def _collect_gpu_bytes_by_prefix(mem_pool) -> dict:
    """聚合 GPU 上 active obj 按 obj_id prefix + tensor_type 分类, return dict[label, bytes]。

    **VVV 二修**: 强制各类 label 永远在 return dict 里 (= 0 也保留 entry), 让
    dashboard tooltip 渲染时永远显示, 不让 "类型缺失" 影响视觉对比。 "other"
    仅在有非标 prefix obj 时才出现。

    **HHHH 后续 (2026-05-29)**: 优先用 obj.tensor_type (= 经 _classify_tensor_type
    分类的准确类型, 含 HHHH-1/2/3 加的 COMM_BUFFER/OPTIM_STATE/PARAM_FULL), name
    parsing 作 fallback (兼容老 obj 无 tensor_type 字段)。 让 PARAM_FULL (ZeRO-3 AG
    transient) / PARAM_SHARD (persistent) 分开显示, 让 _nccl_buf__ 名字奇怪的
    NCCL transient 也归到正确分桶。

    label 跟 TTT OOM dump 一致。
    """
    if mem_pool is None:
        return {}
    by_prefix: dict[str, float] = {label: 0.0 for label in _GPU_PREFIX_LABELS}
    for obj in mem_pool.objects.values():
        if obj.owner != TensorOwner.GPU:
            continue
        # 优先用 tensor_type (HHHH 后续: 准确分类不依赖 name parsing)
        ttype = getattr(obj, "tensor_type", None)
        if ttype == TensorType.COMM_BUFFER:
            label = "_nccl_buf__* (transient)"
        elif ttype == TensorType.OPTIM_STATE:
            label = "optim_state_* (Adam/Muon)"
        elif ttype == TensorType.PARAM_FULL:
            label = "param_full_* (ZeRO-3 AG)"
        elif ttype == TensorType.PARAM_SHARD:
            label = "param_* (shard)"
        elif ttype in (TensorType.GRAD_SHARD, TensorType.GRAD_FULL):
            # grad_act_* 已被 JJJ 归 ACTIVATION, 这里只有真 param gradient
            label = "grad_* (param-grad)"
        elif ttype == TensorType.ACTIVATION:
            # 区分 grad_act_* (transient bwd) vs act_* (fwd persist) — 仍需 name
            tail = obj.obj_id.rsplit("/", 1)[-1]
            if tail.startswith("grad_act_"):
                label = "grad_act_*"
            else:
                label = "act_* (fwd-persist)"
        else:
            label = "other"
        by_prefix[label] = by_prefix.get(label, 0.0) + obj.size_bytes
    return by_prefix


# **EEEE-1 修 (2026-05-28)**: 按 dtype 聚合 GPU obj, 给 dashboard tooltip 显示
# "fp8: X GB / bf16: Y GB / fp32: Z GB" 让用户看到 mixed-precision 真实分布。
def _collect_gpu_bytes_by_dtype(mem_pool) -> dict:
    """聚合 GPU obj 按 dtype 分类, return dict[dtype_label, bytes]。"""
    if mem_pool is None:
        return {}
    by_dtype: dict[str, float] = {}
    for obj in mem_pool.objects.values():
        if obj.owner != TensorOwner.GPU:
            continue
        dt = getattr(obj, "dtype", "bf16") or "bf16"
        by_dtype[dt] = by_dtype.get(dt, 0.0) + obj.size_bytes
    return by_dtype


# obj_id 前缀 → TensorType 映射 (跟 memory_object 命名 helper 对应)
def _classify_tensor_type(obj_id: str) -> TensorType:
    """根据 obj_id 前缀推 TensorType。

    Convention (跟 memory_object.act_name/param_name/grad_name 一致):
    - `*/act_*`  或 `act_*`  → ACTIVATION (短瞬, ref=0 free)
    - `*/param_*` 或 `param_*` → PARAM_SHARD (persist, 跨 iter 活)
    - `*/grad_act_*` → ACTIVATION (**JJJ 修 2026-05-28**: activation gradient
      是 transient bwd buffer, 跟 PyTorch autograd 一致 — 算完即 propagate 不
      persist。 由 `grad_of(act_X)` helper 生成 `grad_act_X` 命名, 应跟 ACTIVATION
      同生命周期, FFF-A bwd phase free hook 自动清。 之前一刀切 GRAD_SHARD →
      261 个 grad_act_ 累 ~89 GB GPU 不 free → DSV3-Paper × Atlas_950DT pp=8 z=1
      lifecycle=True false-positive OOM)
    - `*/grad_*` 其它 (= grad_param_* / grad_pp_* / grad_dp_* / ...) → GRAD_SHARD
      (persistent parameter gradient, 累到 RS / iter 末)
    - 其它 → ACTIVATION (fallback)
    """
    # 取最后一段 (跨 L{i}/ prefix), 看前缀
    tail = obj_id.rsplit("/", 1)[-1]
    if tail.startswith("act_"):
        return TensorType.ACTIVATION
    if tail.startswith("param_"):
        # **HHHH-3 修 (2026-05-29)**: 区分 PARAM_FULL (ZeRO-3 AG 后的 full layer
        # weight, transient) vs PARAM_SHARD (persistent 跨 iter)。 PyTorch FSDP
        # `reshard_after_forward=True` 行为: AG 升级 shard → full, compute 完降
        # 级 full → shard (= free PARAM_FULL 留 PARAM_SHARD)。
        if tail.startswith("param_full_") or "_full" in tail:
            return TensorType.PARAM_FULL
        return TensorType.PARAM_SHARD
    if tail.startswith("grad_"):
        # JJJ: 区分 activation gradient (transient) vs param gradient (persistent)
        if tail.startswith("grad_act_"):
            return TensorType.ACTIVATION
        if "_full" in tail:
            return TensorType.GRAD_FULL
        return TensorType.GRAD_SHARD
    # **HHHH-2 修 (2026-05-29)**: optim_state_* → OPTIM_STATE (Adam master/m/v).
    # 现 compute_graph 暂未 emit 这类 obj_id, 加分类先让 schema 完备;
    # HHHH-2 后续会在 _emit_optimizer_step 加 outputs=("optim_state_global",)。
    if tail.startswith("optim_state_") or tail.startswith("optim_"):
        return TensorType.OPTIM_STATE
    return TensorType.ACTIVATION


def _instantiate_output(obj_id: str, node, per_layer_activation_bytes: float = 0.0,
                        dp_shard_factor: float = 1.0,
                        inflight_scale: float = 1.0):
    """从 node.outputs 的 obj_id 造 MemoryObject (EEE-3 Phase 2 精化)。

    Size 推导优先级 (从准到粗):
    1. **ACTIVATION**: 用 `node.extras["mem_write_bytes"]` (= roofline W 部分,
       真实 output tensor size, OpEstimate 已算)。 这是最精确, 跟 PyTorch profiler
       对得上。 multi-output op 平均 (大多 single-output, 例外: MoE chunk 拆 N)。
    2. 若没 mem_write_bytes, fwd 用 `per_layer_activation_bytes / n_outputs`
       (跟 WW 旧路径一致, 物理上是层级总和的平均估算)。
    3. fallback `node.mem_bytes / n_outputs` (= R+W 总, 粗 2× 高估)。

    - **PARAM_SHARD / PARAM_FULL**: `extras['gpu_weight_bytes']` (BBB-P0 加,
       ZeRO-3 AG 时 full layer weight); 否则 mem_bytes。
    - **GRAD_SHARD / GRAD_FULL**: 跟 PARAM 同 size (DDD: grad 跟 weight 同 size)。

    layer_idx 从 obj_id (e.g. `L42/act_qkv`) parse。
    """
    ttype = _classify_tensor_type(obj_id)
    # layer_idx 从 obj_id parse
    # **Phase 0 (2026-05)**: obj_id 可能带 mb 命名空间前缀 (`mb{i}/L42/act_x`), 不再
    # 假设第一段就是 `L{layer}` —— 扫所有 `/` 段找 `L\d+` token (跟 node_id 解析的
    # tok.startswith("L") 同 pattern, 对 mb/s 前缀 robust)。
    layer = None
    for tok in obj_id.split("/"):
        if tok.startswith("L") and len(tok) > 1 and tok[1:].isdigit():
            layer = int(tok[1:])
            break
    # Size 推导
    extras = node.extras or {}
    n_out = max(len(node.outputs or ()), 1)
    if ttype == TensorType.ACTIVATION:
        # 优先用 mem_write_bytes (W 部分 = 真实 output size, 跟 PyTorch profiler 对)
        mw = extras.get("mem_write_bytes")
        if mw is not None and float(mw) > 0:
            size = float(mw) / n_out
        elif per_layer_activation_bytes > 0 and node.phase == "fwd":
            size = float(per_layer_activation_bytes) / n_out
        else:
            size = float(node.mem_bytes) / n_out
        # **HHHH-5 修 (2026-05-29)**: PP > 1 + 1F1B / dualpipe multi-mb in-flight
        # 让单 die 同时持 pp/2 个 mb 的 fwd activation, simulator single-mb DAG
        # 没反映 → 用 inflight_scale (caller 按 strategy 算) 显式放大。 只缩
        # fwd phase activation (bwd 阶段同 die 只 1 mb in-flight bwd, 不放大)。
        if inflight_scale > 1.0 and node.phase == "fwd":
            size = size * float(inflight_scale)
    elif ttype in (TensorType.PARAM_SHARD, TensorType.PARAM_FULL):
        # ZeRO-3 AG output → full layer weight (extras['gpu_weight_bytes'])
        size = float(extras.get("gpu_weight_bytes", node.mem_bytes))
    elif ttype in (TensorType.GRAD_SHARD, TensorType.GRAD_FULL):
        size = float(extras.get("gpu_weight_bytes", node.mem_bytes))
        # **BBBB 修 (2026-05-28)**: ZeRO-2/3 single die 只持 1/dp_size 的 grad shard
        # (PyTorch FSDP RS per-bucket 立即切, simulator 简化为 iter-末单个 dp_grad_AR
        # 不切, 让 grad_param_* 全 layer 累 GPU)。 dp_shard_factor 由 caller
        # (cli/run.py) 按 zero_stage>=2 ? attn_dp : 1.0 计算后透传。 GRAD_SHARD
        # /= dp_shard_factor 让 single die 持有的 grad 是已分片后的真实 size。
        if ttype == TensorType.GRAD_SHARD and dp_shard_factor > 1.0:
            size = size / dp_shard_factor
    elif ttype == TensorType.OPTIM_STATE:
        # **HHHH-2 修 (2026-05-29)**: Adam = 3 × fp32 (master + m + v), Muon =
        # 1 × fp32 (master only, NS state-free 简化)。
        # P (num_params) 从 producer optimizer extras['shape']['P'] 读 (= local_params,
        # caller 已按 ZeRO/TP 切片传入)。 optimizer 类型从 extras['optimizer'] 读
        # (= compute_graph _emit_optimizer_step 显式存)。
        #
        # 物理含义: optim_state 跨 iter 持久 (Adam m/v 累移动平均), is_persistent=True
        # 让 MemoryPool.release_ref ref=0 时不 free, 留到 GPU 末。
        #
        # 公式校准: AdamW 12 bytes/param (3 × 4); Muon 4 bytes/param (1 × 4)。
        # ZeRO-1 dp=N → local_params 已 / N, optim_state /= N 隐式正确。
        _shape = extras.get("shape", {}) or {}
        _num_params = float(_shape.get("P", 0.0))
        _optimizer_name = str(extras.get("optimizer", "adamw")).lower()
        if _optimizer_name == "muon":
            _state_multiplier = 1.0  # master fp32 only (NS state-free 简化)
        else:
            _state_multiplier = 3.0  # Adam-style: master + m + v
        size = _state_multiplier * _num_params * 4.0  # fp32 = 4 bytes/param
    else:
        size = float(node.mem_bytes) / n_out
    # KKK-1 (2026-05-28): 透传 recompute_eligible 标记 (compute_graph
    # ._mark_recompute_eligible_fwd_nodes 给 sublayer selector 内 op 加), 让
    # _on_op_deactivate fwd phase 检测此标记决定是否立即 free。
    extras = {
        "created_by_node": node.node_id,
        "recompute_eligible": bool((node.extras or {}).get("recompute_eligible", False)),
    }
    # **EEEE-1 修 (2026-05-28)**: per-tensor dtype 标记。 用 producer node 的
    # extras['dtype'] (= compute_graph.py 存 op_model 翻译的 per-op eff_dtype,
    # DSV3 §3.3 mixed-precision: gemm=fp8, attn/norm/lm_head/router=bf16),
    # OPTIM_STATE 强制 fp32 (Adam master weight + m + v)。
    _producer_dtype = str((node.extras or {}).get("dtype", "bf16"))
    if ttype == TensorType.OPTIM_STATE:
        _obj_dtype = "fp32"
    else:
        _obj_dtype = _producer_dtype
    return MemoryObject(
        obj_id=obj_id,
        tensor_type=ttype,
        size_bytes=size,
        owner=TensorOwner.GPU,
        layer_idx=layer,
        dtype=_obj_dtype,
        extras=extras,
    )


def _force_spill_oldest_activation_to_host(mem_pool: MemoryPool, t_now: float) -> float:
    """**LLL-2B 修 (2026-05-28)**: alloc fail 时主动 trigger d2h spill 释放 GPU。

    模拟真实 PyTorch FSDP `_post_forward_hook`: fwd op 跑完后 activation 进 pending
    offload 队列, 下次 alloc 满时 sync wait 最旧 pending swap 完成。

    现 simulator (EEE-3 yield 修前) 行为: alloc fail → mem_blocked (被动等 deactivate
    自然 release)。 这跟真实 PyTorch 不一致 — PyTorch 是主动 flush pending offload。

    本 helper 在 alloc fail 时调: 找 GPU 上最旧 (created_at_t 最小) 的 ACTIVATION
    obj, 强制 swap to host (跟 d2h_op deactivate 同效果, 但跳过 PCIe wait time
    简化为瞬时 swap — 偏快 ~ms, 但 peak 准, trade-off 可接受)。

    返回 spill 出的 bytes (0 表示没 ACTIVATION 可 spill 或 host 也满)。
    """
    candidates = [
        obj for obj in mem_pool.objects.values()
        if obj.tensor_type == TensorType.ACTIVATION
        and obj.owner == TensorOwner.GPU
    ]
    if not candidates:
        return 0.0
    oldest = min(candidates, key=lambda o: o.created_at_t)
    try:
        mem_pool.swap(oldest.obj_id, TensorOwner.HOST, t_now)
        return oldest.size_bytes
    except MemoryAllocError:
        # host 也满 → 真物理 host OOM, 让 caller fall through 走 mem_blocked
        return 0.0


# **HHHH-1 修 (2026-05-29)**: NCCL collective transient buffer 估算。
# AAAA 让 comm node data output size=0 (in-place alias) 防 double-count, 但漏算了
# NCCL 实际需要的临时工作空间。 不同 collective algorithm 真实 buffer 物理:
# - **ring AllReduce**: chunk + accum buffer ≈ 2 × bytes_per_rank
#   (NCCL ring: 每 step 收 1 chunk + 累加上次, 双缓冲)
# - **AllGather**: stitch buffer ≈ bytes_per_rank × n_ranks = wire_bytes (= full size)
#   (每 rank 收齐 n_ranks 个 shard 拼起来; NCCL 实际是 in-place 但需 staging)
# - **ReduceScatter**: 反过来, 但 staging size 跟 AG 接近 = wire_bytes
# - **AllToAll**: 每 rank 持 n_ranks 个 shard 的 scatter/gather staging ≈ wire_bytes
#   (NCCL 没原生 a2a, 用 pair-wise send/recv, 每 pair 需 chunk buffer)
# 大集群 (8192-rank) + 大 grad bucket (~25 MB) → buffer ~50 MB / collective, 多
# concurrent collective 时累几百 MB 漏算 (memory_model 用 2 GB 固定预留, 不精)。
def _nccl_buffer_bytes(op_class: str, wire_bytes: float, n_ranks: int) -> float:
    """Estimate NCCL collective transient buffer (per-rank GPU bytes).

    Args:
        op_class: "allreduce" / "allgather" / "reducescatter" / "alltoall"
        wire_bytes: per-rank wire payload (= node.mem_bytes for comm node)
        n_ranks: collective rank count (= node.extras["n_ranks"])

    Returns: buffer bytes; 0 for unrecognized op_class.

    **物理**: NCCL collective 的临时 buffer 是 **chunk-sized staging** (单 step
    的发送 / 接收 buffer), 不是 full data。 chunk = wire_bytes / n_ranks (data
    切 n_ranks 份, 每 step 处理 1 份)。 不同 algorithm:
    - ring AR: 2× chunk (double-buffer, 同时收新 chunk + accum 旧 chunk)
    - AG / RS: 1× chunk (single send/recv staging)
    - alltoall: 1× chunk (pair-wise send/recv pipeline)
    保守用 max(1 MB, chunk × multiplier) — 极小 collective 给 1 MB floor 反映
    NCCL kernel launch + ring scheduling overhead (实测).
    """
    n = max(int(n_ranks), 1)
    chunk = wire_bytes / n
    if op_class == "allreduce":
        buf = 2.0 * chunk  # ring double-buffer
    elif op_class in ("allgather", "reducescatter", "alltoall"):
        buf = chunk  # single chunk staging
    else:
        return 0.0
    # NCCL kernel min footprint ~1 MB (channel buffers + scheduling temp)
    return max(buf, 1e6)


def _on_op_activate(node, mem_pool: MemoryPool, t_start: float,
                    per_layer_activation_bytes: float = 0.0,
                    dp_shard_factor: float = 1.0,
                    inflight_scale: float = 1.0) -> None:
    """op 开始 execute 时 (EEE-3 Phase 2 修): alloc outputs + add_ref inputs。

    特殊 op_class (offload swap):
    - **h2d** (host → GPU prefetch): swap obj HOST→GPU + add_ref (锁住到 bwd
      compute deactivate 释放)。 不 alloc 新 obj (obj 已在 host 端活)。
    - **d2h** (GPU → host offload): 仅 add_ref input (锁住 obj 防 fwd consumer
      release 时 free); swap 在 deactivate 完成。
    - 其它 collective (AR/AG/RS/a2a): inputs == outputs (in-place sync), 不
      alloc 新 obj; 仅 add_ref inputs。
    """
    # h2d: swap HOST→GPU + add_ref (锁住到 deactivate)
    if node.op_class == "h2d":
        for obj_id in (node.inputs or ()):
            try:
                mem_pool.swap(obj_id, TensorOwner.GPU, t_start)
            except KeyError:
                pass
            mem_pool.add_ref(obj_id)   # 锁住 GPU obj
        return
    # d2h: 仅 add_ref (锁住 obj 防 fwd consumer release 时 free)
    if node.op_class == "d2h":
        for obj_id in (node.inputs or ()):
            mem_pool.add_ref(obj_id)
        return
    # 普通 op: alloc outputs (若不存在), 然后 add_ref inputs
    # **AAAA 修 (2026-05-28)**: comm 类 op (a2a/AR/AG/RS) outputs 物理上是 in-place
    # sync (PyTorch NCCL collective 都是 in-place 改 layout, 不分配新 memory)。
    # 之前 EEE-2b/d 给 comm node 加 outputs obj_id (e.g. `act_moe_a2a_dispatched_chunkN`)
    # 是为了 dep chain 衔接 (downstream expert 知 input 是 a2a 后的 chunk), 但 simulator
    # alloc 时把它们当独立 obj 算 used_bytes → double-count 物理 activation。
    # 用户 strategy (DSV3 domino_chunks=4) 单 layer 多 alloc 8 个 a2a chunk obj ×
    # ~1 GB fallback size = 8 GB/layer × 58 MoE layer ≈ 464 GB 全是虚的。
    # 修法: comm op outputs alloc 时 size=0 (alias 不占容量), downstream 仍能
    # add_ref / consume; dep chain 不破。
    _is_comm_collective = (
        getattr(node, "node_type", "compute") == "comm"
        and node.op_class in ("alltoall", "allreduce", "allgather", "reducescatter")
    )
    # **HHHH-3 修 (2026-05-29)**: AG output 不当 alias (它真新 alloc 一个 PARAM_FULL/
    # GRAD_FULL, 跟 input shard 不同 size, AAAA 用 alias size=0 偏严漏算 ~14 GB ×
    # 88 layer × ep=1 = 1.2 TB ZeRO-3 PARAM_FULL 显存)。 BBB-P1 hook (`layer_weight_held`)
    # 已经在 last layer compute 时 force_free, lifecycle 路径接 BBB-P1 让 PARAM_FULL
    # 也在 last compute 时 ref 释放 + free。
    _is_inplace_collective = _is_comm_collective and node.op_class in (
        "alltoall", "allreduce", "reducescatter",
    )
    for obj_id in (node.outputs or ()):
        if obj_id not in mem_pool.objects:
            obj = _instantiate_output(obj_id, node, per_layer_activation_bytes,
                                     dp_shard_factor=dp_shard_factor,
                                     inflight_scale=inflight_scale)
            if _is_inplace_collective:
                # AAAA: comm 类 (AR/RS/A2A) output 是 in-place sync, 不占新 memory (alias)
                # AG 例外 (HHHH-3): shard → full 是真新 alloc, 保留 size_bytes
                obj.size_bytes = 0.0
                obj.extras = dict(obj.extras or {})
                obj.extras["alias_in_place"] = True
            mem_pool.alloc(obj, t_start)   # 可 raise MemoryAllocError
    # **HHHH-1 修 (2026-05-29)**: 给 collective node alloc transient buffer
    # (NCCL ring AR/AG/RS/a2a 的临时工作空间, AAAA 把 data alias size=0 之后漏算)。
    # buffer 在 deactivate 时 free, lifecycle 跟 collective dur 一致。
    if _is_comm_collective and getattr(node, "mem_bytes", 0) > 0:
        _n_ranks = int((node.extras or {}).get("n_ranks", 1) or 1)
        _buf_bytes = _nccl_buffer_bytes(node.op_class, float(node.mem_bytes), _n_ranks)
        if _buf_bytes > 0:
            _buf_id = f"_nccl_buf__{node.node_id}"
            if _buf_id not in mem_pool.objects:
                _buf_obj = MemoryObject(
                    obj_id=_buf_id,
                    tensor_type=TensorType.COMM_BUFFER,
                    size_bytes=_buf_bytes,
                    owner=TensorOwner.GPU,
                    dtype="bf16",
                    extras={
                        "nccl_transient_buffer": True,
                        "collective_op": node.op_class,
                        "n_ranks": _n_ranks,
                    },
                )
                mem_pool.alloc(_buf_obj, t_start)
    for obj_id in (node.inputs or ()):
        mem_pool.add_ref(obj_id)


def _on_op_deactivate(node, mem_pool: MemoryPool, t_end: float,
                      layer_last_compute_id: dict | None = None) -> None:
    """op 完成时 (EEE-3 Phase 2 修 + FFF-A 加): release_ref inputs。

    特殊 op_class (offload swap):
    - **d2h** (GPU → host offload): swap GPU→HOST 完成 + release_ref (释放
      activate 时锁; HOST owner 时 ACTIVATION pinned 不 free, 见 MemoryPool
      .release_ref Phase 2 修)。
    - **h2d** (host → GPU prefetch): 已在 activate 时 swap + add_ref; deactivate
      仅 release_ref (释放锁; bwd compute 会再 add_ref/release)。

    **FFF-A (2026-05-28)**: bwd 阶段 ACTIVATION 用完即弃 — 跟 PyTorch autograd
    一致 (一层 bwd 完产 grad 后, 该层 activation 不再需要, autograd graph release)。
    EEE-3 Phase 2 把 release_ref 改成 "永不 free" 是为了 fix d2h swap silent fail
    (fwd 阶段 release_ref 让 next-layer fwd 先 free activation, d2h 找不到),
    但副作用是 bwd 阶段 88 层 activation 累 GPU = ~2.9 TB 必然 OOM。 FFF-A 加
    phase-aware free 让 bwd 阶段 ACTIVATION ref==0 + GPU owner 立即 free, fwd
    阶段保持 EEE-3 Phase 2 行为 (留 d2h swap 跟 iter 末 cleanup 处理)。
    """
    # **HHHH-1 修 (2026-05-29)**: collective deactivate 时 free NCCL transient buffer
    # (跟 _on_op_activate 加的 _nccl_buf__{node_id} 配对, 物理上 collective dur 内
    # 才占 GPU buffer, 完成后释放)。 用 getattr 防 mock node 缺 node_type。
    if (getattr(node, "node_type", "compute") == "comm"
            and node.op_class in ("alltoall", "allreduce", "allgather", "reducescatter")):
        _buf_id = f"_nccl_buf__{getattr(node, 'node_id', '')}"
        if _buf_id in mem_pool.objects:
            mem_pool.force_free(_buf_id, t_end)
    if node.op_class == "d2h":
        for obj_id in (node.inputs or ()):
            try:
                mem_pool.swap(obj_id, TensorOwner.HOST, t_end)
            except KeyError:
                pass
            except MemoryAllocError:
                # YYY (2026-05-28): host capacity 满, swap 失败时 silent skip
                # (跟 d2h 在 GPU 端 release_ref 行为分开 — 即使 host 满, 仍要
                # release GPU 端 ref count 让其它路径 progress)。 此时 obj 留 GPU,
                # 用户能从 dashboard tooltip 看到 act_* 累 + host_mem 撞 cap, 自行
                # 调小 strategy。
                pass
            mem_pool.release_ref(obj_id, t_end)
        return
    if node.op_class == "h2d":
        for obj_id in (node.inputs or ()):
            mem_pool.release_ref(obj_id, t_end)
        return
    # 普通 op: release_ref inputs (ref=0 + transient + GPU owner → free)
    for obj_id in (node.inputs or ()):
        mem_pool.release_ref(obj_id, t_end)
        # FFF-A + RRR (2026-05-28): bwd / recompute 阶段 ACTIVATION + ref==0 + GPU
        # → 立即 free。 跟 PyTorch autograd 一致 — bwd 用完 activation 即弃,
        # recompute pass 跑完 (= 紧接着 bwd 消费) 也即弃。
        # **RRR 加 recompute phase**: 之前 FFF-A 只 cover bwd phase, recompute pass
        # output (重 alloc 同 fwd obj_id) 不被 free → 65 GB recompute act 累 GPU
        # 撞 cap, 这是 DSV3-Paper × Atlas pp=1 z=2 sublayer 没 offload 时 HBM 容量
        # lane 持续上升不下降的真因 (用户截图)。
        # 不影响 PARAM_SHARD / OPTIM_STATE 跨 iter 持久语义 (它们 tensor_type 不同),
        # 不影响 fwd 阶段非 recompute-eligible ACTIVATION (EEE-3 Phase 2 防 silent fail)
        if node.phase in ("bwd", "recompute"):
            obj = mem_pool.objects.get(obj_id)
            if (obj is not None
                and obj.ref_count <= 0
                and obj.tensor_type == TensorType.ACTIVATION
                and obj.owner == TensorOwner.GPU):
                mem_pool.force_free(obj_id, t_end)
        # KKK-1 (2026-05-28): fwd 阶段 + ACTIVATION + ref=0 + GPU + recompute_eligible
        # → 立即 free。 跟 PyTorch gradient checkpoint 一致 — sublayer selector 内 op
        # (rmsnorm/swiglu) 的 activation 跑完即弃, bwd 通过 _emit_recompute_real
        # emit 的 recompute pass node 重 alloc 同 obj_id。 其它 op (MoE/MLA/gemm 不在
        # selector) 仍持有 (autograd graph 给 bwd 用)。 不开 recompute (selector 空)
        # 时 obj.extras["recompute_eligible"]=False, 此分支不触发, 跟 EEE-3 Phase 2
        # 一致 (fwd ACTIVATION 留 iter 末 force_cleanup_transient)。
        elif node.phase == "fwd":
            obj = mem_pool.objects.get(obj_id)
            if (obj is not None
                and obj.ref_count <= 0
                and obj.tensor_type == TensorType.ACTIVATION
                and obj.owner == TensorOwner.GPU
                and obj.extras.get("recompute_eligible", False)):
                mem_pool.force_free(obj_id, t_end)
    # **LLL-2D + RRR 修 (2026-05-28)**: KKK-1 只扫 inputs (release_ref 触发的 ref=0),
    # 但 fwd/recompute op output 自己 alloc 时 ref=0, 如果没下游 consumer add_ref,
    # ref 一直 0 没机会触发 release_ref → KKK-1 free 不到。 扫 outputs 兜底:
    # - fwd phase + recompute_eligible: 跟 PyTorch ckpt 一致, segment 内 op 跑完即弃
    # - recompute phase: recompute pass 跑完, output 给紧接着的 bwd 消费; 若 bwd
    #   还没 activate add_ref, output ref=0 → RRR free。 真实 PyTorch recompute
    #   是 sync (bwd 紧贴 recompute), simulator 可能让 recompute 提前 batch fire,
    #   这里 output ref=0 + GPU + ACTIVATION → 立即 free 防累。
    # 用 getattr 兼容测试 fake node (没 outputs 属性)。
    _phase = getattr(node, "phase", None)
    if _phase in ("fwd", "recompute"):
        for obj_id in (getattr(node, "outputs", None) or ()):
            obj = mem_pool.objects.get(obj_id)
            if (obj is not None
                and obj.ref_count <= 0
                and obj.tensor_type == TensorType.ACTIVATION
                and obj.owner == TensorOwner.GPU):
                # fwd 阶段要 recompute_eligible 才 free (防 layer-boundary 误 free);
                # recompute 阶段一律 free (recompute pass 都是 transient)
                if _phase == "recompute" or obj.extras.get("recompute_eligible", False):
                    mem_pool.force_free(obj_id, t_end)
    # **HHHH-3 修 (2026-05-29)**: ZeRO-3 `reshard_after_forward=True` —
    # last layer compute (per phase) 完成时 free PARAM_FULL (`param_full_layer_weights`)
    # 模拟 PyTorch FSDP 把 PARAM_FULL 降级回 PARAM_SHARD (BBB-P1 hook 的 lifecycle 版)。
    # 不影响 PARAM_SHARD obj (它不在 mem_pool 里, 由 static_bytes baseline 跟踪)。
    if (layer_last_compute_id is not None
            and _phase in ("fwd", "bwd")
            and getattr(node, "node_type", "compute") == "compute"):
        _nid = getattr(node, "node_id", "")
        _layer = _layer_idx_from_node_name(_nid)
        if _layer is not None and layer_last_compute_id.get((_layer, _phase)) == _nid:
            _param_full_id = f"L{_layer}/param_full_layer_weights"
            if _param_full_id in mem_pool.objects:
                mem_pool.force_free(_param_full_id, t_end)


def _build_layer_last_compute_id(dag) -> dict:
    """**BBB-P1 (2026-05-27)**: 预扫每 (layer, phase) 的 last compute op id。
    用于 ZeRO-3 AG release 时机 — full weight 持到本 layer same-phase 全部
    compute 完成才能 reshard 释放。

    Returns: dict[(layer_idx, phase) → node_id], phase ∈ {"fwd", "bwd"}。
    """
    last: dict = {}
    for nid, node in dag.nodes.items():
        if node.node_type != "compute":
            continue
        if node.phase not in ("fwd", "bwd"):
            continue
        layer = _layer_idx_from_node_name(nid)
        if layer is None:
            continue
        last[(layer, node.phase)] = nid
    return last


# v2 stream kind → v1 stream string（兼容 v1 metrics 跟 dashboard）
# **TT 修 (2026-05-27)**: "copy" 旧 map 'other' 是 bug — v1/v2 timeline 都
# 有 "copy" lane (dashboards{,_v2}/timeline.py:45 `"copy": "H2D / D2H (offload)"`),
# 旧 mapping 让 H2D/D2H op 都流到 "other" lane, 让 H2D/D2H lane 空 (用户截图:
# H2D 利用率 65% 但 lane 没 op)。 改 "copy" → "copy" 保留 stream label,
# 让 timeline 正确分 lane。 host_dispatch 没有专属 lane, 仍归 "other"。
_V2_TO_V1_STREAM: dict[StreamKind, str] = {
    "tensorcore": "tensorcore",
    "flash_attn": "flash_attn",
    "vector": "vector",
    "comm": "comm",
    "copy": "copy",             # TT 修: 保留 copy stream label 让 H2D/D2H lane 能找到 op
    "host_dispatch": "other",   # 没专属 lane, 归 other
}


def _v2_stream_to_v1(kind: StreamKind) -> str:
    return _V2_TO_V1_STREAM.get(kind, "vector")


def _earliest_stream_avail(
    node: DagNode,
    stream_avail: dict[StreamId, float],
) -> float:
    """算 node 进 stream 时刻（含 FA mutex）。

    独占规则：
    - compute node (tensorcore/flash_attn/vector): 用 rank_set 第 1 个 rank
      - FA 占 tensorcore + vector + flash_attn 三 stream
      - cube 跟 vector 互不阻塞，但都跟 FA 互斥
    - copy stream node (h2d/d2h, B21): 独立 PCIe stream, 跟 compute/comm 都独立
    - comm node：rank_set 内所有 rank 的 comm stream 取 max
      - prefetch comm (zero3_ag) 走 comm_prefetch channel; inline 走 comm
    """
    if not node.rank_set:
        return 0.0

    # **B21**: copy stream (h2d/d2h offload) 独立 PCIe 通道, 跟 node_type 无关
    if node.stream_kind == "copy":
        # PCIe is per-rank exclusive; node.rank_set 通常单 rank (rep_rank)
        r = next(iter(node.rank_set))
        return stream_avail[StreamId(r, "copy")]

    if node.node_type == "compute":
        r = next(iter(node.rank_set))
        kind = node.stream_kind
        if kind == "flash_attn":
            # FA 占 cube + vector + FA 三 stream，取 max
            return max(
                stream_avail[StreamId(r, "flash_attn")],
                stream_avail[StreamId(r, "tensorcore")],
                stream_avail[StreamId(r, "vector")],
            )
        if kind in ("tensorcore", "vector"):
            # cube / vector 跟 FA 互斥
            return max(
                stream_avail[StreamId(r, kind)],
                stream_avail[StreamId(r, "flash_attn")],
            )
        # host_dispatch：单独 stream，无 mutex
        return stream_avail[StreamId(r, kind)]
    else:  # comm node
        # **B2 修正 (Phase F++)**: comm 加 per-rank mutex (NIC 物理只有 1 根线)。
        # **但区分 prefetched vs inline comm**: prefetched comm (ZeRO-3 AG, p2p)
        # 走独立逻辑 channel (现实中 NCCL/HCCL 有 multiple streams) → 用 "comm_prefetch"
        # virtual stream; inline comm (a2a/AR/RS) 走 "comm" stream。
        # 这样 60 个 AG 自己串行不阻塞 inline a2a。
        # 跟 _advance_stream_avail 配套。
        #
        # **A5 hot fix (2026-05)**: 仅用 rank_set 第 1 个 rank 做 stream_avail key
        # —— 物理事实: single-stage simulator 只跟踪 rep_rank 视角, 任何 collective
        # 在 simulator 内是同步事件 (NCCL group 一次跑一个 in-order), rank_set
        # 内所有 rank 的 comm stream_avail 同步推进。之前 max(... for r in
        # rank_set) 在 pp=1 dp=8192 case 上每 comm node iterate 8192 次 dict
        # lookup, 7307 node × 8192 = 60M ops, single sim 50s 中 49s 全在这里。
        # 改一次 lookup 后预期 sim 50s → ~1s (50× 加速)。
        if not node.rank_set:
            return 0.0
        is_prefetch = bool(node.extras.get("prefetch", False)) or node.op_class == "p2p"
        kind = "comm_prefetch" if is_prefetch else "comm"
        r = next(iter(node.rank_set))
        return stream_avail[StreamId(r, kind)]


def _advance_stream_avail(
    node: DagNode,
    stream_avail: dict[StreamId, float],
    t_end: float,
) -> None:
    """推进 node 占用的所有独占 stream 到 t_end。

    **FA mutex 物理语义**（修正 Phase B 过度阻塞）：
    - cube 跟 vector 是独立硬件单元 → 可以并发跑（同 rank）
    - FA warpgroup 占用 cube + vector 两个单元 → FA 跑期间 cube/vec 都不能跑
    - 所以：FA 启动 check (cube_avail, vec_avail, fa_avail) + 推三个；
            cube 启动 check (cube_avail, fa_avail) + 只推 cube_avail；
            vector 启动 check (vec_avail, fa_avail) + 只推 vec_avail。
    旧实现 cube/vec 也推 fa_avail → vec 跟 cube 互相 block，物理错（修复后
    test_two_hbm_users_concurrent_stretch_2x 才能验证 HBM contention）。
    """
    if not node.rank_set:
        return

    # **B21**: copy stream 跟 node_type 无关, 单独推 PCIe channel
    if node.stream_kind == "copy":
        r = next(iter(node.rank_set))
        stream_avail[StreamId(r, "copy")] = t_end
        return

    # **H2 修 (2026-05)**: 用 max() 防御 — H1 后会两次推 stream_avail
    # (activate 推 nominal_end, deactivate 推 actual_end)。 一般 actual ≥ nominal
    # (contention stretch), 但浮点 / 边界情形可能让 actual 略 < nominal, 用 max
    # 保证 stream_avail 单调不回退。
    if node.node_type == "compute":
        r = next(iter(node.rank_set))
        kind = node.stream_kind
        if kind == "flash_attn":
            # FA 占 cube + vector + FA 三个 stream
            for k in ("flash_attn", "tensorcore", "vector"):
                key = StreamId(r, k)
                cur = stream_avail.get(key, 0.0)
                if t_end > cur:
                    stream_avail[key] = t_end
        else:
            # cube / vector / host_dispatch：只推自己
            key = StreamId(r, kind)
            cur = stream_avail.get(key, 0.0)
            if t_end > cur:
                stream_avail[key] = t_end
    else:  # comm node
        # **B2 修正 (Phase F++)**: 推 rank_set 内所有 rank 的 comm stream。
        # **区分 prefetched vs inline**: ZeRO-3 AG (prefetch=True) 走独立 channel
        # "comm_prefetch", 不阻塞 inline a2a/AR/RS (走 "comm")。
        #
        # **A5 hot fix (2026-05)**: 仅推 rep_rank 的 stream — 与
        # `_earliest_stream_avail` 配套, single-stage simulator 只跟踪 rep_rank
        # 视角, 不需要 advance 整 rank_set (dp=8192 时 60M dict write 操作占
        # sim 时长大头)。物理对应: 同 rank_set 内 collective 同步, 所有 rank
        # 的 stream_avail 一起被推进, 只追踪 rep_rank 等价。
        is_prefetch = bool(node.extras.get("prefetch", False)) or node.op_class == "p2p"
        kind = "comm_prefetch" if is_prefetch else "comm"
        r = next(iter(node.rank_set))
        key = StreamId(r, kind)
        cur = stream_avail.get(key, 0.0)
        if t_end > cur:
            stream_avail[key] = t_end


# ─── II-4 修 (2026-05): per-stream blocked deque, 避免 O(N²) push-back ─────
# 调研发现 fake-kimi-10T pp=1 z=3 case heap pop = 6,738,768 (vs 13268 DagNode),
# 平均每节点被 pop **508 次** (top weight grad 7000+ 次)。 根因: cube/comm stream
# 上 ready ops 排队, 每次 _advance_stream_avail 推 stream_avail, heap 顶 earliest
# 旧值 ≤ 新 t_now → pop → 算 t_stream (=新 stream_avail) > t_now → push 回。
# 每次 stream_avail 推进, 所有 blocked 同 stream node 都 pop+push 一次 → O(N²)
# overhead (3000 nodes × ~500 stream 推进 = 1.5M, 含 FA 多 stream = 6.7M).
#
# Fix: 维护 per-stream `blocked_by_stream[stream_key] = [(cp_neg, seq, nid, t_data)]`。
# step A 内 push-back 时如果 t_stream 是 dominant 阻塞 (t_stream > t_data),
# 不 heappush 回 ready, 而 append 到 blocked_by_stream[skey]。
# `_advance_stream_avail` (在 activate / deactivate 时) 推 stream_avail 后,
# 把 blocked_by_stream[各推的 key] 一次性 release 回 ready heap
# (new earliest = max(t_data, stream_avail))。 每 node pop 1-2 次, 总 pop ≈ 2N.
#
# FA op 占 3 stream, push 回 ready (老路径), 不进 blocked deque (复杂度不值)。


def _node_block_stream_key(node) -> "StreamId | None":
    """返回 node 唯一的 block stream key (单 stream block). 多 stream (FA) 返回 None
    让 caller fallback 老 push-back 路径。"""
    if not node.rank_set:
        return None
    r = next(iter(node.rank_set))
    if node.stream_kind == "copy":
        return StreamId(r, "copy")
    if node.node_type == "compute":
        if node.stream_kind == "flash_attn":
            return None   # FA 占 3 stream, 不进 blocked deque
        # cube / vector / host_dispatch 只 block 自己 + FA, FA 通常少, 用 self key
        return StreamId(r, node.stream_kind)
    # comm
    is_prefetch = bool(node.extras.get("prefetch", False)) or node.op_class == "p2p"
    return StreamId(r, "comm_prefetch" if is_prefetch else "comm")


def _node_advanced_stream_keys(node) -> list:
    """返回 _advance_stream_avail 内会推进的 stream key list, 给 II-4 release 用。"""
    if not node.rank_set:
        return []
    r = next(iter(node.rank_set))
    if node.stream_kind == "copy":
        return [StreamId(r, "copy")]
    if node.node_type == "compute":
        if node.stream_kind == "flash_attn":
            return [StreamId(r, k) for k in ("flash_attn", "tensorcore", "vector")]
        return [StreamId(r, node.stream_kind)]
    # comm
    is_prefetch = bool(node.extras.get("prefetch", False)) or node.op_class == "p2p"
    return [StreamId(r, "comm_prefetch" if is_prefetch else "comm")]


def _classify_bottleneck(
    busy_per_stream: dict[str, float], iter_time: float,
) -> str:
    """选 busy 占比最高的 stream 作 bottleneck class（兼容 v1 4 类）。"""
    if iter_time <= 0:
        return "bubble"
    top = max(busy_per_stream.items(), key=lambda kv: kv[1])
    name, busy = top
    if busy / iter_time < 0.5:
        return "bubble"
    return {
        "tensorcore": "compute_tc",
        "flash_attn": "compute_tc",   # FA 归 tensor-core bound
        "vector": "compute_vec",
        "comm": "comm_intra",         # Phase D placement 后才能区分 intra/inter
        "other": "bubble",
    }.get(name, "bubble")


# ─────────────────────── 高层入口 ───────────────────────


@dataclass
class V2RunOptions:
    """v2 simulator 运行选项，跟 v1 解耦。"""
    confidence: str = "medium"
    # Phase F：共享资源争用 fair share（HBM 是核心，PCIe/NIC 后续）
    # 默认 False 保 Phase B/D 行为不变；True 走 run_dag_with_contention 路径
    enable_hbm_contention: bool = False
    # Phase F MVP 用 max-min；Phase F 末校准时可切 demand_prop
    fair_share_mode: str = "max_min"  # or "demand_prop"
    # **WW 修 (2026-05-27)**: HBM 容量累加 — 用 caller 算的 per-layer activation
    # (=memory_model 公式给出的 bsd × ~34 × recompute_factor) 而非 op.mem_bytes/3
    # (op-level 累加会让 fake-kimi-10T 88 layer × 6+ fwd op/layer = 528+ op 各
    # +200-300 GB → 总 2.4 TB, 物理不可能)。
    # 默认 0 = 关 activation tracking (退化只画 transient buffer / d2h offload)。
    per_layer_activation_bytes: float = 0.0
    # offload 时 GPU 只持 2 layer (prefetch buffer + current); 不 offload =
    # layers_per_stage (单 mb 全持)。 caller (cli/run.py + outer_schedule.py)
    # 按 strategy.offload_activations + layers_per_stage 计算传入。
    max_concurrent_layers: int = 999_999
    # **EEE-3 修 (2026-05-27)**: per-tensor MemoryObject lifecycle 追踪 (实验性,
    # 默认关). True 时走新 hook (MemoryPool.alloc/add_ref/release_ref/swap),
    # 跟 PyTorch profiler per-tensor 粒度一致 (跟 aggregate bytes 路径并存过渡)。
    # Phase 6 (EEE-6b) 默认开 + cleanup 旧路径。
    enable_memory_lifecycle: bool = False
    # 是否 dump 每个 MemoryObject 的 lifecycle 时序到 result.memory_object_lifecycle。
    # 默认关 (数据量大: 88 layer × 50 op × per_mb ≈ 10k-50k events ≈ 1-5 MB / result),
    # debug-only 开 (e.g. 跟 PyTorch profiler 对账时)。
    dump_object_lifecycle: bool = False
    # **KKK-7 修 (2026-05-28)**: fine-grained activation offload — 给单 op output
    # > min_size_bytes 的大 ACTIVATION (MoE expert / MLA up-proj) 加 op-level
    # d2h/h2d, 减 GPU peak。 跟 PyTorch DeepSpeed selective activation offloading
    # 一致。 跟 _inject_offload_copy_nodes (layer-boundary residual_ffn offload) 互补。
    # 默认关 (experimental), 开后 DSV3-Paper pp=1 sublayer 应 fit < 96 GB cap。
    enable_fine_grained_offload: bool = False
    fine_grained_offload_min_size_bytes: float = 100e6   # 100 MB 阈值
    # **BBBB 修 (2026-05-28)**: bwd 阶段 grad_param_* 是 GRAD_SHARD, 在 ZeRO-2/3
    # 下 single die 实际只持 1/dp_size shard (PyTorch FSDP RS per-bucket/per-layer
    # 立即切, simulator 简化为 iter-末单个 dp_grad_AR 不切)。 caller (cli/run.py)
    # 按 strategy.zero_stage + attn_dp 算: z>=2 → attn_dp, 否则 1.0。 simulator
    # `_instantiate_output` GRAD_SHARD 分支用此 factor 缩 single die obj size。
    dp_shard_factor: float = 1.0
    # **HHHH-5 修 (2026-05-29)**: multi-mb in-flight activation scale。
    # PP > 1 + dualpipe 1F1B 真实 in-flight `pp/2` 个 mb 同时持 fwd activation
    # 在 GPU; simulator single-mb DAG 只算 1 mb peak, 跟 memory_model.activation_bytes
    # (含 inflight scaling) 偏低 ~pp/2 倍。 方案 A (quick fix): _instantiate_output
    # ACTIVATION size × inflight_scale (caller 按 strategy 算: dualpipe=pp/2, 1f1b=
    # max(1, pp - stage_idx))。 方案 B (彻底): outer schedule build N 个 mb DAG 并行
    # 模拟, 留 Phase G+ (~500 行)。
    # 默认 1.0 后向兼容; 大 PP + multi-mb 时 caller 传 > 1。
    inflight_scale: float = 1.0
    # **PPP 修 (2026-05-29)**: cluster-level straggler tax (跟 v1 Simulator 一致)。
    # v1 cli (Simulator._apply_straggler_tax) 默认对 iter_time 加千卡级慢卡惩罚
    # (design §1.5: tax = 0.03 + log10(n_gpus) × 0.015, 8192-GPU ≈ +8.87%), 但 v2
    # simulator (dashboard 默认) 之前没 apply → v2 iter 偏短 → MFU 偏高 ~9% (OOO
    # 用 min(1.0) cap 掩盖, 已 revert)。 PPP 让 v2 也 apply, 跟 v1 收敛。
    # 在 outer entry simulate_v2_pipelined 应用 (cluster-level, 一次), 不在 inner
    # run_dag_with_contention (避免 pp>1 per-stage 多次). 默认 True (= 真实物理);
    # 测试直调 run_dag_with_contention 不受影响 (tax 只在 outer entry)。
    enable_straggler_tax: bool = True
    # **Phase 4 (2026-05) 真实多 stage pipeline 仿真 (opt-in)**: pp>1 (且 pp≤8) 时
    # True → outer entry `simulate_v2_pipelined` 走 `build_v2_pipeline_dag` 真跑
    # 多 stage/mb DAG (跨 stage p2p + 真实流水), iter_time = 真实 pipelined span 经
    # 窗外推; False (默认) → 历史 inner 单代表 stage + 闭式 bubble 公式
    # (`_iter_dualpipe_v`)。 默认 False 保现有 pp>1 行为/校准不变, Phase 8 校准后再
    # 翻默认。 pp>8 / build 失败 → 永远 fallback 闭式 (安全垫)。
    enable_pp_multistage: bool = False
    # 真实多 stage DAG 物化的 mb 窗口 W (覆盖 warmup→steady→cooldown)。 None →
    # build_v2_pipeline_dag 默认 min(nmb, max(2,pp))。 完整 nmb 由窗内稳态外推。
    pp_multistage_window: int | None = None
    # 后续：enable_kernel_launch_overhead / enable_pcie_contention / ...


def simulate_dag(
    dag: Dag, *, opts: V2RunOptions | None = None, cluster=None,
) -> SimulationResult:
    """便利入口：按 opts 路由 Phase B / Phase F 主循环。

    cluster 仅在 enable_hbm_contention=True 时必需（用 resource_pool.from_cluster）。
    """
    opts = opts or V2RunOptions()
    if opts.enable_hbm_contention:
        if cluster is None:
            cluster = dag.rank_placement and getattr(dag.rank_placement, "_cluster", None)
        if cluster is None:
            raise ValueError(
                "enable_hbm_contention=True 需要 cluster（fair share 算 HBM 容量）"
            )
        return run_dag_with_contention(dag, cluster, opts=opts)
    return run_dag(dag, confidence=opts.confidence)


def simulate_v2(
    model, cluster: ClusterConfig, strategy: ParallelStrategy,
    *, opts: V2RunOptions | None = None,
) -> SimulationResult:
    """端到端入口：build DAG + schedule 一次性跑完。

    跟 v1 `cli/run.run_simulation` 同等粒度，但只跑 v2 路径（不调 v1 simulator）。
    Phase E 切默认时 cli/run 会按 simulator_version 路由到这里或 v1。
    """
    from llmperf.core.compute_graph_v2 import build_v2_graph
    from llmperf.models.op_model import OpModel

    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    # FFF-B1 (2026-05-28): 透传 enable_memory_lifecycle 给 build, 让 _inject_offload_copy_nodes
    # 在 lifecycle=True 时启用 dep chain backpressure (FFF-B2 加)。
    # KKK-7 (2026-05-28): 透传 enable_fine_grained_offload + min_size 给 build, 让
    # _inject_fine_grained_offload_nodes 加大 op activation offload。
    _enable_lifecycle = bool(getattr(opts, "enable_memory_lifecycle", False)) if opts else False
    _enable_fg_offload = bool(getattr(opts, "enable_fine_grained_offload", False)) if opts else False
    _fg_min_size = float(getattr(opts, "fine_grained_offload_min_size_bytes", 100e6)) if opts else 100e6
    dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                          enable_memory_lifecycle=_enable_lifecycle,
                          enable_fine_grained_offload=_enable_fg_offload,
                          fine_grained_offload_min_size_bytes=_fg_min_size)
    return simulate_dag(dag, opts=opts, cluster=cluster)


# ─────────────────────── Phase F+ helpers (Stage 1+2 时间步进) ───────────────


@dataclass
class _RunningNode:
    """active 中 node 在时间步进 fair share 里的状态(私有,plan §③)。"""
    t_start: float
    nominal_dur: float
    t_excl_done: float              # cube/fa 独占资源占用截止;memory/comm = t_start
    demand_initial: dict[str, float]  # {pool_key: initial_demand},空 dict = cube/fa-bound


# FlashAttention 物理: tensor core 做 QK^T + PV 两个大 GEMM (~87% flops),
# vector core 做 softmax/scaling/exp 等 (~13%)。本系数让 FA op 的 fa_flops
# 按物理比例拆分注入 cube + vector 两个 util pool, 不再单独显示 FA 算力 lane。
# 来源: FlashAttention-2 论文 §2.2 (https://arxiv.org/abs/2307.08691)。
_FA_CUBE_FRAC = 0.87
_FA_VECTOR_FRAC = 0.13


# ─── BB 修 (2026-05): comm bus_factor ───────────────────────────────────
# 用户要求: 互联带宽利用率口径 = **物理带宽使用量 / 物理带宽规格**
# = bus_bw / nominal_bw (而非 algo_bw / nominal_bw)。
#
# algo_bw = useful_bytes / time           (应用层 payload 吞吐)
# bus_bw  = algo_bw × correction_factor   (物理链路上真实流量)
# 不同集合算法 correction_factor 不同 (与 timeline.py `_bus_bw_factor` 同口径):
#   ring AllReduce: 2(N-1)/N  (≈ 2, 每 byte 走 ring 2 hop)
#   AllGather:      (N-1)/N   (≈ 1)
#   ReduceScatter:  (N-1)/N
#   AllToAll:       (N-1)/N
#   broadcast/p2p:  1
_BUS_FACTOR_OPS: dict[str, str] = {
    "allreduce":     "2*(N-1)/N",
    "allgather":     "(N-1)/N",
    "reducescatter": "(N-1)/N",
    "alltoall":      "(N-1)/N",
    "broadcast":     "1",
    "p2p":           "1",
}


def _bus_factor(op_class: str, n_ranks: int) -> float:
    """返回 (op_class, n_ranks) 的 bus_factor。

    跟 dashboards.timeline._bus_bw_factor 同口径, 让 lane util 跟 tooltip
    "bus 利用率" 公式一致 (都用 bus_bw / nominal_bw)。
    """
    if n_ranks <= 1:
        return 1.0
    formula = _BUS_FACTOR_OPS.get(op_class, "1")
    if formula == "2*(N-1)/N":
        return 2.0 * (n_ranks - 1) / n_ranks
    if formula == "(N-1)/N":
        return (n_ranks - 1) / n_ranks
    return 1.0


def _build_shared_demand(
    node: DagNode, rm,
) -> tuple[dict[str, float], dict[str, float]]:
    """从 node.work_demand 构造 ResourceManager 的 (demand, util_extra) 双 dict。

    **demand** (走 fair share + drain, 单位 = bytes-volume for drain accounting):
      - HBM/PCIe/tier_link: `nominal_dur × pool.capacity` convention(=volume bytes,
        非字面 bytes), 单 user drain = nominal_dur, N concurrent drain = N × nominal
      - HBM/PCIe: 仅 memory-bound op (`primary in {hbm, vector}`) 注入(保留
        现有 contention 语义, 不破坏 17 个测试)
      - tier_link: 所有 comm op 按 tier_bytes 注入
      - cube/vector: 注入算力 demand `flops / dur`(util_only_pools 标记,
        不参与 drain, 仅 record_utilization 用)

    **util_extra** (旁路, 仅 record_utilization 累加, 单位 = throughput rate):
      - HBM: **所有** 有 hbm_bytes>0 的 op 注入 `max(R, W) / dur` (匹配 op_utilization
        的 MBU 公式 = max(R,W) / (dur × cap)。 hbm_bytes 通常是 R+W, 用
        `extras["mem_read_bytes"]` / `["mem_write_bytes"]` 当可用; 否则 fallback
        `hbm_bytes / 2 / dur` (假定 R≈W)。包括 memory-bound op —— 它们走 demand
        路径的 `dur×cap` 是 bytes-volume(给 drain 用), 不是 throughput rate,
        record_utilization 现已对 drain-volume pool skip demand 求和, 改用 util_extra。
      - PCIe: 同理 (`pcie_bytes / dur`, 无 R/W 拆分)
      - tier_link: 同理 (`_bytes / dur`)

    **D14 修(2026-05)**: vector op MBU 50% 但 timeline HBM lane 0% 的 bug ——
    根因是 demand[hbm] = `dur × cap` (bytes-volume) 但 record_utilization 旧实现
    把它当 rate 求和导致 util = dur ≈ 0。fix: util_extra 始终注入 rate-units 真实带宽,
    record_utilization 对 drain-volume pool (hbm/pcie/tier_link) 只看 util_extra。

    **FA 拆分**: `fa_flops` 按 87:13 拆给 cube + vector(FlashAttention 物理),
    不再注入 fa pool, FA 算力 lane 自动跳过(`_build_lane_order` 阈值过滤)。
    """
    demand: dict[str, float] = {}
    util_extra: dict[str, float] = {}
    bytes_remaining: dict[str, float] = {}    # P 修 (2026-05): HBM/PCIe drain bytes
    primary = node.primary_resource or ""
    wd = node.work_demand
    dur = max(node.duration, 1e-12)

    # HBM drain demand (rate, P 修 2026-05): memory-bound op + comm node (N 修)。
    # **N 修**: 加 "tier" primary 让 comm 节点也进 HBM fair share。
    # **P 修 (2026-05)**: HBM demand 单位改 **rate** (= bytes/dur), 配套 ResourceManager
    # `compute_shares` 用 `cap_by_demand=True` 真 max-min, 让 fair share 不 over-stretch:
    # 例: 2 个 200 GB/s comm + 4 TB/s HBM → 各 satisfy 拿 own rate 不 stretch
    # (旧 bug: cap/N 强分让各 op 错误 stretch ~N×)。
    # drain 仍用 bytes (经 `bytes_remaining` 单独追踪), 单 user case 数学等价
    # (drain = bytes/cap = nominal_dur), 多 user low-rate case 不再 stretch。
    # cube/fa primary 仍排除 (B 三修): cube/fa drain 由 t_excl_done 管。
    if wd.hbm_bytes > 0 and primary in ("hbm", "vector", "tier"):
        demand["hbm"] = wd.hbm_bytes / dur          # rate (P 修)
        bytes_remaining["hbm"] = wd.hbm_bytes       # bytes (drain 追踪, P 修)

    # PCIe drain demand (rate, P 修): H2D/D2H copy node
    if wd.pcie_bytes > 0 and "pcie" in rm.pools:
        demand["pcie"] = wd.pcie_bytes / dur
        bytes_remaining["pcie"] = wd.pcie_bytes

    # ── util_extra (rate-units throughput, for record_utilization) ──
    # **D14 修**: 始终注入 (不再 skip memory-bound op), 让 HBM lane 真实反映
    # MBU 数值, 不再 0%。
    if wd.hbm_bytes > 0 and "hbm" in rm.pools:
        # MBU 公式 = max(R, W) / (dur × cap)。优先用 extras 分离 R/W;
        # 否则 fallback hbm_bytes / 2 (假定 R≈W 对称, 大多数 op 成立)。
        mem_r = node.extras.get("mem_read_bytes") if node.extras else None
        mem_w = node.extras.get("mem_write_bytes") if node.extras else None
        if mem_r is not None and mem_w is not None:
            mem_critical = max(float(mem_r), float(mem_w))
        else:
            mem_critical = wd.hbm_bytes / 2.0
        util_extra["hbm"] = mem_critical / dur

    if wd.pcie_bytes > 0 and "pcie" in rm.pools:
        util_extra["pcie"] = wd.pcie_bytes / dur

    # tier_link drain demand (bytes-volume): **D21 (2026-05) 不同拓扑互不干扰**
    #
    # 旧 (D16): hier comm 把所有 spanned tier 都填 demand → _time_to_drain 取 max
    # 让 op 必须在每个 tier pool 上都 drain 完。 副作用: 不同 tier 上的 contention
    # **跨 tier 干扰** —— 比如 inter_superpod 上的 op 因为 switch_64 pool 有别人
    # 在跑而被拖慢, 物理上 switch_64 跟 inter_superpod 是独立硬件不该互相干扰。
    #
    # 修 (D21): **只 scope (resolved tier, 物理瓶颈) 进 demand**, 其它 spanned
    # tier 进 util_extra (display only, 不参与 drain)。
    # 物理理由:
    # - comm_model.estimate 已经按 scope tier 算 nominal_dur (scope 是算法物理
    #   bottleneck), drain 时间只该受 scope tier contention 影响
    # - inner tier 仍承载流量 (D16 spanned tier_bytes 反映这点), util_extra 让
    #   timeline tier_link lane 显示有色块, 但不算进 drain 数学
    # 效果: switch_64 pool 拥堵不再 stretch inter_superpod_8192 scope 的 AR;
    # 不同 scope 的 ops 互不干扰 (用户要求)。
    scope_tier = (
        node.extras.get("v2_resolved_scope")
        or node.extras.get("scope")
        if node.extras else None
    )
    # **BB 修 (2026-05)**: 互联带宽 util 改用 bus_bw 口径 (= algo_bw × bus_factor)。
    # 用户要求: util = 物理带宽使用量 / 物理带宽规格 = bus_bw / nominal_bw。
    # bus_factor 跟 op_class + n_ranks 联动 (ring AR ≈ 2, AG/RS/A2A ≈ 1)。
    # 不动 demand[pool_key] (drain 用 nominal_dur×cap convention 跟 bytes 数值无关)。
    n_ranks = int(node.extras.get("n_ranks", 1) or 1) if node.extras else 1
    bus_factor = _bus_factor(node.op_class or "", n_ranks)
    for tier_name, _bytes in wd.tier_bytes.items():
        pool_key = f"tier_link:{tier_name}"
        if pool_key not in rm.pools or _bytes <= 0:
            continue
        # **D21 + D23 (2026-05)**: 只 scope tier 进 demand (drain) **和** util_extra
        # (display)。 物理对应: 该 op 主要跑在 scope tier (comm_model 算 nominal_dur
        # 用的 tier, algorithm bottleneck), 其它 spanned inner tier 只是物理 transit
        # 不该算 BW 占用。
        # D23: 不再给 spanned inner tier 填 util_extra — 避免 transit tier 累积多 op
        # contribution 显高 util (用户反馈: switch_64 lane 100% 但 visible 是 inter_
        # superpod scope op, 不该污染 switch_64 显示)。
        if tier_name == scope_tier:
            demand[pool_key] = node.duration * rm.pools[pool_key].capacity
            # **BB 修**: util_extra 用 bus_bytes / dur (物理带宽使用量)
            util_extra[pool_key] = (_bytes * bus_factor) / dur

    # ── 算力逻辑池(cube / vector) + FA 按 87:13 拆分到 cube + vector ─
    # B 三修微调: FA 不再单独 pool, fa_flops 按物理拆给 cube(87%, gemm)+
    # vector(13%, softmax) → FA 算力 lane 自动消失
    cube_flops = getattr(wd, "cube_flops", 0.0)
    vector_flops = getattr(wd, "vector_flops", 0.0)
    fa_flops = getattr(wd, "fa_flops", 0.0)
    cube_total = cube_flops + fa_flops * _FA_CUBE_FRAC
    vector_total = vector_flops + fa_flops * _FA_VECTOR_FRAC
    if cube_total > 0 and "cube" in rm.pools:
        demand["cube"] = cube_total / dur
    if vector_total > 0 and "vector" in rm.pools:
        demand["vector"] = vector_total / dur

    return demand, util_extra, bytes_remaining


# 算力 demand 仅供 record_utilization 用, 不参与 _time_to_drain max
# (否则会被 demand=flops/dur cap drain 时间, 让 cube-bound op 完成时间错误)。
# 注:fa 保留在 _COMPUTE_POOL_KEYS 防 mock 测试节点用 fa_flops 时 drain skip
# (即使本路径 _build_shared_demand 不再注入 fa demand)。
_COMPUTE_POOL_KEYS = frozenset({"cube", "vector", "fa"})


def _excl_dur(node: DagNode) -> float:
    """cube/fa 独占资源占用截止时长。memory/comm node 立即可 done (=0)。

    MVP 粗略:cube/fa primary_resource 用 nominal duration;其他 = 0。Phase F++
    精确化:从 OpEstimate 拆出 t_flops 部分(roofline 内部)。
    """
    primary = node.primary_resource or ""
    if primary in ("cube", "fa"):
        return node.duration
    return 0.0


def _time_to_drain(
    rn: _RunningNode,
    shares: dict[str, float],
    remaining: dict[str, float],
    bytes_remaining: dict[str, float] | None = None,
) -> float:
    """node 在所有 demand 资源上 drain 完所需 dt。

    `max(remaining[res] / share[res] for res in rn.demand_initial)` —— node 必须
    在每个 pool 上都 drain 完。cube/fa-bound demand={} → max 退化为 0(立即 done),
    实际完成只受 `t_excl_done` 制约。

    **B 三修(2026-05)**: skip 算力 pool key(cube/vector/fa)— 它们的 demand
    仅供 `record_utilization` 显示算力利用率, 不应 cap drain 时间(否则 cube-bound
    op 完成时间被错误地按 cube fair-share 推算)。物理对应: cube engine 不是
    "drain bytes" 模型, 而是固定时长内消耗算力, drain 由 `t_excl_done` 管。

    **P 修 (2026-05)**: `bytes_remaining` 注入时, HBM/PCIe 等 resource 用
    bytes_remaining (不是 active.remaining), 因为 active demand 是 rate 单位
    (跟 cap 同, 用于 cap_by_demand fair share)。

    相对阈值 `< initial * 1e-9` 视为 0(浮点稳定)。
    """
    if not rn.demand_initial:
        return 0.0
    max_t = 0.0
    br = bytes_remaining or {}
    for res, init_demand in rn.demand_initial.items():
        if res in _COMPUTE_POOL_KEYS:
            continue  # 算力 demand 仅 record_util, 不参与 drain
        share = shares.get(res, 0.0)
        # P 修: HBM/PCIe 等用 bytes_remaining (跟 active rate demand 分开追踪)
        if res in br:
            rem = br[res]
            # bytes 单位用绝对小阈值
            if rem <= 1e-3:
                continue
        else:
            rem = remaining.get(res, 0.0)
            if rem <= init_demand * 1e-9:
                continue  # 这个资源已 drain 完
        if share <= 0:
            return float("inf")  # 资源 share=0(无 active 在此 pool?) → drain 不动
        t = rem / share
        if t > max_t:
            max_t = t
    return max_t


# ─────────────────────── Phase F+:时间步进 + fair share 路径 ───────────────


def run_dag_with_contention(
    dag: Dag,
    cluster,
    *,
    opts: V2RunOptions | None = None,
) -> SimulationResult:
    """Phase F+:event-driven 时间步进 + fair share。

    与 Phase B `run_dag` 区别:
    - Phase B:node duration 直接用 nominal(无 contention 上限)
    - Phase F+:每 slice 用 ResourceManager.compute_shares 算 active node 在
      hbm/pcie/tier_link pool 上的 fair share;duration 由 drain 时间决定(与
      stream_avail 独占资源占用截止 `t_excl_done` 取 max)

    与旧 MVP「启动时算 stretch」区别:
    - 旧:concurrent N 启动时固定 → 顺序依赖、低估争用、不支持 NIC fair share
    - 新:每 slice 重算 → N 中途变化精化(node 加入/退出 active set 时 share
      重分);多 pool(hbm + outer tier_link)同时支持
    - 数学**等价** single-user / N 全程并发 case(常见 test 不破)

    **demand 单位**:`nominal_dur × pool.capacity`(见 `_build_shared_demand`
    docstring)。**MVP 简化**:cube/fa-bound op demand={} 不占 fair share
    (Phase F++ 用 OpEstimate 拆 t_flops/t_mem 后补)。

    见 `plans/v2-bug-plan-deep-wozniak.md` §③ 实施详细方案。
    """
    from llmperf.core.resource_pool import FairShareMode, ResourceManager

    opts = opts or V2RunOptions()
    mode = (FairShareMode.DEMAND_PROPORTIONAL if opts.fair_share_mode == "demand_prop"
            else FairShareMode.MAX_MIN)
    rm = ResourceManager.from_cluster(cluster, mode=mode)

    # ── 状态 ──
    done: dict[str, float] = {}
    stream_avail: dict[StreamId, float] = defaultdict(float)
    # **G-B (2026-05): critical path heap 优先**
    # heap = (earliest_start, -critical_path_remaining, tiebreak_seq, node_id):
    # 同 earliest 时, cp 大的 (路径长接近 sink) 先 pop, 让关键路径 op 抢 stream,
    # 减少 critical path stretch。
    cp = _compute_critical_path(dag)
    ready: list[tuple[float, float, int, str]] = []
    running: dict[str, _RunningNode] = {}
    # **II-4 修 (2026-05)**: per-stream blocked queue, 避免 O(N²) push-back
    # (见 _node_block_stream_key docstring). key = StreamId, value = list of
    # (cp_neg, seq, nid, t_data). _advance_stream_avail 后由 caller 显式调
    # _release_blocked() 把队列里 node 重新 push 回 ready heap。
    blocked_by_stream: dict[StreamId, list[tuple[float, int, str, float]]] = defaultdict(list)
    seq = 0
    t_now = 0.0
    iter_time = 0.0
    timeline: list[TimelineEntry] = []
    breakdown_dur: dict[str, float] = defaultdict(float)

    # **EEE-6c (2026-05-29)**: 旧 aggregate-bytes 路径已删, 这里只留 lifecycle 路径
    # 还需要的 state。 `layer_last_compute_id` 给 HHHH-3 ZeRO-3 reshard hook
    # (_on_op_deactivate 在 last layer compute 时 free PARAM_FULL) 用。
    # (旧 aggregate 的 layer_last_bwd_id / layer_fwd_act_sum / layer_first_fwd_seen
    #  / layer_weight_held + `_build_layer_last_bwd_id` helper 随 aggregate 一起删。)
    layer_last_compute_id = _build_layer_last_compute_id(dag)
    occupied_bytes_delta = 0.0   # GPU 相对 baseline 0 的累加 delta (bytes)
    host_bytes_delta = 0.0       # Host 内存累加 delta (DDD)
    memory_occupancy_history: list = []   # list of (t0, t1, gpu_delta_bytes)
    host_memory_history: list = []        # list of (t0, t1, host_delta_bytes) (DDD)
    # **VVV 修 (2026-05-28)**: 跟 memory_occupancy_history 同 index 平行, 每元素是
    # dict[label, bytes] (act_*/param_*/grad_*/grad_act_*/other 5 类), dashboard
    # tooltip 用 top 3 显示让 hover 任何时刻可看累积分布
    memory_occupancy_breakdown: list = []
    # 上次记录的 breakdown snapshot, _record_mem_segment helper 用 (避免 重复 collect)
    _last_breakdown_snapshot: dict = {}
    _mem_prev_t = 0.0
    _host_prev_t = 0.0
    _per_layer_act = float(opts.per_layer_activation_bytes)

    # **EEE-3 修 (2026-05-27 / 28)**: per-tensor MemoryPool 路径 (实验性, 默认关).
    # enable_memory_lifecycle=True 时旁路跟踪每个 tensor lifecycle, 用 mem_pool.used_bytes
    # 当 snapshot 写 memory_occupancy_history (覆盖旧 delta 路径)。
    # **EEE-3 Phase 2**: OOM yield retry + 死锁防御 — activate 时若 raise
    # MemoryAllocError, 把 op 推到 `mem_blocked` heap (不进 running), 等其它 op
    # deactivate 释放内存后 release 1 个 max-cp 节点回 ready。 一轮 ready 全失败
    # + running 空 + ready 空 → 真死锁 raise RuntimeError。
    _enable_lifecycle = bool(getattr(opts, "enable_memory_lifecycle", False))
    # **Phase 5 (2026-05)**: per-die 显存池 facade (每 stage_idx 一池, HBM+host)。
    # pp=1 / 单代表 stage → 1 池 (零回归); 真实多 stage DAG → 各 die 独立显存 + OOM。
    _mem_pool: "_PerDieMemory | None" = _PerDieMemory(cluster) if _enable_lifecycle else None
    # BBBB (2026-05-28): dp_shard_factor 用于 grad_param_* shard size (z>=2 切 attn_dp)
    _dp_shard_factor = float(getattr(opts, "dp_shard_factor", 1.0))
    # **HHHH-5 修 (2026-05-29)**: inflight_scale 用于 multi-mb fwd activation peak
    # (PP>1 1F1B / dualpipe 真实持 pp/2 个 mb 同时, single-mb DAG 偏低)。 caller
    # (cli/run.py) 按 strategy 算: dualpipe → max(1, pp/2); 1f1b → max(1, pp - stage);
    # 其它 → 1.0。 默认 1.0 不破现有路径。
    _inflight_scale = float(getattr(opts, "inflight_scale", 1.0))
    _lifecycle_log: list = []   # (obj_id, t_alloc, t_free, size, type, owner)
    # **EEE-3 Phase 2**: mem-blocked heap (cp_neg, seq, nid) 按 critical path 排
    mem_blocked: list[tuple[float, int, str]] = []
    # **QQQ 修 (2026-05-28)**: OOM 状态 partial state, deadlock 时 main loop break 后
    # finalize 阶段把这个 merge 到 result.breakdown, 让 caller (dashboard) 检测 OOM
    # 标记继续画 lifecycle 路径 timeline (而非 fallback aggregate-bytes), 便于用户
    # 观察 OOM 时哪些 obj 累 GPU。
    _oom_partial_state: dict[str, float] = {}

    def _release_mem_blocked() -> None:
        """deactivate 后调: pop 1 个 max-cp mem-blocked 节点放回 ready heap
        (heap 内 cp_neg 最小 = critical path 最大 = 关键路径优先)。 让下轮 step A
        retry alloc (此时其它 op 已释放, 可能能 fit)。"""
        if not mem_blocked:
            return
        cp_neg, q_seq, q_nid = heapq.heappop(mem_blocked)
        heapq.heappush(ready, (t_now, cp_neg, q_seq, q_nid))

    def _release_blocked(stream_keys) -> None:
        """**II-4 (2026-05)**: 推 stream_avail 之后, 释放 blocked 队列**最高 cp**
        node 放回 ready heap (stream 一次只能跑 1 op; G-B critical path 优先)。

        关键: 只 release 1 个 (heap top, cp_neg 最小 = cp 最大 = critical path
        最长), 不是全队列 — 因为同 stream N 个 op 排队, 当前 advance 只让一个能
        activate。 全队列 release 会让 N-1 个 push 回 ready 又 push 回 blocked →
        O(N²) cycle (跟 push-back ready 等价, II-4 无效)。

        用 heapq 取 min cp_neg = max cp 保持 G-B critical path tiebreak (跟 ready
        heap key 一致), iter_time 跟修前等价 (FIFO list.pop(0) 会破坏 cp 序让
        iter +15% drift)。

        new_earliest = max(t_data, stream_avail[key])。 后续 cp 大的优先由 ready
        heap key 仲裁。
        """
        nonlocal seq
        for skey in stream_keys:
            queue = blocked_by_stream.get(skey)
            if not queue:
                continue
            # heappop: 取 min cp_neg (= max cp) — 保持 G-B critical path tiebreak
            cp_neg, q_seq, q_nid, q_t_data = heapq.heappop(queue)
            if not queue:
                del blocked_by_stream[skey]
            cur_avail = stream_avail.get(skey, 0.0)
            new_earliest = max(q_t_data, cur_avail)
            heapq.heappush(ready, (new_earliest, cp_neg, q_seq, q_nid))

    for nid in dag.entry_ids:
        heapq.heappush(ready, (0.0, -cp.get(nid, 0.0), seq, nid))
        seq += 1

    while ready or running:
        # ── A. 把 t_start <= t_now 的 ready node 全 activate 进 running ──
        while ready and ready[0][0] <= t_now:
            _, _neg_cp, _seq, nid = heapq.heappop(ready)
            node = dag.nodes[nid]
            t_data = max((done[d] for d in node.deps), default=0.0)
            t_stream = _earliest_stream_avail(node, stream_avail)
            t_start = max(t_data, t_stream, t_now)
            # **II-4 修 (2026-05)**: 浮点 tolerance 防 t_start == t_now 边界
            # 误判 (e.g. t_start=3.5170000001, t_now=3.517 因浮点 round-off > True),
            # node 进 blocked 但 stream_avail 跟 t_now 一致 → 死锁 (没 future
            # advance 触发 release)。 用 EPS=1e-12 让 == 边界算 activate, > EPS
            # 真有差距才 block。
            _EPS = 1e-12
            if t_start > t_now + _EPS:
                # stream-dominant block 进 blocked_by_stream 避免 O(N²) push-back.
                # condition `t_stream > t_now + EPS`: stream 实际阻塞 (不是 t_now).
                # 用 `t_stream > t_now` 而非 `> t_data` 因为 weight grad 这种 case
                # 常 t_stream == t_data == prev op end → 用 t_data 判据让大多 stream
                # block 走 push-back 老路径 (II-4 效果归零)。 stream-block 进 blocked,
                # 数据 dep 已经 done 也无所谓 (t_data 在 release 时 max).
                # FA 类 (skey=None): 多 stream block, push 回 ready (老路径)。
                # data-only block (t_stream <= t_now < t_data): push ready 也 OK
                # (data done 后 t_data 不变, 不 cycle)。
                skey = _node_block_stream_key(node)
                if skey is not None and t_stream > t_now + _EPS:
                    # heappush 保 heap invariant, release 时 heappop 取 max cp
                    heapq.heappush(
                        blocked_by_stream[skey],
                        (-cp.get(nid, 0.0), seq, nid, t_data),
                    )
                    seq += 1
                    continue
                # data-only / FA: push 回 ready (老路径)
                heapq.heappush(ready, (t_start, -cp.get(nid, 0.0), seq, nid))
                seq += 1
                continue
            # t_start <= t_now (浮点 EPS 内): 视为 activate-able, fall through

            # **EEE-3 Phase 2 修 (2026-05-28)**: lifecycle OOM check **先于**
            # rm.activate (避免 OOM 时 rollback rm 状态)。 OOM → mem_blocked
            # queue + continue (不进 running, 等 release 再 retry)。
            if _enable_lifecycle and _mem_pool is not None:
                _die_pool = _mem_pool.for_node(node)   # Phase 5: 路由到该 node 的 die 池
                try:
                    _on_op_activate(node, _die_pool, t_start, _per_layer_act, _dp_shard_factor, _inflight_scale)
                except MemoryAllocError:
                    # **LLL-2B 修 (2026-05-28)**: alloc fail 时主动 trigger
                    # offload spill (模拟 PyTorch FSDP `_post_forward_hook` flush
                    # pending offload), 不再被动等 deactivate。 若 spill 成功,
                    # 重 try alloc 一次, 仍 fail 才 fall through 走 mem_blocked。
                    # 物理对应: GPU 满时 sync wait 最旧 pending offload swap 完
                    # → release GPU → alloc 成功。 简化为瞬时 swap (不付 PCIe
                    # 时间), 偏快 ~ms 但 peak 准, trade-off 可接受。
                    _spilled = _force_spill_oldest_activation_to_host(
                        _die_pool, t_start,
                    )
                    if _spilled > 0:
                        try:
                            _on_op_activate(node, _die_pool, t_start, _per_layer_act, _dp_shard_factor, _inflight_scale)
                        except MemoryAllocError:
                            # spill 后仍 OOM → fall through 走 mem_blocked
                            _spilled = 0
                    if _spilled == 0:
                        # 物理 OOM: 推到 mem_blocked, 等其它 op 释放后 retry。
                        # heap key (cp_neg, seq, nid) 让 max-cp 节点优先 retry。
                        heapq.heappush(
                            mem_blocked, (-cp.get(nid, 0.0), seq, nid),
                        )
                        seq += 1
                        continue   # 不进 running, 处理下个 ready
                # lifecycle 通过 → snapshot GPU+host used (覆盖旧 delta 路径)
                _gpu_used = _mem_pool.used_bytes(TensorOwner.GPU)
                _host_used = _mem_pool.used_bytes(TensorOwner.HOST)
                if t_start > _mem_prev_t:
                    memory_occupancy_history.append(
                        (_mem_prev_t, t_start, occupied_bytes_delta)
                    )
                    # **VVV 修**: 同 index 平行 append breakdown snapshot
                    memory_occupancy_breakdown.append(dict(_last_breakdown_snapshot))
                _mem_prev_t = t_start
                occupied_bytes_delta = _gpu_used
                if t_start > _host_prev_t:
                    host_memory_history.append(
                        (_host_prev_t, t_start, host_bytes_delta)
                    )
                _host_prev_t = t_start
                host_bytes_delta = _host_used
                # **VVV**: activate 后 mem_pool 已加新 obj, 更新 breakdown snapshot
                _last_breakdown_snapshot = _collect_gpu_bytes_by_prefix(_mem_pool)
                _mem_pool.record_history(t_start)   # Phase 7 C(b): per-die 时序

            demand, util_extra, bytes_rem = _build_shared_demand(node, rm)
            rm.activate(nid, demand, bytes_remaining=bytes_rem if bytes_rem else None)
            rm.set_util_extra(nid, util_extra)
            running[nid] = _RunningNode(
                t_start=t_start,
                nominal_dur=node.duration,
                t_excl_done=t_start + _excl_dur(node),
                demand_initial=dict(demand),
            )
            # **H1 修 (2026-05)**: activate 立即推 stream_avail 反映独占, 让同
            # t_now 后续 cube/FA op pop 时 see stream busy → t_start 推迟 →
            # FA mutex 严格生效。 否则 (旧实现): 同 t_now 多 op 都 see "stale"
            # stream_avail, 都 t_start = t_now 通过, FA mutex 失效, cube/FA 并发,
            # iter 偏短 36%, MFU 突破 0.95 上界 (Atlas_950DT-DY MFU 103% 物理违规)。
            # 推到 nominal_end (= t_start + node.duration); deactivate 阶段 (line
            # 768) 用 actual t_end (含 contention stretch) 再 max 覆盖 (见 H2)。
            _advance_stream_avail(node, stream_avail, t_start + node.duration)
            # **II-4**: 推完 stream_avail 后 release 对应 stream blocked queue
            _release_blocked(_node_advanced_stream_keys(node))
            # **EEE-6c (2026-05-29)**: 旧 aggregate-bytes 路径已删 — 显存核算无条件
            # 走 lifecycle (上方 `if _enable_lifecycle and _mem_pool` 分支)。 lifecycle
            # 关时 (_mem_pool=None) 不追显存 (memory_occupancy_history 空), iter_time
            # / 调度不受影响。 生产默认 (dashboards/_runtime + autopick yaml) 已开。

        if not running:
            # **EEE-3 Phase 2 修 (2026-05-28) + QQQ 修 (2026-05-28)**: 死锁检测 —
            # running 空 + ready 空 + mem_blocked 非空 → 所有 ops alloc 失败且无人能
            # 释放, 真物理 OOM。
            # **QQQ 修**: 之前 raise RuntimeError 让 caller (dashboard) timeline 一片
            # 空; 现改 break 让 simulator return partial SimulationResult (含已 schedule
            # 的 timeline + memory_occupancy_history + 标 oom_deadlock=True flag in
            # breakdown), dashboard 可继续画 lifecycle 路径 timeline 让用户看 OOM 时
            # 哪些 obj/op 累 GPU, 便于观察发现 OOM 原因。
            if mem_blocked and not ready:
                _peak_gpu = (_mem_pool.used_bytes(TensorOwner.GPU) / 1e9
                             if _mem_pool else 0.0)
                _peak_host = (_mem_pool.used_bytes(TensorOwner.HOST) / 1e9
                              if _mem_pool else 0.0)
                # 把 OOM 状态记录到 breakdown 让 caller 检测 + 显示 banner
                _oom_state = {
                    "oom_deadlock": 1.0,
                    "oom_peak_gpu_gb": _peak_gpu,
                    "oom_peak_host_gb": _peak_host,
                    "oom_blocked_ops": float(len(mem_blocked)),
                    "oom_blocked_at_t": t_now,
                }
                # **TTT-debug 修 (2026-05-28)**: dump GPU 上 active obj top-N (按
                # tensor_type + obj_id prefix 分组), 让 dashboard tooltip / banner
                # 显示用户找 OOM 累积的 tensor 类型 (e.g. act_* 持 80 GB 占大头,
                # 说明物理上需要 recompute=full 或 offload)。
                # **ZZZ 修 (2026-05-28)**: 同时 dump host obj 分布 + capacity info,
                # 让 banner 显示 hbm + host 双视图 (用户截图: host 撞 cap 也是 OOM 因素)。
                from collections import defaultdict as _dd
                _gpu_by_prefix: dict = _dd(lambda: [0, 0.0])
                _host_by_prefix: dict = _dd(lambda: [0, 0.0])

                def _classify_prefix(obj_id: str) -> str:
                    tail = obj_id.rsplit("/", 1)[-1].split("_chunk")[0]
                    if tail.startswith("grad_act_"):
                        return "grad_act_*"
                    if tail.startswith("grad_"):
                        return "grad_* (param-grad)"
                    if tail.startswith("act_"):
                        return "act_* (fwd-persist)"
                    if tail.startswith("param_"):
                        return "param_* (ZeRO-3 AG)"
                    return f"other:{tail[:20]}"

                if _mem_pool is not None:
                    for _o in _mem_pool.objects.values():
                        _k = _classify_prefix(_o.obj_id)
                        if _o.owner == TensorOwner.GPU:
                            _gpu_by_prefix[_k][0] += 1
                            _gpu_by_prefix[_k][1] += _o.size_bytes
                        elif _o.owner == TensorOwner.HOST:
                            _host_by_prefix[_k][0] += 1
                            _host_by_prefix[_k][1] += _o.size_bytes
                # ZZZ: 加 capacity info 让 banner 算 utilization %
                if _mem_pool is not None:
                    _oom_state["oom_hbm_capacity_gb"] = _mem_pool.hbm_capacity / 1e9
                    _oom_state["oom_host_capacity_gb"] = _mem_pool.host_capacity / 1e9
                # 把 top-N by-size dump 进 oom_partial_state, 用 prefix key
                _top_gpu = sorted(
                    _gpu_by_prefix.items(), key=lambda kv: -kv[1][1]
                )[:8]
                _top_host = sorted(
                    _host_by_prefix.items(), key=lambda kv: -kv[1][1]
                )[:8]
                for _k, (_n, _tot) in _top_gpu:
                    _safe_k = _k.replace(" ", "_").replace("/", "_")[:40]
                    _oom_state[f"oom_dump_prefix__{_safe_k}"] = _tot / 1e9
                    _oom_state[f"oom_count_prefix__{_safe_k}"] = float(_n)
                # ZZZ: host obj 分布 用单独 prefix `oom_dump_host_prefix__*`
                for _k, (_n, _tot) in _top_host:
                    _safe_k = _k.replace(" ", "_").replace("/", "_")[:40]
                    _oom_state[f"oom_dump_host_prefix__{_safe_k}"] = _tot / 1e9
                    _oom_state[f"oom_count_host_prefix__{_safe_k}"] = float(_n)
                # **EEEE-1 修 (2026-05-28)**: 加 dtype 分布 dump, 让 banner 看到
                # mixed-precision GPU 累 (fp8 / bf16 / fp32 各 占多少 GB), 物理对账
                _by_dtype = _collect_gpu_bytes_by_dtype(_mem_pool)
                for _dt, _tot in sorted(_by_dtype.items(), key=lambda kv: -kv[1]):
                    _safe_dt = _dt.replace(" ", "_")[:20]
                    _oom_state[f"oom_dump_dtype__{_safe_dt}"] = _tot / 1e9
                # 把 OOM 状态推到 breakdown (在 main loop 末尾 finalize 时 caller 会读)
                # 用 closure-captured dict 让 finalize 知道 OOM
                _oom_partial_state.update(_oom_state)
                break   # 退出 main loop, 让 finalize 阶段构建 partial result
            # 无 active, 推进到下个 ready 入场时刻
            if ready:
                t_now = ready[0][0]
                continue
            break

        # ── B. 当前 slice 的 shares + 下个 event 时间 ──
        shares = rm.compute_shares()
        dt_done = float("inf")
        for nid, rn in running.items():
            t_drain = _time_to_drain(
                rn, shares.get(nid, {}), rm.active.get(nid, {}),
                bytes_remaining=rm.bytes_remaining.get(nid, {}),
            )
            # node 完成 = drain 完 AND t_now >= t_excl_done;两者取 max
            t_until_excl = max(0.0, rn.t_excl_done - t_now)
            t_to_finish = max(t_drain, t_until_excl)
            if t_to_finish < dt_done:
                dt_done = t_to_finish

        dt_ready = (ready[0][0] - t_now) if ready else float("inf")
        dt = min(dt_done, dt_ready)
        if dt == float("inf"):
            # 防死循环(理论不该发生:running 非空 → dt_done 有界)
            break

        # ── C. 推进 slice:consume share × dt ──
        if dt > 0:
            for nid in running:
                node_shares = shares.get(nid, {})
                for res, bw in node_shares.items():
                    rm.consume(nid, res, bw * dt)
            rm.record_utilization(t_now, t_now + dt)
            t_now += dt

        # ── D. 收割完成的 node,释放下游 ──
        for nid in list(running):
            rn = running[nid]
            if rm.is_done(nid) and t_now >= rn.t_excl_done:
                t_end = t_now
                done[nid] = t_end
                iter_time = max(iter_time, t_end)
                node = dag.nodes[nid]
                _advance_stream_avail(node, stream_avail, t_end)
                # **II-4**: 推完 stream_avail 后 release 对应 stream blocked queue
                _release_blocked(_node_advanced_stream_keys(node))
                rm.deactivate(nid)
                del running[nid]
                actual_dur = t_end - rn.t_start
                stretch = (actual_dur / rn.nominal_dur) if rn.nominal_dur > 0 else 1.0
                timeline.append(TimelineEntry(
                    name=node.node_id,
                    phase=node.phase,
                    op_class=node.op_class,
                    node_type=node.node_type,
                    stream=_v2_stream_to_v1(node.stream_kind),
                    start=rn.t_start,
                    end=t_end,
                    flops_useful=node.flops_useful,
                    flops_hw=node.flops_hw,
                    mem_bytes=node.mem_bytes,
                    extras={**node.extras, "v2_hbm_stretch": stretch,
                            "v2_nominal_duration": rn.nominal_dur},
                ))
                breakdown_dur[node.phase] += actual_dur
                # **EEE-3 修**: per-tensor MemoryPool 路径 (并存过渡)
                if _enable_lifecycle and _mem_pool is not None:
                    # **HHHH-3 (2026-05-29)**: 透传 layer_last_compute_id 让
                    # _on_op_deactivate 在 last layer compute 时 free PARAM_FULL
                    # (ZeRO-3 reshard_after_forward 降级)。
                    # **Phase 5**: deactivate 路由到该 node 的 die 池。
                    _on_op_deactivate(node, _mem_pool.for_node(node), t_end,
                                       layer_last_compute_id=layer_last_compute_id)
                    _gpu_used = _mem_pool.used_bytes(TensorOwner.GPU)
                    _host_used = _mem_pool.used_bytes(TensorOwner.HOST)
                    if t_end > _mem_prev_t:
                        memory_occupancy_history.append(
                            (_mem_prev_t, t_end, occupied_bytes_delta)
                        )
                        # **VVV 修**: 平行 append breakdown
                        memory_occupancy_breakdown.append(dict(_last_breakdown_snapshot))
                    _mem_prev_t = t_end
                    occupied_bytes_delta = _gpu_used
                    if t_end > _host_prev_t:
                        host_memory_history.append(
                            (_host_prev_t, t_end, host_bytes_delta)
                        )
                    _host_prev_t = t_end
                    host_bytes_delta = _host_used
                    _mem_pool.record_history(t_end)   # Phase 7 C(b): per-die 时序 (free 后下降沿)
                    # **VVV**: deactivate 后 mem_pool 可能 free obj, 更新 snapshot
                    _last_breakdown_snapshot = _collect_gpu_bytes_by_prefix(_mem_pool)
                # **EEE-6c (2026-05-29)**: 旧 aggregate-bytes else 分支已删
                # (`_node_memory_delta_on_deactivate` 同时删除)。 lifecycle 是唯一
                # 显存核算路径; lifecycle 关时不追显存 (history 空, 不影响调度)。
                # **EEE-3 Phase 2 修**: deactivate 释放了内存 → 试 release 1 个
                # mem_blocked 节点回 ready (此时 GPU 空出 obj.size bytes, max-cp
                # 节点优先 retry alloc)。
                if _enable_lifecycle and mem_blocked:
                    _release_mem_blocked()
                # release downstream
                for child in dag.children_of(nid):
                    child_node = dag.nodes[child]
                    if all(d in done for d in child_node.deps):
                        earliest_child = max(
                            (done[d] for d in child_node.deps), default=0.0,
                        )
                        # G-B: (earliest, -cp, seq, nid) — cp 大的同 earliest 先 pop
                        heapq.heappush(
                            ready,
                            (earliest_child, -cp.get(child, 0.0), seq, child),
                        )
                        seq += 1


    # **VV + DDD 修**: HBM + Host occupancy 最后一段补到 iter_time
    if iter_time > _mem_prev_t:
        memory_occupancy_history.append(
            (_mem_prev_t, iter_time, occupied_bytes_delta)
        )
        # **VVV 修**: 平行 append final breakdown snapshot
        memory_occupancy_breakdown.append(dict(_last_breakdown_snapshot))
    if iter_time > _host_prev_t:
        host_memory_history.append(
            (_host_prev_t, iter_time, host_bytes_delta)
        )

    # **EEE-3 Phase 2 修 (2026-05-28)**: iter 末 cleanup transient (跟 PyTorch
    # autograd graph 在 bwd 完成时 release all activations 一致)。 持久类型
    # (PARAM_SHARD / OPTIM_STATE / GRAD_SHARD) 不受影响, 跨 iter 活 (但本 simulator
    # 单 iter 视角, cleanup 实际无用; 留 mem_pool 状态 dump 用)。
    if _enable_lifecycle and _mem_pool is not None:
        _mem_pool.force_cleanup_transient(iter_time)

    # ── utilization history:从 rm.history 累加 per-resource busy 时长 ──
    for (t0, t1, util) in rm.history:
        for res, u in util.items():
            breakdown_dur[f"v2_util_{res}"] += (t1 - t0) * u
    # 保留 contention marker(下游 dashboard / 测试用)
    breakdown_dur["v2_hbm_contention_busy"] = sum(
        (e.end - e.start) for e in timeline
        if e.extras.get("v2_hbm_stretch", 1.0) > 1.0
    )
    breakdown_dur["v2_hbm_contention_enabled"] = 1.0

    # totals(同 run_dag)
    total_useful = sum(e.flops_useful for e in timeline)
    total_hw = sum(e.flops_hw for e in timeline)
    total_mem = sum(e.mem_bytes for e in timeline)
    total_comm = sum(
        (e.end - e.start) for e in timeline if e.node_type == "comm"
    )
    busy_per_stream: dict[str, float] = defaultdict(float)
    for e in timeline:
        busy_per_stream[e.stream] += (e.end - e.start)
    critical_busy = max(busy_per_stream.values(), default=0.0)
    bubble = max(0.0, iter_time - critical_busy)
    bottleneck = _classify_bottleneck(busy_per_stream, iter_time)

    # **QQQ 修 (2026-05-28)**: OOM partial state merge 到 breakdown, 让 caller
    # (dashboard) 检测 `oom_deadlock` flag 显示 banner + 继续画 lifecycle timeline。
    final_breakdown = dict(breakdown_dur)
    if _oom_partial_state:
        final_breakdown.update(_oom_partial_state)

    # **Phase 5 (2026-05)**: 每 die HBM + host peak (真实多 stage DAG 才有 >1 die;
    # pp=1 / 单 stage 只 1 个 die)。 写 breakdown 让 dashboard (Phase 7 视图 C) +
    # 测试可读 per-die 峰值, 看 stage0(embed) / last(lm_head) 显存不均衡。
    if _enable_lifecycle and _mem_pool is not None and _mem_pool.pools:
        _mem_pool._record_peaks()   # 末刷一次高水位
        final_breakdown["pp_n_dies"] = float(len(_mem_pool.pools))
        for _s in sorted(_mem_pool.pools):
            final_breakdown[f"pp_die{_s}_hbm_peak_gb"] = _mem_pool.peak_hbm.get(_s, 0.0) / 1e9
            final_breakdown[f"pp_die{_s}_host_peak_gb"] = _mem_pool.peak_host.get(_s, 0.0) / 1e9
        final_breakdown["pp_max_die_hbm_peak_gb"] = (
            max(_mem_pool.peak_hbm.values(), default=0.0) / 1e9
        )
        final_breakdown["pp_max_die_host_peak_gb"] = (
            max(_mem_pool.peak_host.values(), default=0.0) / 1e9
        )

    # **Phase 7 C(b)**: 多 die (>1) 时导出 per-die 显存时序给 dashboard 画每 die lane。
    # 单 die (pp=1) 不导 (跟 memory_occupancy_history 重复)。 每元素 (t, gpu_B, host_B)。
    _per_die_hist: dict = {}
    if _enable_lifecycle and _mem_pool is not None and len(_mem_pool.pools) >= 2:
        _per_die_hist = {s: list(h) for s, h in _mem_pool.history.items()}

    return SimulationResult(
        iter_time_p50=iter_time,
        iter_time_p95=iter_time * 1.10,
        timeline=timeline,
        breakdown=final_breakdown,
        bottleneck_class=bottleneck,
        total_useful_flops=total_useful,
        total_hw_flops=total_hw,
        total_mem_bytes=total_mem,
        total_comm_time=total_comm,
        bubble_time=bubble,
        confidence=opts.confidence,
        utilization_history=list(rm.history),  # Stage 1+2:per-slice 资源利用率时序
        memory_occupancy_history=memory_occupancy_history,  # VV: HBM occupancy 时序
        host_memory_history=host_memory_history,  # DDD: Host 内存 occupancy 时序
        memory_occupancy_breakdown=memory_occupancy_breakdown,  # VVV: per-seg by-prefix dict
        per_die_memory_history=_per_die_hist,  # Phase 7 C(b): per-die 显存时序
    )


__all__ = [
    "run_dag",
    "run_dag_with_contention",
    "simulate_dag",
    "simulate_v2",
    "V2RunOptions",
]
