"""DAG-based simulator v2 — 计算图构造（v1 ComputeGraph → v2 Dag adapter）。

**Pragmatic 起步策略**（Phase A part 2，详见
C:/Users/Administrator/.claude/plans/stream-h2d-stream-purrfect-stallman.md）：

不重写 v1 三个 builder 的 1500 行 op 序列生成逻辑，而是 **adapter 模式**：
1. 调用 v1 `compute_graph.build_graph(model, strategy, op, stage_idx)` 拿到
   `ComputeGraph` (list of ComputeNode)
2. 用 `convert_v1_graph_to_dag()` 把 ComputeNode 列表 → DagNode 字典 + 注入
   - **deps**：按 stream 内顺序（同 stream 上一个节点）+ 跨 stream 数据依赖（依据
     op_class + extras 推断，例：`_POST_COMPUTE_COMM = {alltoall, allreduce, rs}`
     必须等 prev_compute_end）
   - **rank_set**：compute 用 stage 代表 rank；comm 按 extras["dim"] +
     placement.dim_to_ranks 反查实际参与 rank
   - **resource_demand**：从 v1 flops + mem_bytes 拆 (cube/vector/fa flops) +
     hbm_bytes + tier_bytes（comm 用 placement.resolve_collective_tiers）
   - **primary_resource**：按 op_class 推（compute-bound vs memory-bound vs
     comm-bound）

Phase B/C/D/F 再逐步替换 adapter → 原生 DAG builder（让 deps 不再是顺序推断而是
显式声明），但 Phase A 先把 schema + 调度 跑通。

**单 mb 支持**：本文件 Phase A 只做 `mb_idx=0` 的 single-mb DAG。2-mb 邻接窗
（DualPipe 物理）留给 Phase C 的 `build_two_mb_window_dag`。
"""

from __future__ import annotations

import functools
import re

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph import (
    ComputeGraph,
    ComputeNode,
    build_graph as build_v1_graph,
)
from llmperf.core.dag_types import (
    Dag,
    DagNode,
    PrimaryResource,
    RankPlacement,
    ResourceDemand,
    StreamKind,
)
from llmperf.core.parallel_mapper import map_strategy
from llmperf.core.rank_placement import (
    assign_placement,
    get_collective_rank_set,
    get_hsdp_intra_group_rank_set,
    get_hsdp_leader_rank_set,
    get_pp_p2p_rank_set,
)
from llmperf.models.op_model import OpModel


# ─────────────────────── 入口 ───────────────────────


def build_v2_graph(
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    stage_idx: int = 0,
    mb_idx: int = 0,
    placement: RankPlacement | None = None,
    use_parallel_mapper: bool = True,
    enable_memory_lifecycle: bool = False,
    enable_fine_grained_offload: bool = False,
    fine_grained_offload_min_size_bytes: float = 100e6,
) -> Dag:
    """主入口：构造单 PP stage × 单 microbatch 的 DAG。

    Args:
        placement: 可选传入预算好的 RankPlacement（多 stage / 多 mb 共享一份避免
            重复算）；None 时本函数 assign 一次。
        use_parallel_mapper: True (Phase D 默认) → 内部调 map_strategy 取 stage 的
            完整 graph（含 ZeRO-3 layer AG/RS / HSDP xgroup AR / DP grad AR /
            TP grad-W AR / PP P2P 全部注入），跟 v1 simulator 同等通信节点覆盖。
            False (Phase A B 兼容) → 直接调 build_graph 拿基础 layer ops，不含
            parallel_mapper 注入的通信。
    """
    if placement is None:
        placement = assign_placement(strategy, cluster)

    if use_parallel_mapper:
        # Phase D 默认路径：map_strategy 注入全部通信节点
        staged = map_strategy(cluster, model, strategy, op)
        if stage_idx >= len(staged.stages):
            raise ValueError(
                f"stage_idx={stage_idx} 超出 staged.stages 长度 {len(staged.stages)}"
            )
        v1_graph = staged.stages[stage_idx]
    else:
        # Phase A/B 兼容路径：仅 layer ops，无 parallel_mapper 注入
        v1_graph = build_v1_graph(model, strategy, op, stage_idx=stage_idx)

    return convert_v1_graph_to_dag(
        v1_graph, model, cluster, strategy, placement,
        stage_idx=stage_idx, mb_idx=mb_idx,
        enable_memory_lifecycle=enable_memory_lifecycle,
        enable_fine_grained_offload=enable_fine_grained_offload,
        fine_grained_offload_min_size_bytes=fine_grained_offload_min_size_bytes,
    )


def build_v2_staged(
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    mb_idx: int = 0,
    use_parallel_mapper: bool = True,
    enable_memory_lifecycle: bool = False,
    enable_fine_grained_offload: bool = False,
    fine_grained_offload_min_size_bytes: float = 100e6,
) -> list[Dag]:
    """所有 PP stage 的 single-mb DAG 列表（同 v1 StagedGraph 数据布局）。

    placement 算一次共享给所有 stage；map_strategy 也只调一次共享给所有 stage
    （内部已经按 pp 拆开），避免重复算开销。
    """
    placement = assign_placement(strategy, cluster)
    pp = max(strategy.pp, 1)

    if use_parallel_mapper:
        # 一次 map_strategy，按 stage_idx 切
        staged = map_strategy(cluster, model, strategy, op)
        return [
            convert_v1_graph_to_dag(
                staged.stages[s], model, cluster, strategy, placement,
                stage_idx=s, mb_idx=mb_idx,
                enable_memory_lifecycle=enable_memory_lifecycle,
                enable_fine_grained_offload=enable_fine_grained_offload,
                fine_grained_offload_min_size_bytes=fine_grained_offload_min_size_bytes,
            )
            for s in range(pp)
        ]
    return [
        build_v2_graph(
            model, cluster, strategy, op,
            stage_idx=s, mb_idx=mb_idx, placement=placement,
            use_parallel_mapper=False,
            enable_memory_lifecycle=enable_memory_lifecycle,
            enable_fine_grained_offload=enable_fine_grained_offload,
            fine_grained_offload_min_size_bytes=fine_grained_offload_min_size_bytes,
        )
        for s in range(pp)
    ]


# ─────────────────────── Phase 3: 真实多 stage/mb pipeline DAG ───────────────
# DualPipe-V 真实多卡仿真 (doc plan v2-bug-plan-deep-wozniak.md Phase 3)。


_P2P_KINDS = ("pp_send_fwd", "pp_recv_fwd", "pp_send_bwd", "pp_recv_grad")


def _pipeline_stage_anchors(
    sub: "Dag", stage_idx: int, mb_idx: int,
) -> dict:
    """从单个 (stage, mb) 子 DAG 里找跨 stage 拼接需要的锚点节点。

    返回 dict:
      - p2p:        {kind: node_id} (kind ∈ _P2P_KINDS, 该 stage 有的方向)
      - last_fwd:   最高 layer 的 residual_ffn_fwd node_id (产出要 send 的 activation)
      - recv_fwd_consumers: 消费 `act_pp_recv_fwd` 的 node_id 列表 (stage 入口第一层)
      - grad_recv_fwd_producers: 产出 `grad_act_pp_recv_fwd` 的 node_id 列表 (入口层 bwd)
      - last_bwd_first: 最高 layer 的 residual_ffn_bwd node_id (消费下游回传 grad)
    """
    recv_obj = f"mb{mb_idx}/s{stage_idx}/act_pp_recv_fwd"
    grad_recv_obj = f"mb{mb_idx}/s{stage_idx}/grad_act_pp_recv_fwd"
    p2p: dict[str, str] = {}
    last_fwd: str | None = None
    last_fwd_layer = -1
    last_bwd_first: str | None = None
    last_bwd_layer = -1
    recv_fwd_consumers: list[str] = []
    grad_recv_fwd_producers: list[str] = []
    for nid, n in sub.nodes.items():
        if n.op_class == "p2p":
            base = nid.rsplit("/", 1)[-1]
            for kind in _P2P_KINDS:
                if base.startswith(kind):
                    p2p[kind] = nid
                    break
        li = n.layer_idx if n.layer_idx is not None else -1
        if n.node_type == "compute" and "residual_ffn_fwd" in nid and li >= last_fwd_layer:
            last_fwd_layer = li
            last_fwd = nid
        if n.node_type == "compute" and "residual_ffn_bwd" in nid and li >= last_bwd_layer:
            last_bwd_layer = li
            last_bwd_first = nid
        if recv_obj in n.inputs:
            recv_fwd_consumers.append(nid)
        if grad_recv_obj in n.outputs:
            grad_recv_fwd_producers.append(nid)
    return {
        "p2p": p2p,
        "last_fwd": last_fwd,
        "recv_fwd_consumers": recv_fwd_consumers,
        "grad_recv_fwd_producers": grad_recv_fwd_producers,
        "last_bwd_first": last_bwd_first,
    }


def build_v2_pipeline_dag(
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    window: int | None = None,
    enable_memory_lifecycle: bool = False,
    enable_fine_grained_offload: bool = False,
    fine_grained_offload_min_size_bytes: float = 100e6,
) -> Dag:
    """**Phase 3**: 真实多 stage/mb pipeline DAG —— 把 pp 个 stage × W 个 microbatch
    的子图 merge 成一个大 DAG, 跨 stage 用 4 向 p2p 串成真实流水。

    跟 `build_v2_staged` (产独立 per-stage 图, 无跨 stage 边, 单 mb) 的区别:
    - **多 mb**: 每 stage build W 份 mb (mb_idx=0..W-1), activation 经 mb+stage
      namespace 不撞 (Phase 0 地基)。
    - **跨 stage 拼接 (4 向 p2p)**:
        fwd: stage s 末层 (residual_ffn_fwd) → `pp_send_fwd[s]` → `pp_recv_fwd[s+1]`
             → stage s+1 入口层 (rmsnorm1, 消费 act_pp_recv_fwd)
        bwd: stage s+1 入口层 bwd (产 grad_act_pp_recv_fwd) → `pp_send_bwd[s+1]`
             → `pp_recv_grad[s]` → stage s 末层 bwd (residual_ffn_bwd)
    - **schedule (1F1B / DualPipe-V 在飞窗) 不在这里加显式排序边**: 调度器是
      dep + critical-path + 资源 contention 驱动, 真实在飞 mb 数由 Phase 4 调度 +
      Phase 5 per-die 显存 backpressure 自然涌现 (plan Phase 5)。

    Args:
        window: 物化的 mb 窗口 W (覆盖 warmup→steady→cooldown)。 None → min(nmb,
            max(2, pp))。 **真实多 stage DAG ~×(pp·W) 节点, pp=8 时须把 W 压到远
            小于 2pp (Phase 0 benchmark) —— 默认取 max(2,pp) 折中, Phase 8 校准**。
            完整 nmb 由 outer loop 用窗内稳态 throughput 外推 (Phase 4)。

    返回单个 merged `Dag` (entry/exit 重算)。 pp=1 时退化为 W 个 mb 的单 stage merge
    (无跨 stage 边)。
    """
    import dataclasses

    pp = max(strategy.pp, 1)
    nmb = max(strategy.num_microbatches, 1)
    if window is None:
        window = min(nmb, max(2, pp))
    W = max(1, min(int(window), nmb))

    placement = assign_placement(strategy, cluster)
    # pp>1 才需要 4 向 p2p (bidirectional); pp=1 无跨 stage。
    staged = map_strategy(cluster, model, strategy, op, pp_bidirectional_p2p=(pp > 1))

    merged: dict[str, DagNode] = {}
    # anchors[(stage, mb)] = _pipeline_stage_anchors(...)
    anchors: dict[tuple[int, int], dict] = {}

    for s in range(pp):
        for k in range(W):
            sub = convert_v1_graph_to_dag(
                staged.stages[s], model, cluster, strategy, placement,
                stage_idx=s, mb_idx=k,
                enable_memory_lifecycle=enable_memory_lifecycle,
                enable_fine_grained_offload=enable_fine_grained_offload,
                fine_grained_offload_min_size_bytes=fine_grained_offload_min_size_bytes,
                namespace_activations=(pp > 1),
            )
            for nid, node in sub.nodes.items():
                merged[nid] = node
            anchors[(s, k)] = _pipeline_stage_anchors(sub, s, k)

    def _add_deps(nid: str, extra: tuple[str, ...]) -> None:
        """追加 deps (保留节点原有 deps)。"""
        extra = tuple(d for d in extra if d)
        if not extra:
            return
        n = merged[nid]
        merged[nid] = dataclasses.replace(n, deps=tuple(n.deps) + extra)

    def _set_deps(nid: str, deps: tuple[str, ...]) -> None:
        """**替换** deps —— 用于 p2p 节点: convert 按 emission/stream 顺序给 append
        在末尾的 pp_recv_fwd/pp_send_bwd 等节点乱挂了 deps (如 recv_fwd(fwd) 误 dep
        recv_grad(bwd)、send_bwd(bwd) 误 dep optimizer_step), 一旦再连 consumer 就
        fwd↔bwd 成环。 跨 stage 拼接时 p2p 的**唯一正确** dep 就是流水对端 + 本 stage
        的产出/消费 compute, 故整体替换, 剥离 convert 的 emission-order artifact。"""
        n = merged[nid]
        merged[nid] = dataclasses.replace(n, deps=tuple(d for d in deps if d))

    if pp > 1:
        for k in range(W):
            for s in range(pp):
                a = anchors[(s, k)]
                # ── fwd 发送: send_fwd[s] (s<pp-1) 只 dep 本 stage 末层 fwd ──
                sf = a["p2p"].get("pp_send_fwd")
                if sf:
                    _set_deps(sf, (a["last_fwd"],))
                # ── fwd 接收: recv_fwd[s] (s>0) 只 dep 上游 send_fwd[s-1];
                #    本 stage 入口层 (消费 act_pp_recv_fwd) 追加 dep on recv_fwd ──
                rf = a["p2p"].get("pp_recv_fwd")
                if rf:
                    up_sf = anchors[(s - 1, k)]["p2p"].get("pp_send_fwd") if s > 0 else None
                    _set_deps(rf, (up_sf,) if up_sf else ())
                    for cons in a["recv_fwd_consumers"]:
                        _add_deps(cons, (rf,))
                # ── bwd 发送: send_bwd[s] (s>0) 只 dep 本 stage 入口层 bwd 产的 grad ──
                sb = a["p2p"].get("pp_send_bwd")
                if sb:
                    _set_deps(sb, tuple(a["grad_recv_fwd_producers"]))
                # ── bwd 接收: recv_grad[s] (s<pp-1) 只 dep 下游 send_bwd[s+1];
                #    本 stage 末层 bwd (residual_ffn_bwd) 追加 dep on recv_grad ──
                rg = a["p2p"].get("pp_recv_grad")
                if rg:
                    dn_sb = anchors[(s + 1, k)]["p2p"].get("pp_send_bwd") if s < pp - 1 else None
                    _set_deps(rg, (dn_sb,) if dn_sb else ())
                    if a["last_bwd_first"]:
                        _add_deps(a["last_bwd_first"], (rg,))

    # entry / exit 重算 (跟 convert_v1_graph_to_dag 尾部同逻辑)
    in_deg = {nid: 0 for nid in merged}
    out_deg = {nid: 0 for nid in merged}
    for nid, node in merged.items():
        for dep in node.deps:
            if dep in in_deg:
                in_deg[nid] += 1
                out_deg[dep] += 1
    entry_ids = tuple(sorted(nid for nid, d in in_deg.items() if d == 0))
    exit_ids = tuple(sorted(nid for nid, d in out_deg.items() if d == 0))

    return Dag(
        nodes=merged,
        entry_ids=entry_ids,
        exit_ids=exit_ids,
        rank_placement=placement,
    )


# ─────────────────────── v1 → v2 adapter ───────────────────────


# v1 Stream 字符串 → v2 StreamKind 映射（v1 没有 host_dispatch/copy）
_V1_TO_V2_STREAM: dict[str, StreamKind] = {
    "tensorcore": "tensorcore",
    "flash_attn": "flash_attn",
    "vector": "vector",
    "comm": "comm",
    # v1 "other" stream 是 bubble / straggler / launch overhead 后处理；v2 不
    # 直接对应，落到 host_dispatch（详见 plan §13b）。adapter 阶段先映射成
    # host_dispatch，Phase B 会单独处理 launch_event 注入。
    "other": "host_dispatch",
}


# 跟 v1 simulator._POST_COMPUTE_COMM 一致：这些 comm 必须等前面的 compute 完成
_POST_COMPUTE_COMM = frozenset({"alltoall", "allreduce", "reducescatter"})

# **Phase F+ P3**: MoE a2a → consumer 跨流数据依赖 (按 op_name 模式匹配)。
# DSV3 §3.4 设计: shared_expert 跟 a2a_dispatch 并行 (cube + comm 同时跑),
# routed_expert 必须等 a2a_dispatch 完成 (才有 tokens). 这里靠 name 模式分两类:
#   - a2a_dispatch → consumer = routed_expert_* (matches "routed")
#   - a2a_combine  → consumer = moe_combine     (matches "combine")
# shared_expert 不 match → 不 dep on a2a → 仍然 parallel (符合 DSV3 §3.4)
_A2A_DISPATCH_CONSUMER = re.compile(r"routed_")
_A2A_COMBINE_CONSUMER = re.compile(r"combine")


def convert_v1_graph_to_dag(
    v1_graph: ComputeGraph,
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
    placement: RankPlacement,
    *,
    stage_idx: int = 0,
    mb_idx: int = 0,
    recompute_comm_durations: bool = True,
    enable_memory_lifecycle: bool = False,
    enable_fine_grained_offload: bool = False,
    fine_grained_offload_min_size_bytes: float = 100e6,
    namespace_activations: bool = False,
) -> Dag:
    """把 v1 ComputeGraph (list of ComputeNode) 转成 v2 Dag。

    依赖推断规则（Phase A 简化版，Phase B/D 会细化）：
    - **stream 内顺序**：同 stream 上一个 node 是 dep
    - **数据依赖**：alltoall/allreduce/reducescatter 必须等前面任一 compute（v1
      `prev_compute_end` 行为）
    - **prefetch 例外**：extras["prefetch"]=True 的 comm（ZeRO-3 AG）跟 p2p
      不强制等 prev compute，只走 stream 顺序

    rank_set 推断：
    - compute node → 代表 rank（stage 内 rank 0）
    - comm node → 按 extras["dim"] + extras["n_ranks"] 反查
        - dim="tp" → tp group 0
        - dim="ep" → EP group 0（1 个 EP group 全员）
        - dim="dp" → attn_dp 全员
        - dim="hsdp" → leader ranks
        - dim="pp" → 相邻 stage 对应 rank 对

    resource_demand：从 v1 flops + mem_bytes 拆。具体见 `_infer_demand()`。
    primary_resource：按 op_class 推，见 `_infer_primary_resource()`。

    **Phase 0 (2026-05) namespace_activations**: True 时给 per-mb 瞬态 activation
    obj_id (act_*/grad_act_*) 加 `mb{mb_idx}/s{stage_idx}/` 前缀, 让多 stage/mb DAG
    (Phase 3 build_v2_pipeline_dag) merge 时同 layer activation 不撞 MemoryPool key;
    param/optim/grad_param 不加前缀 (per-die 共享)。 默认 False = 零回归 (见 `_ns_obj`)。
    """
    # 代表 rank：stage_idx 的 (dp=0, tp=0, sp=0) → rank index
    # 公式同 rank_placement.py: rank = pp_idx × (sp × dp × tp)
    sp_size = max(strategy.sp, 1)
    rep_rank = stage_idx * (sp_size * strategy.attn_dp * strategy.tp)

    # **Phase 0 (2026-05) obj_id mb+stage 命名空间地基**: 多 stage/mb DAG
    # (build_v2_pipeline_dag, Phase 3) 把多个 (stage, mb) 子图 merge 到一起时,
    # 同 layer 的 activation 在每个 mb 各一份、且要同时在飞 (DualPipe-V (d+1)/2 个 mb),
    # 不能撞同一个 MemoryPool key。 因此给 **per-mb 瞬态 activation** obj_id
    # (act_* / grad_act_*) 加 `mb{i}/s{stage}/` 前缀。
    #
    # **为何也加 stage (不只 mb)**: plan 原设想"stage 已隐含 (不同 stage 持不同 layer
    # → L{n}/ 前缀天然区分)", 但**跨 stage 边界的 activation `act_pp_recv_fwd` /
    # `grad_act_pp_recv_fwd` 没有 layer 前缀** (它们是 stage 入口 activation, 被该
    # stage 第一个 rmsnorm1 消费) → 多 stage merge 时 stage S 与 S+1 的 act_pp_recv_fwd
    # 会撞。 加 s{stage} 彻底消除该 collision, 且跟 node_id 的 `mb{i}/s{s}/` 约定一致;
    # 物理上也对 —— PP p2p 把上游 activation 拷到下游 die 的**新 buffer**, 本就该是
    # 不同 die 上的不同 object。 对 layer-prefixed act 加 stage 是冗余但无害 (layer
    # 解析扫 token 找 L\\d+, 分类用 rsplit 末段, 都对前缀 robust)。
    #
    # **只 namespace activation**: param_/optim_/grad_param_ 是 per-die 持久 (param/optim
    # 跨 iter, grad_param 跨 mb 累加), 多 mb 共享单份, 加前缀会 N× double-count; 且
    # 不同 stage 的 param 已被 layer 前缀区分。 comm buffer 瞬态共享, 也不加。
    # namespace_activations=False (默认, pp=1 单 mb 路径) 时是 no-op —— 零回归
    # (现有 pp=1 lifecycle / 所有 obj_id 测试不受影响)。
    # 注: 同一次 convert 调用里 producer 的 output 与 consumer 的 input 走同一
    # (mb_idx, stage_idx) → 前缀一致 → 引用仍对得上 (act_x 与 grad_act_x 配对不破)。
    def _ns_obj(obj_id: str) -> str:
        if not namespace_activations:
            return obj_id
        tail = obj_id.rsplit("/", 1)[-1]
        if tail.startswith("act_") or tail.startswith("grad_act_"):
            return f"mb{mb_idx}/s{stage_idx}/{obj_id}"
        return obj_id

    dag_nodes: dict[str, DagNode] = {}
    # per-stream 最后一个 node_id（用于 stream 内顺序 dep）
    last_on_stream: dict[StreamKind, str | None] = {
        "tensorcore": None,
        "flash_attn": None,
        "vector": None,
        "comm": None,
        "copy": None,
        "host_dispatch": None,
    }
    # 全局最后一个 compute node_id（_POST_COMPUTE_COMM 等它）
    last_compute_id: str | None = None
    # **Phase F+ P3**：跨流 consumer dep 追踪 (a2a → routed/combine, etc.)
    # v1 graph 没显式 deps; 这里按 op_name 模式识别 producer/consumer 关系:
    #   - moe_a2a_fwd (dispatch) → 同 layer + 同 phase 下一个 moe_routed_* dep on it
    #   - moe_a2a_reverse_fwd (combine) → 同 layer + 同 phase 下一个 moe_combine* dep on it
    # 这两类 comm 跟 shared_expert (parallel by DSV3 §3.4 design) 共存; 仅 routed
    # 跟 combine 才 consume a2a 输出, 所以不能用 "first compute after" 简单规则,
    # 必须按 name pattern 匹配 consumer。
    # **重要**：限制 same (layer_idx, phase) 才匹配 (BWD layer 间反向遍历会导致
    # 跨层 a2a 误连 — 见 P3 第二次修正)。
    # 存 (node_id, layer_idx, phase) 三元组方便对账。
    last_a2a_dispatch: tuple[str, int | None, str] | None = None
    last_a2a_combine: tuple[str, int | None, str] | None = None
    # **Phase F++ B19 (TP-AR consumer)**：attn_tp_allreduce / ffn_tp_allreduce 后,
    # 同 layer + 同 phase 下一个 compute (residual_add) 必须等 AR 完成 (AR 输出
    # = activation 数据, residual 需要它)。
    # key=(layer_idx, phase) → 最近一个未消费的 TP-AR node_id
    last_tp_ar: dict[tuple, str] = {}
    # **Phase F++ B20 (ZeRO-3 AG consumer)**：zero3_ag_fwd_L (prefetch) 后, layer
    # L 的 first compute (rmsnorm1_fwd) 必须等 AG 完成 (拿到该层 params)。
    # 同样 zero3_ag_bwd → layer L bwd 第一个 compute。
    # ZeRO-3 AG 标记: extras["zero3"]=True + op_class="allgather"
    last_zero3_ag: dict[tuple, str] = {}
    # **B 三修微调(2026-05): prefetch comm issue order serialization**
    # 物理: NCCL/HCCL 每张卡只有 1 个 NIC, 多个 weight AllGather 串行 issue
    # (按 layer order). 真实 ZeRO-3 prefetch: L0 AG fire → done → L0 compute
    # 启动 + L1 AG fire → ... 形成 compute-comm pipeline。
    # v2 旧实现: 所有 entry AG t=0 并发 fire → fair share 各 1/N 带宽 → 各 dur N×
    # nominal, visual 上 N 个 AG 完全叠成一块。物理乐观且 visual 误导
    # (用户看 ~350ms 大 cyan 块以为 compute 等 350ms, 实际等 ~17ms).
    # 修法: 给 prefetch comm 节点链一个 prev_prefetch_id dep, DAG 上串行,
    # simulator 按 issue order fire,形成正确的 NIC pipeline。
    # 注: pp_p2p (extras 也 prefetch=True) 跟 zero3_ag 是不同物理 channel
    # (NCCL p2p vs collective stream), 分开 chain。
    last_prefetch_collective: str | None = None   # zero3_ag / 其它 prefetch collective
    last_prefetch_p2p: str | None = None           # pp_p2p (独立 channel)

    # **BBB-P2 修 (2026-05-27) + HHHH-4 修 (2026-05-29)**: ZeRO-3 limit_all_gathers cap
    # PyTorch FSDP 默认 limit_all_gathers=True 让最多 _MAX_CONCURRENT_AG_WEIGHTS=2
    # 个 full unsharded weight 同时在 GPU (current + next prefetch)。 simulator
    # 现在加这个 cap 防多 layer prefetch 累加 N × full_weight OOM:
    # AG[i] dep on layer_last_compute (AG[i - cap])，确保 weight[i-cap] 已释放。
    # 实现: pending_ag_layers FIFO 维护 in-flight AG, layer_last_compute_seen
    # 在 compute 处理时 update, AG 处理时 cap check + 取出最老 in-flight AG 的
    # last compute 作 dep。
    #
    # **HHHH-4**: backward_prefetch strategy 决定 cap:
    # - "BACKWARD_PRE" (PyTorch 默认): cap=2 (current + 1 prefetch)
    # - "BACKWARD_POST": cap=1 (无 prefetch overlap, mem 峰低 bwd 慢)
    # - 其它/未知: cap=2 (默认安全)
    _bw_prefetch = str(getattr(strategy, "backward_prefetch", "BACKWARD_PRE")).upper()
    if _bw_prefetch in ("BACKWARD_POST", "POST", "NONE"):
        _MAX_CONCURRENT_AG_WEIGHTS = 1
    else:
        _MAX_CONCURRENT_AG_WEIGHTS = 2
    pending_ag_layers: list[tuple] = []   # FIFO of (layer_idx, phase)
    layer_last_compute_seen: dict[tuple, str] = {}   # (layer, phase) → v2 node_id

    # **D2 (2026-05): v1 ComputeNode.name → 最新 v2 node_id 映射**
    # 让 explicit_deps (v1 node name 列表) 能 resolve 成 v2 node_id。
    # 同 v1 name 出现多次时, 后者覆盖前者 (bucket pipelining 用; domino chunk
    # 化用 chunk{i} suffix 保 unique, 不冲突)。
    v1_name_to_v2_id: dict[str, str] = {}

    # 用 seq counter 保 node_id unique：v1 ComputeGraph 列表里偶有同名节点
    # （recompute pass / 多 sub-op 共享 name 等），加 seq 避免 dict dedup 丢节点。
    for seq, v1_node in enumerate(v1_graph.nodes):
        # node_id 加 seq + 前缀去重 + 加 mb/stage 信息（mb/stage 用于跨多 mb 多 stage
        # DAG merge 时不冲突；seq 保证同 stage 内 unique）
        node_id = f"mb{mb_idx}/s{stage_idx}/n{seq:05d}/{v1_node.name}"

        # stream kind
        stream_kind = _V1_TO_V2_STREAM.get(v1_node.stream, "vector")

        # rank_set
        rank_set = _infer_rank_set(
            v1_node, model, strategy, placement,
            stage_idx=stage_idx, rep_rank=rep_rank,
        )

        # work_demand + primary_resource
        demand, primary = _infer_demand_and_primary(
            v1_node, cluster, placement, rank_set,
        )

        # Phase D：comm node 用 placement 反推 scope + disable_hier，重算 duration
        # （v1 parallel_mapper 注入 comm 时 scope 可能为 None / 误判，例如 HSDP
        # xgroup AR 之前 hier_switch_64 物理不可达；v2 用 placement 自动修）
        node_duration = v1_node.duration
        node_extras = dict(v1_node.extras)
        if (
            recompute_comm_durations
            and v1_node.node_type == "comm"
            and rank_set
            and v1_node.op_class in {"allreduce", "allgather", "reducescatter",
                                     "alltoall", "broadcast", "p2p"}
        ):
            try:
                new_dur, resolved_scope, disable_hier = _recompute_comm_duration(
                    v1_node, cluster, placement, rank_set,
                )
                node_duration = new_dur
                node_extras["v2_resolved_scope"] = resolved_scope
                node_extras["v2_disable_hier"] = disable_hier
                node_extras["v1_duration"] = v1_node.duration  # 留 v1 数字方便对账
            except Exception as e:  # noqa: BLE001
                node_extras["v2_recompute_failed"] = str(e)

        # deps：stream 内顺序 + 跨流数据依赖
        # **Phase F+ P0**：comm stream 不 track 顺序 dep (NIC 可多 stream 并发);
        # 物理 contention 由 fair share 资源池管。
        # **Phase F+ P2 重要修正 (本次)**：v1 ComputeNode 没显式 deps 字段, 之前
        # v2 只用 "同 stream 上一个 op" 当 dep, 但跨流数据 dep (rmsnorm→qkv→fa→
        # out_proj, 不同 stream) 完全没编码 → 结果 FA 跟 cube QKV 在 t=0 同时 fire,
        # 物理错。修正: compute 节点额外 dep 在 last_compute_id (任何 stream 的最
        # 后一个 compute), 实现 per-rank compute 序列化 (这是 v1 graph 的隐式约定:
        # 节点按拓扑序 emit, 相邻 compute 节点天然有数据 dep)。
        #
        # 规则总览:
        #   - compute (tensorcore/flash_attn/vector): dep on previous compute (any
        #     stream, per-rank serial) — 解决 cross-stream data dep 问题
        #   - copy / host_dispatch: stream 内顺序 (独占硬件, 物理串行)
        #   - comm: 不 track stream 顺序 (NIC 可并发); _POST_COMPUTE_COMM 类
        #     (a2a/AR/RS) 显式 dep on last_compute_id (这些 comm 输入是 compute 输出)
        # 先解析 layer_idx (后面 dag_node 也用; 提前算便于 P3 same-layer check)
        layer_idx_pre = _parse_layer_idx(v1_node.name)

        deps: list[str] = []

        # **D2 (2026-05): v1 explicit_deps 优先**
        # 如果 v1 ComputeNode 显式声明 deps (domino_ep chunk 化用), honor 它们,
        # 跳过 pattern match dep 推导 (用户显式控制完整 dep 关系)。
        # explicit_deps 是 v1 node name 列表, 通过 v1_name_to_v2_id 解析。
        # 注: 仍会经过下方 prefetch chain / _POST_COMPUTE_COMM 等通用规则,
        # 仅替代 P2/P3/B19/B20 这些 compute-specific pattern match。
        v1_explicit = getattr(v1_node, "explicit_deps", ())
        if v1_explicit:
            for v1_dep_name in v1_explicit:
                v2_dep_id = v1_name_to_v2_id.get(v1_dep_name)
                if v2_dep_id and v2_dep_id not in deps:
                    deps.append(v2_dep_id)
            # explicit_deps 接管 compute-side pattern match — 跳过 P2/P3/B19/B20
            # (但 prefetch comm chain 和 _POST_COMPUTE_COMM 仍可应用)
        elif v1_node.node_type == "compute":
            # **Phase F+ P2**: per-rank compute serial (跨流也要等)
            if last_compute_id is not None:
                deps.append(last_compute_id)
            # **Phase F+ P3**: a2a → consumer 跨流数据依赖 (仅 same layer + same phase)
            nm = v1_node.name
            if (
                last_a2a_dispatch is not None
                and _A2A_DISPATCH_CONSUMER.search(nm)
                and last_a2a_dispatch[1] == layer_idx_pre
                and last_a2a_dispatch[2] == v1_node.phase
            ):
                # routed_expert_* 必须等 a2a_dispatch (tokens 送达)
                if last_a2a_dispatch[0] not in deps:
                    deps.append(last_a2a_dispatch[0])
                # 消耗后清空 (后续 routed_* via per-rank-serial 间接 dep 上来)
                last_a2a_dispatch = None
            if (
                last_a2a_combine is not None
                and _A2A_COMBINE_CONSUMER.search(nm)
                and last_a2a_combine[1] == layer_idx_pre
                and last_a2a_combine[2] == v1_node.phase
            ):
                # moe_combine 必须等 a2a_combine (tokens 回来)
                if last_a2a_combine[0] not in deps:
                    deps.append(last_a2a_combine[0])
                last_a2a_combine = None
            # **B19 (TP-AR consumer)**: 同 layer + 同 phase 下一个 compute 必须等
            # TP-AR (residual_add 需要 AR 后完整 activation)。AR 后第一个 compute
            # 消费一次, 后续 compute 通过 per-rank-serial 间接 dep 上来。
            key_tp = (layer_idx_pre, v1_node.phase)
            if key_tp in last_tp_ar:
                tp_ar_id = last_tp_ar[key_tp]
                if tp_ar_id not in deps:
                    deps.append(tp_ar_id)
                del last_tp_ar[key_tp]
            # **B20 (ZeRO-3 AG consumer)**: 同 layer + 同 phase first compute 必须
            # 等 zero3_ag (拿 params)。一旦消费即清空; 后续同 layer compute 通过
            # per-rank-serial 间接 dep 上来。
            key_ag = (layer_idx_pre, v1_node.phase)
            if key_ag in last_zero3_ag:
                ag_id = last_zero3_ag[key_ag]
                if ag_id not in deps:
                    deps.append(ag_id)
                del last_zero3_ag[key_ag]
        elif stream_kind != "comm":
            # copy / host_dispatch: stream 内顺序
            prev_on_stream = last_on_stream[stream_kind]
            if prev_on_stream is not None:
                deps.append(prev_on_stream)
        # _POST_COMPUTE_COMM 必须等前面的 compute（v1 行为）
        # **G1 修 (2026-05)**: pp_send_* 必须等 fwd/bwd compute 算完才能 send
        # (送的是 activation/gradient, NIC 不能 prefetch 没算出的数据)。 之前
        # `op_class == "p2p"` 一刀切 is_prefetch=True 让 pp_send_fwd_*.deps=()
        # 在 t=0 就 fire — 物理错, 偷掉 fwd compute critical path。
        # pp_recv_* 仍是 prefetch (NIC 异步 post recv buffer, 跟 compute 并发 OK)。
        is_pp_send = (
            v1_node.op_class == "p2p" and "send" in (v1_node.name or "")
        )
        is_prefetch = (
            bool(v1_node.extras.get("prefetch", False))
            or (v1_node.op_class == "p2p" and not is_pp_send)   # pp_recv_* only
        )
        # **关键**: _POST_COMPUTE_COMM 集合不含 "p2p", 所以原 if 分支不会覆盖 send。
        # 新增专门给 pp_send_* 加 last_compute_id dep:
        if (
            v1_node.node_type == "comm"
            and (v1_node.op_class in _POST_COMPUTE_COMM or is_pp_send)
            and not is_prefetch
            and last_compute_id is not None
            and last_compute_id not in deps
        ):
            deps.append(last_compute_id)

        # **B 三修微调(2026-05): prefetch comm issue order serialization**
        # NIC 物理只有 1 根线, 多个 prefetch collective 应按 issue order 串行 fire
        # (而不是 t=0 一起并发, 看似乐观但 visual 上一团大块 + fair share 把 N 个
        # AG 各拉 N×nominal)。串行 fire 后:
        #   - L0 AG fire t=0 → done at nominal (~1ms 单 user 全带宽)
        #   - L0 compute deps on L0 AG → emb 在 ~1ms 启动 (而非 17ms fair share)
        #   - L1 AG fire 在 L0 AG done 后 → 与 L0 compute 重叠 → 真正 pipeline
        # 分两个 channel:
        #   - zero3_ag / 其它 collective prefetch → last_prefetch_collective chain
        #   - pp_p2p → last_prefetch_p2p chain (NCCL p2p stream 独立)
        if v1_node.node_type == "comm" and is_prefetch:
            if v1_node.op_class == "p2p":
                if last_prefetch_p2p is not None and last_prefetch_p2p not in deps:
                    deps.append(last_prefetch_p2p)
            else:
                if (last_prefetch_collective is not None
                        and last_prefetch_collective not in deps):
                    deps.append(last_prefetch_collective)

        # **BBB-P2 (2026-05-27)**: ZeRO-3 limit_all_gathers cap — AG[i] 必须等
        # in-flight AG 中最早的 layer's last compute 完成, 限制最多 2 个 full
        # unsharded weight 同时在 GPU (跟 PyTorch FSDP `limit_all_gathers=True` 一致)。
        if (
            v1_node.node_type == "comm"
            and v1_node.op_class == "allgather"
            and v1_node.extras.get("zero3")
            and layer_idx_pre is not None
        ):
            if len(pending_ag_layers) >= _MAX_CONCURRENT_AG_WEIGHTS:
                # cap 触发: 取最老 in-flight AG 对应 (layer, phase) 的 last compute
                old_key = pending_ag_layers.pop(0)
                cap_dep = layer_last_compute_seen.get(old_key)
                if cap_dep is not None and cap_dep not in deps:
                    deps.append(cap_dep)
            pending_ag_layers.append((layer_idx_pre, v1_node.phase))

        # layer_idx 解析（从 name 拿）
        layer_idx = layer_idx_pre   # 复用上面 P3 算好的

        dag_node = DagNode(
            node_id=node_id,
            op_class=v1_node.op_class,
            node_type=v1_node.node_type,
            phase=v1_node.phase,
            stream_kind=stream_kind,
            rank_set=rank_set,
            mb_idx=mb_idx,
            layer_idx=layer_idx,
            stage_idx=stage_idx,      # Phase 0: PP stage 路由 (per-die 显存/调度)
            duration=node_duration,   # Phase D: 可能被 _recompute_comm_duration 重写
            flops_useful=v1_node.flops_useful,
            flops_hw=v1_node.flops_hw,
            mem_bytes=v1_node.mem_bytes,
            work_demand=demand,
            primary_resource=primary,
            deps=tuple(deps),
            # **EEE-2 修 (2026-05-27)**: 透传 MemoryObject lifecycle inputs/outputs
            # 从 v1 ComputeNode (默认空 tuple, 向后兼容)
            # **Phase 0**: 经 _ns_obj 给 per-mb activation 加 mb 命名空间 (默认 no-op)
            inputs=tuple(_ns_obj(o) for o in getattr(v1_node, "inputs", ())),
            outputs=tuple(_ns_obj(o) for o in getattr(v1_node, "outputs", ())),
            extras=node_extras,
        )

        # Phase F+ P0：bucket pipelining DAG 展开（plan §4 §13b）
        # bwd DP grad AR / HSDP xgroup AR / ZeRO-2 grad/param 都拆成 N 个串行
        # bucket node，让 last bucket 自然暴露 critical path（不是 dur/N 公式 hack）。
        # v1 simulator 用 bucket_floor + hideable 后处理；v2 直接拆 DAG → DAG
        # scheduling 自然给出 hide ratio（plan §1 设计目标）。
        bucket_nodes = _maybe_split_into_buckets(
            dag_node, v1_node, mb_idx=mb_idx, stage_idx=stage_idx, seq=seq,
        )
        if bucket_nodes:
            # 替换原 dag_node 为 N 个 bucket 链
            for bn in bucket_nodes:
                dag_nodes[bn.node_id] = bn
            # 更新 last_on_stream 指向最后 1 个 bucket（保持 stream 顺序 invariant）
            last_on_stream[stream_kind] = bucket_nodes[-1].node_id
            committed_id = bucket_nodes[-1].node_id  # P3: a2a tracking 用 final bucket
        else:
            dag_nodes[node_id] = dag_node
            last_on_stream[stream_kind] = node_id
            committed_id = node_id
        if v1_node.node_type == "compute":
            # **G2 修 (2026-05)**: `*_bwd_weight` op 不更新 last_compute_id,
            # 让后续 op 仍 dep on prev `*_bwd_input` (activation grad)。 物理:
            # bwd_weight (产 ∂L/∂W) 跟下一 op (consumer of activation grad) 物理
            # 在不同 engine, 应并发不串行。 原 P2 per-rank-serial 让 swiglu_bwd
            # dep on down_bwd_weight 是过度安全 — cube/vector engine 物理上独立,
            # bwd_weight 跟 swiglu_bwd 可同时跑。
            if "_bwd_weight" not in (v1_node.name or ""):
                last_compute_id = committed_id
            # **BBB-P2 (2026-05-27)**: 维护 (layer, phase) → last compute v2 id
            # 让 ZeRO-3 AG cap 知道哪个 compute 完成时可释放 in-flight weight。
            if (
                layer_idx_pre is not None
                and v1_node.phase in ("fwd", "bwd")
            ):
                layer_last_compute_seen[(layer_idx_pre, v1_node.phase)] = committed_id
        # **D2 (2026-05)**: 维护 v1 name → v2 id 映射, 让后续 explicit_deps resolve。
        # 同名时后者覆盖 (bucket pipelining 取最后 bucket; chunk 化 chunk{i}
        # suffix 保 unique 不冲突)
        v1_name_to_v2_id[v1_node.name] = committed_id
        # **Phase F+ P3**: 追踪 a2a comm 让下一个 consumer 等它 (same layer + phase)
        if v1_node.node_type == "comm" and v1_node.op_class == "alltoall":
            nm = v1_node.name
            # combine = "reverse" 或 "combine" 关键词; 否则 dispatch
            is_combine = ("reverse" in nm) or ("combine" in nm)
            if is_combine:
                last_a2a_combine = (committed_id, layer_idx_pre, v1_node.phase)
            else:
                last_a2a_dispatch = (committed_id, layer_idx_pre, v1_node.phase)
        # **Phase F++ B19**: 追踪 TP-AR (non-prefetch allreduce, dim="tp")
        # 让下一个同 layer + phase compute 等它 (residual_add 消费 AR 输出)。
        is_node_prefetch = bool(v1_node.extras.get("prefetch", False))
        if (v1_node.node_type == "comm"
                and v1_node.op_class == "allreduce"
                and v1_node.extras.get("dim") == "tp"
                and not is_node_prefetch):
            last_tp_ar[(layer_idx_pre, v1_node.phase)] = committed_id
        # **Phase F++ B20**: 追踪 ZeRO-3 AG (extras['zero3']=True + allgather)
        # 让 same layer + phase first compute 等它 (rmsnorm1 consume params)。
        if (v1_node.node_type == "comm"
                and v1_node.op_class == "allgather"
                and v1_node.extras.get("zero3")):
            last_zero3_ag[(layer_idx_pre, v1_node.phase)] = committed_id

        # **B 三修微调**: 更新 prefetch chain 指针 (issue order 串行)
        if v1_node.node_type == "comm" and is_prefetch:
            if v1_node.op_class == "p2p":
                last_prefetch_p2p = committed_id
            else:
                last_prefetch_collective = committed_id

    # **Phase F++ B21**: Offload h2d/d2h 节点注入 (per-layer copy node)
    # v1 是 simulator 末尾后处理 (`_emit_offload_swap_events`, simulator.py:785) 直接
    # 加 exposed time 到 iter_time, 不进 DAG; v2 直接造 DAG 节点跟 compute 做真实
    # dep edge, 让 scheduler 自然算 overlap (plan §13b)。
    #
    # 每层 1 对 h2d/d2h:
    #   - h2d_L_fwd: deps = L.fwd_last_compute (offload 紧跟 fwd; 无 compute consumer
    #                因为 forward 不需要等 h2d 完成, h2d 异步)
    #   - d2h_L_bwd: entry (deps=[]), 在 copy stream 上 prefetch; L.bwd_first_compute
    #                deps on d2h_L_bwd (bwd 必须等 activation 拿回)
    # rc_factor (跟 v1 一致): selective=0.7, sublayer=0.5, fine_grained=0.4, full=0.1
    if strategy.offload_activations:
        _inject_offload_copy_nodes(
            dag_nodes, model, strategy, cluster, mb_idx, stage_idx, rep_rank,
            enable_memory_lifecycle=enable_memory_lifecycle,
        )

    # **KKK-7 修 (2026-05-28)**: fine-grained activation offload (op-level d2h/h2d
    # for 大 ACTIVATION). 跟 _inject_offload_copy_nodes (layer-boundary) 互补,
    # 不依赖 strategy.offload_activations (独立 flag, opts.enable_fine_grained_offload)。
    if enable_fine_grained_offload:
        _inject_fine_grained_offload_nodes(
            dag_nodes, cluster, mb_idx, stage_idx, rep_rank,
            enable_memory_lifecycle=enable_memory_lifecycle,
            min_size_bytes=fine_grained_offload_min_size_bytes,
        )

    # **Phase F++ B22**: HSDP/DP grad AR bucket deps 重分布到 bwd compute chain。
    # 之前: bucket_0 dep on dag_node.deps (= 该 comm emit 时的 last_compute_id =
    #       embedding bwd, 最后一个 compute), bucket_i+1 chain to bucket_i.
    #       → 所有 838 buckets 在 embedding bwd done 之后才能 fire → iter 末
    #         serial 暴露 ~50ms.
    # 物理: DDP 是 grad-ready-driven, 每个 layer bwd 出 grad 后填 bucket, 满即
    #       fire AR. bucket_0 = 第一个填满的 = 最早 layer 的 grad (bwd 反向 →
    #       layer N bwd 第一个 done). bucket_last = embedding grad.
    # 修法: 收集 bwd compute (按 emit 顺序), bucket_i.deps = (bucket_{i-1},
    #       bwd_compute[i * N_bwd / N_buckets]). Bucket 0 dep on EARLY bwd → 提前
    #       fire 跟后续 bwd compute 重叠。
    _redistribute_bucket_deps_to_bwd_chain(dag_nodes)

    # entry / exit 算
    in_degree = {nid: 0 for nid in dag_nodes}
    out_degree = {nid: 0 for nid in dag_nodes}
    for nid, node in dag_nodes.items():
        for dep in node.deps:
            if dep in in_degree:
                in_degree[nid] += 1
                out_degree[dep] += 1
    entry_ids = tuple(sorted(nid for nid, d in in_degree.items() if d == 0))
    exit_ids = tuple(sorted(nid for nid, d in out_degree.items() if d == 0))

    return Dag(
        nodes=dag_nodes,
        entry_ids=entry_ids,
        exit_ids=exit_ids,
        rank_placement=placement,
    )


# ─────────────────────── 推断 helpers ───────────────────────


def _parse_layer_idx(name: str) -> int | None:
    """从 v1 node.name 拿 layer index，e.g. "L7/qkv_fwd" → 7。"""
    for tok in name.split("/"):
        if tok.startswith("L") and tok[1:].isdigit():
            return int(tok[1:])
    return None


def _infer_rank_set(
    v1_node: ComputeNode,
    model: ModelConfig,
    strategy: ParallelStrategy,
    placement: RankPlacement,
    *,
    stage_idx: int,
    rep_rank: int,
) -> frozenset[int]:
    """推断 v1 node 在 v2 schema 里的 rank_set。

    **A2 性能优化(2026-05)**: 内部委托给 `_infer_rank_set_cached`(LRU cache 512),
    按 hashable 输入 key 缓存结果。profile 显示原版每 build 调 373 次, cumtime
    0.043s(tottime 11.93%) → cache hit 后预期 ~0.005s。同 placement / strategy
    跨 candidate sweep 时 hit 率更高。
    """
    return _infer_rank_set_cached(
        node_type=v1_node.node_type,
        op_class=v1_node.op_class,
        dim=v1_node.extras.get("dim"),
        n_ranks=int(v1_node.extras.get("n_ranks", 0) or 0),
        hsdp_xgroup=bool(v1_node.extras.get("hsdp_xgroup", False)),
        stage_idx=stage_idx,
        rep_rank=rep_rank,
        hsdp_group_size=strategy.hsdp_group_size,
        attn_dp=strategy.attn_dp,
        pp=strategy.pp,
        placement_id=id(placement),
        _placement=placement,   # 不进 key, 仅供函数内部使用
    )


@functools.lru_cache(maxsize=512)
def _infer_rank_set_cached_keyed(
    node_type: str,
    op_class: str,
    dim: str | None,
    n_ranks: int,
    hsdp_xgroup: bool,
    stage_idx: int,
    rep_rank: int,
    hsdp_group_size: int | None,
    attn_dp: int,
    pp: int,
    placement_id: int,
    # 注: _placement 不进此函数 — id(placement) 已 key 化, 实际 placement 对象
    # 通过 module-level dict (_placement_by_id) 解引用
) -> frozenset[int]:
    """实际计算 rank_set。所有输入都是 hashable, lru_cache 安全。"""
    placement = _placement_by_id.get(placement_id)
    if placement is None:
        # placement object 已被释放(罕见), fallback 报错
        raise RuntimeError(
            f"placement id={placement_id} 不在 _placement_by_id; "
            f"_infer_rank_set 调用前应先 _register_placement(placement)"
        )

    if node_type == "compute":
        return frozenset({rep_rank})

    if dim == "tp":
        rs = get_collective_rank_set(placement, "tp", 0)
        return rs if rs else frozenset()
    if dim == "ep":
        rs = get_collective_rank_set(placement, "ep_group", 0)
        return rs if rs else frozenset()
    if dim == "dp":
        # **B17 修正 (Phase F++)**: 反查 (pp=0, dp=0..attn_dp-1, sp=0, tp=0) 的 rank
        ranks_dp: set[int] = set()
        for rank, dims in placement.rank_to_dims.items():
            if (dims.get("pp", 0) == 0
                    and dims.get("sp", 0) == 0
                    and dims.get("tp", 0) == 0):
                ranks_dp.add(rank)
        return frozenset(ranks_dp)
    if dim == "hsdp":
        # **B23 修复 (2026-05)**: 区分两种 HSDP comm
        if not hsdp_group_size:
            return frozenset()
        if hsdp_xgroup:
            return get_hsdp_leader_rank_set(placement, hsdp_group_size, attn_dp)
        return get_hsdp_intra_group_rank_set(
            placement, hsdp_group_size, group_idx=0,
        )
    if dim == "pp" or op_class == "p2p":
        next_stage = stage_idx + 1 if stage_idx + 1 < pp else max(stage_idx - 1, 0)
        return get_pp_p2p_rank_set(placement, stage_idx, next_stage)

    # 兜底
    if n_ranks > 0:
        return frozenset(range(n_ranks))
    return frozenset()


# **A2 cache 辅助**: placement object 不能直接进 lru_cache key(unhashable +
# 大对象), 用 id(placement) → placement 弱引用 dict 桥接。每次 build 前
# `_register_placement` 注册, build 完成时通过 weakref 自动清理。
import weakref as _weakref
_placement_by_id: "_weakref.WeakValueDictionary[int, RankPlacement]" = (
    _weakref.WeakValueDictionary()
)


def _register_placement(placement: RankPlacement) -> None:
    """注册 placement 到模块级 dict, 让 _infer_rank_set_cached_keyed 能反查。"""
    _placement_by_id[id(placement)] = placement


def _infer_rank_set_cached(
    *,
    node_type: str,
    op_class: str,
    dim: str | None,
    n_ranks: int,
    hsdp_xgroup: bool,
    stage_idx: int,
    rep_rank: int,
    hsdp_group_size: int | None,
    attn_dp: int,
    pp: int,
    placement_id: int,
    _placement: RankPlacement,
) -> frozenset[int]:
    """thin wrapper: 注册 placement 再调 cache。"""
    _register_placement(_placement)
    return _infer_rank_set_cached_keyed(
        node_type=node_type,
        op_class=op_class,
        dim=dim,
        n_ranks=n_ranks,
        hsdp_xgroup=hsdp_xgroup,
        stage_idx=stage_idx,
        rep_rank=rep_rank,
        hsdp_group_size=hsdp_group_size,
        attn_dp=attn_dp,
        pp=pp,
        placement_id=placement_id,
    )


# op_class → primary_resource 路由表
# 跟 doc/仿真原理.md §1 op 分类一致
_OP_PRIMARY: dict[str, PrimaryResource] = {
    # cube-bound
    "gemm": "cube",
    "lm_head": "cube",
    "muon_optimizer": "cube",
    "moe_router": "cube",
    # FA (special, occupies cube + vector)
    "flash_attn": "fa",
    "mla_attn": "fa",
    # memory-bound vector ops (HBM 主导)
    "rmsnorm": "hbm",
    "swiglu": "hbm",
    "rope": "hbm",
    "add": "hbm",
    "mul": "hbm",
    "loss": "hbm",
    "embedding": "hbm",
    "moe_combine": "hbm",
    "moe_alltoall_compute": "hbm",
    "optimizer": "hbm",  # AdamW state-heavy, HBM-bound
    # comm
    "alltoall": "tier",
    "allreduce": "tier",
    "allgather": "tier",
    "reducescatter": "tier",
    "broadcast": "tier",
    "p2p": "tier",
}


def _infer_primary_resource(op_class: str) -> PrimaryResource:
    return _OP_PRIMARY.get(op_class, "cube")


def _infer_demand_and_primary(
    v1_node: ComputeNode,
    cluster: ClusterConfig,
    placement: RankPlacement,
    rank_set: frozenset[int],
) -> tuple[ResourceDemand, PrimaryResource]:
    """从 v1 node 拆出 ResourceDemand + primary_resource。

    简化推断：
    - compute node：按 op_class 决定哪类 flops；hbm_bytes 直接拿 v1 mem_bytes
    - comm node：按 dim 决定 nic_bytes / tier_bytes
    """
    primary = _infer_primary_resource(v1_node.op_class)
    demand = ResourceDemand()

    if v1_node.node_type == "compute":
        flops = v1_node.flops_hw or v1_node.flops_useful
        # 按 stream/op_class 分到 cube/vector/fa
        if v1_node.stream == "tensorcore":
            demand.cube_flops = flops
        elif v1_node.stream == "flash_attn":
            demand.fa_flops = flops
        else:  # vector / other
            demand.vector_flops = flops
        demand.hbm_bytes = v1_node.mem_bytes
    else:  # comm node
        # 用 placement 反推 tier；填 tier_bytes
        # **D16 (2026-05) Stage 3 简化**: hier comm 跨多 tier 时, ALL 跨过的
        # tier (除 intra_package) 都填 tier_bytes, 让 timeline tier_link lane
        # 在 comm 期间显示真实带宽使用 (不再只 outermost)。
        # 物理对应: hier_AR (e.g. hier_switch_64 on 8192 dies) 既用 switch_64 内
        # tier (RS+AG), 也用 outer tier (cross-domain AR), 单纯只填 outermost 让
        # inner tier_link lane 全程 0% 不真实。
        # 字节分配 (简化): 每个 spanned tier 都填 mem_bytes (over-count 但 timeline
        # 视觉对; Stage 4 后用 _hierarchical_* 公式精确拆 RS/AG/AR 比例)。
        if rank_set and placement is not None:
            try:
                tier_name, disable_hier = placement.resolve_collective_tiers(rank_set)
                spanned_tiers = _compute_spanned_tiers(
                    rank_set, placement, cluster, tier_name, disable_hier,
                )
                demand.tier_bytes = {t: v1_node.mem_bytes for t in spanned_tiers}
            except Exception:
                pass
        # NIC uplink 也参与（inter-node collective 通过 NIC 进 fabric）
        # 简化版：跨 outer tier 时算 nic_bytes，否则 0
        tiers = list(cluster.tiers())
        outer_name = tiers[-1].name if tiers else None
        if outer_name and outer_name in demand.tier_bytes:
            demand.nic_bytes = v1_node.mem_bytes
        # **N 修 (2026-05)**: comm 节点对 HBM 带宽的抢占建模。
        # 物理: NCCL/HCCL 集合通信 device buffer 在 HBM 上 ——
        #   - send: read HBM (gather data to NIC/intra-link)
        #   - recv: write HBM (scatter received from NIC/intra-link)
        # total HBM 流量 ≈ 2 × per_rank_bytes (R+W 各 1×)。
        # hier comm 不重复 count: per-rank 一次进出 HBM, transit tier (intra/inter
        # mix) 不再过 HBM —— 用一次 send + 一次 recv 总结流量。
        # 简化用 2× factor (跟 NCCL bus_BW convention ring AR factor 2(N-1)/N 一致)。
        #
        # 之前 (bug): comm 节点 hbm_bytes = 0 → simulator HBM fair share 不算 comm,
        # vector op 跟 comm 并发不抢 HBM, iter_time 偏乐观。 N 修后 comm 进 HBM
        # drain (Patch B 改 _build_shared_demand condition 放宽 "tier" primary)。
        demand.hbm_bytes = 2.0 * v1_node.mem_bytes

    return demand, primary


def _compute_spanned_tiers(
    rank_set: frozenset[int],
    placement,
    cluster,
    selected_tier_name: str,
    disable_hier: bool,
) -> list[str]:
    """**D16 (2026-05)**: 返回 comm 跨过的所有 tier 名 list (除 intra_package),
    给 tier_bytes multi-key 填充用。

    判定逻辑 (统一忽略 disable_hier):
    - 收集 rank_set 在每个 tier 上散布的 domain 数
    - 若散布 ≥ 2 domain → 该 tier 物理上承载流量, 填 tier_bytes
    - selected_tier_name 始终包含 (algo 最外层选的 tier)

    **关键**: disable_hier 是 **algorithm** 选择 (ring vs hier), 不是 **物理 link
    使用**。 即使 disable_hier=True 走 ring, 物理上 ring 边横跨 inner switch /
    rack 链路 → 这些 tier 仍消耗带宽, 应在 timeline 显示。

    e.g. flat ring AR on 8192 dies 跨 switch_64 / superpod_1024 / inter_superpod_8192:
       即使 disable_hier=True, ring 经过的 inner tier 都用到 → 全填
       → 返 ["switch_64", "superpod_1024", "inter_superpod_8192"]

    e.g. AR on 8 NVL dies 全在 intra_node 内 (rank_set 1 个 switch_64 domain 内):
       selected = "intra_node" (假设是它), 内层无散布
       → 返 ["intra_node"]
    """
    tiers = [t for t in cluster.tiers() if t.name != "intra_package"]
    if not tiers:
        return [selected_tier_name]
    # 找 selected_tier 在 tier list 里的位置
    try:
        selected_idx = next(
            i for i, t in enumerate(tiers) if t.name == selected_tier_name
        )
    except StopIteration:
        return [selected_tier_name]
    # 收集 rank_set 在每个 inner tier 上的 domain 散布
    dies = {placement.rank_to_die[r] for r in rank_set if r in placement.rank_to_die}
    if not dies:
        return [selected_tier_name]
    result: list[str] = []
    for inner_tier in tiers[:selected_idx]:
        inner_ds = inner_tier.domain_size
        blocks = {d // inner_ds for d in dies}
        if len(blocks) >= 2:
            # rank_set 在 inner_tier 上散布多 domain → 物理 link 承载流量
            result.append(inner_tier.name)
    result.append(selected_tier_name)
    return result


# ─────────────────────── Phase F+ P0：bucket pipelining ───────────────────


# 哪些 v1 注入的 comm node 是「bwd DP-side collective」可以走 bucket pipelining：
# - HSDP cross-group AR (`extras["hsdp_xgroup"]=True`)
# - ZeRO-1 / ZeRO-2 末段 dp_grad_allreduce / zero2_grad / zero2_param
# - 都有 v1 注入的 extras["bucket_count"] / ["single_bucket_time"] 字段
# 同 v1 simulator._POST_COMPUTE_COMM is_bwd_dp_collective 判断逻辑
_BUCKETABLE_NAME_PATTERNS = (
    "dp_grad_allreduce", "hsdp_xgroup", "zero2_grad", "zero2_param",
)


def _is_bucketable_comm(v1_node: ComputeNode) -> bool:
    """判断 v1 comm node 是不是 bwd DP-side collective，能拆 bucket。"""
    if v1_node.node_type != "comm":
        return False
    if v1_node.op_class != "allreduce":
        return False
    if v1_node.extras.get("hsdp_xgroup"):
        return True
    if v1_node.extras.get("zero2_grad") or v1_node.extras.get("zero2_param"):
        return True
    name = v1_node.name or ""
    return any(pat in name for pat in _BUCKETABLE_NAME_PATTERNS)


def _inject_offload_copy_nodes(
    dag_nodes: dict,
    model: ModelConfig,
    strategy: ParallelStrategy,
    cluster: ClusterConfig,
    mb_idx: int,
    stage_idx: int,
    rep_rank: int,
    *,
    enable_memory_lifecycle: bool = False,
) -> None:
    """Phase F++ B21 + DDD 修 (2026-05-27): 为 strategy.offload_activations=True
    注入 d2h (GPU→host offload) / h2d (host→GPU prefetch) copy 节点。

    **DDD 命名修正**: 旧版 v2 把 h2d/d2h 命名颠倒了 (h2d_fwd 实际是 GPU→host)。
    现按 CUDA 标准命名:
      - **d2h** = DEVICE → HOST (GPU→host, offload swap, fwd 后启动)
      - **h2d** = HOST → DEVICE (host→GPU, prefetch load, bwd 前启动)

    跟 v1 `simulator._emit_offload_swap_events` 同物理公式 (activation bytes /
    pcie BW), 但作 DAG 节点而非后处理。每层 1 对:
      - d2h_L_fwd: copy stream, deps=L.fwd_last_compute, 无 compute consumer
                   (异步, 但 h2d_L_bwd 必须等它完成 — DDD-2)
      - h2d_L_bwd: copy stream, deps=(d2h_L_fwd,) (offload 完才能 prefetch);
                   L.bwd_first_compute deps on it (bwd 必须等 activation 拉回)
    """
    import dataclasses

    # rc_factor: 跟 v1 一致
    rc_factor = {
        "none": 1.0, "selective": 0.7, "sublayer": 0.5,
        "fine_grained": 0.4, "full": 0.1,
    }.get(strategy.recompute, 1.0)

    # activation bytes per layer per mb (Megatron formula, 跟 v1 同口径)
    hidden = getattr(model, "hidden_size", 4096)
    attn_tp = max(getattr(strategy, "attn_tp", 1), 1)
    act_coef = 10.0 + 24.0 / attn_tp
    activation_bytes = (
        strategy.micro_batch * strategy.seq_len * hidden * act_coef * rc_factor
    )

    gpu_spec = cluster.nodes[0].gpu_specs
    pcie_bw = getattr(gpu_spec, "pcie_bandwidth", 32e9) or 32e9
    PCIE_UTIL = 0.65   # DMA / PCIe bus 实测利用率 (跟 v1 一致)
    effective_pcie = pcie_bw * PCIE_UTIL
    copy_dur = activation_bytes / max(effective_pcie, 1.0)
    if copy_dur <= 0:
        return

    # 1) 按 layer 找 fwd_last_compute 跟 bwd_first_compute
    # **FFF-B2 (2026-05-28)**: 同时找 fwd_first 跟 bwd_last 给 dep chain 用
    from collections import defaultdict
    fwd_last_per_layer: dict[int, tuple[str, float]] = {}  # layer → (nid, max_end_approx)
    bwd_first_per_layer: dict[int, str] = {}    # layer → first nid (lowest seq)
    fwd_first_per_layer: dict[int, str] = {}    # FFF-B2: 给 d2h→fwd_first dep 用
    bwd_last_per_layer: dict[int, str] = {}     # FFF-B2: 给 h2d→bwd_last dep 用
    # 用 dict insertion order = v1 emit order, 等价 seq 排序
    fwd_seen = defaultdict(list)  # layer → list of fwd compute nid (in order)
    bwd_seen = defaultdict(list)
    for nid, n in dag_nodes.items():
        if n.layer_idx is None or n.node_type != "compute":
            continue
        if n.phase == "fwd":
            fwd_seen[n.layer_idx].append(nid)
        elif n.phase == "bwd":
            bwd_seen[n.layer_idx].append(nid)
    for L, ids in fwd_seen.items():
        if ids:
            fwd_last_per_layer[L] = ids[-1]   # last fwd compute (insertion order)
            fwd_first_per_layer[L] = ids[0]   # FFF-B2: first fwd compute
    for L, ids in bwd_seen.items():
        if ids:
            bwd_first_per_layer[L] = ids[0]   # first bwd compute
            bwd_last_per_layer[L] = ids[-1]   # FFF-B2: last bwd compute

    # 2) 为每个有 fwd_last 的 layer 加 d2h node (DDD: GPU → host offload)
    # **EEE-2d (2026-05-27)** + **YYY 修 (2026-05-28)**: d2h node.inputs 改成收集
    # 该 layer **全部** fwd compute 节点的 output activation (= layer 内所有 act_*
    # obj_id 的 union), 让 swap 把整层 activation 全搬 host。
    #
    # YYY 之前 (EEE-2d): 只搬 act_residual_ffn (layer boundary, ~60 MB),
    # 漏 qkv/fa/attn_out/swiglu/expert 等 op output (~每个 50-200 MB), 一个 layer
    # 实际持有 1-2 GB 但只搬走 60 MB → GPU 持续累, Host 几乎不涨, 用户截图 bug。
    #
    # PyTorch FSDP `offload_activations=True` 真实行为: 整 layer fwd 完, 把
    # **autograd graph 持有的整 layer saved_tensors** d2h, 不只 layer boundary。
    # 这里收集 fwd compute outputs 模拟此行为。 outputs 跟 inputs 同 (swap 仅改 owner)。
    copy_rank_set = frozenset({rep_rank})
    pcie_demand = ResourceDemand(pcie_bytes=activation_bytes)
    offload_seq = 0
    # 记 d2h_fwd 节点 id 供后续 h2d_bwd dep 用 (DDD-2: prefetch 必须等 offload 完)
    d2h_fwd_id_per_layer: dict[int, str] = {}
    # YYY: per-layer activation obj_id 收集 (取 fwd compute outputs union, 去重)
    layer_act_objs: dict[int, tuple[str, ...]] = {}
    for L, fwd_nids in fwd_seen.items():
        seen_objs: set[str] = set()
        ordered_objs: list[str] = []
        for nid in fwd_nids:
            n = dag_nodes.get(nid)
            if n is None:
                continue
            for out_obj in (n.outputs or ()):
                # 只收 ACTIVATION (= 跟 layer prefix 一致的 act_* obj_id),
                # 避免误收 param_ / 跨 layer 共享 obj_id (e.g. param_lm_head)
                if out_obj in seen_objs:
                    continue
                tail = out_obj.rsplit("/", 1)[-1]
                if not tail.startswith("act_"):
                    continue
                # 只收本 layer 的 obj_id (= prefix 含 "L{L}/")
                if f"L{L}/" not in out_obj and not out_obj.startswith(f"L{L}/"):
                    continue
                seen_objs.add(out_obj)
                ordered_objs.append(out_obj)
        layer_act_objs[L] = tuple(ordered_objs)
    # **FFF-B2 (2026-05-28)**: lifecycle=True 时启用 offload backpressure dep chain。
    # cap = 2 跟 BBB-P2 _MAX_CONCURRENT_AG_WEIGHTS 一致, 物理对应 PyTorch FSDP
    # offload 真实 in-flight 层数 (PCIe pipeline)。 把 fwd_first[L+cap] dep on
    # d2h[L], 让 scheduler 物理强制 "新 fwd 等老 d2h 完才能 alloc", 避开
    # EEE-3 OOM deadlock (fwd L+1 跟 d2h L 同 ready 时 critical-path 先挑 fwd 撞容量)。
    _MAX_INFLIGHT_OFFLOAD_LAYERS = 2
    for layer, fwd_last_id in sorted(fwd_last_per_layer.items()):
        d2h_id = f"mb{mb_idx}/s{stage_idx}/offload/L{layer}/d2h_fwd_{offload_seq:04d}"
        offload_seq += 1
        # YYY: swap obj 列表 = 该 layer 所有 fwd compute output activations
        _layer_acts = layer_act_objs.get(layer, ())
        dag_nodes[d2h_id] = DagNode(
            node_id=d2h_id,
            op_class="d2h",    # DDD: GPU → host (CUDA 标准命名)
            node_type="comm",
            phase="fwd",
            stream_kind="copy",
            rank_set=copy_rank_set,
            mb_idx=mb_idx,
            layer_idx=layer,
            stage_idx=stage_idx,    # Phase 0: offload d2h 落本 stage die 的 host 池
            duration=copy_dur,
            flops_useful=0.0, flops_hw=0.0,
            mem_bytes=activation_bytes,
            work_demand=pcie_demand,
            primary_resource="pcie",
            deps=(fwd_last_id,),    # offload 紧跟 fwd_last (activation 已 ready)
            extras={
                "offload_swap": True,
                "direction": "d2h",   # DDD: GPU → host
                "v2_offload_node": True,
            },
            inputs=_layer_acts,    # YYY: 全 layer act_* obj_id
            outputs=_layer_acts,   # YYY: 跟 inputs 同 (swap 仅改 owner)
        )
        d2h_fwd_id_per_layer[layer] = d2h_id

    # **FFF-B2 (2026-05-28)**: 加 fwd_first[L+cap].deps += d2h[L] dep chain
    # (仅 lifecycle=True 时, 避免破坏旧 aggregate-bytes 路径 golden test)。
    # 物理: scheduler 强制 fwd L+2 等 d2h L 完成 (= GPU 端 activation L 已 swap to
    # host, 释放 ~33 GB), 才 alloc 新 fwd L+2 activation, 避开 OOM deadlock。
    if enable_memory_lifecycle:
        for layer, d2h_id in d2h_fwd_id_per_layer.items():
            target_layer = layer + _MAX_INFLIGHT_OFFLOAD_LAYERS
            if target_layer not in fwd_first_per_layer:
                continue   # 最后 cap 层无下游 fwd 可加 dep
            fwd_target_id = fwd_first_per_layer[target_layer]
            fwd_target_node = dag_nodes[fwd_target_id]
            new_deps = tuple(fwd_target_node.deps) + (d2h_id,)
            dag_nodes[fwd_target_id] = dataclasses.replace(
                fwd_target_node, deps=new_deps,
            )

    # 3) 为每个有 bwd_first 的 layer 加 h2d node (DDD: host → GPU prefetch)
    #    + 修 bwd_first.deps + DDD-2: h2d_bwd deps on d2h_fwd (offload→prefetch)
    for layer, bwd_first_id in sorted(bwd_first_per_layer.items()):
        h2d_id = f"mb{mb_idx}/s{stage_idx}/offload/L{layer}/h2d_bwd_{offload_seq:04d}"
        offload_seq += 1
        # DDD-2: h2d_bwd 必须等同 layer 的 d2h_fwd 完成 (offload to host 之后才能从 host load)
        # 物理: host 上 activation 是 d2h_fwd 卸载来的, prefetch 之前必须先卸载完
        h2d_deps: tuple = ()
        if layer in d2h_fwd_id_per_layer:
            h2d_deps = (d2h_fwd_id_per_layer[layer],)
        # **FFF-B2 (2026-05-28)**: lifecycle=True 时, h2d[L] 必须等 bwd_last[L+cap]
        # 完成才能 fire (释放 layer L+cap activation GPU buffer 给 L 拉回的 act 腾位)。
        # 物理对应 PyTorch FSDP backward prefetch limit: 同时 in-flight ≤ cap 层 activation。
        # bwd 顺序 N→0, h2d[L] 要等 bwd_last[L+cap] 完成 = layer L+cap 已经 bwd 完
        # (释放 act_(L+cap))。 L+cap < num_layers 才有意义 (最初 cap 个 layer 无 dep)。
        if enable_memory_lifecycle:
            target_layer = layer + _MAX_INFLIGHT_OFFLOAD_LAYERS
            if target_layer in bwd_last_per_layer:
                h2d_deps = (*h2d_deps, bwd_last_per_layer[target_layer])
        # YYY: 拉回整层 activation (跟 d2h 对应), 不只 act_residual_ffn
        _layer_acts = layer_act_objs.get(layer, ())
        dag_nodes[h2d_id] = DagNode(
            node_id=h2d_id,
            op_class="h2d",    # DDD: host → GPU (CUDA 标准命名)
            node_type="comm",
            phase="bwd",
            stream_kind="copy",
            rank_set=copy_rank_set,
            mb_idx=mb_idx,
            layer_idx=layer,
            stage_idx=stage_idx,    # Phase 0: prefetch h2d 取回本 stage die 的 act
            duration=copy_dur,
            flops_useful=0.0, flops_hw=0.0,
            mem_bytes=activation_bytes,
            work_demand=pcie_demand,
            primary_resource="pcie",
            deps=h2d_deps,    # DDD-2: prefetch 必须等 offload 完
            extras={
                "offload_swap": True,
                "direction": "h2d",   # DDD: host → GPU
                "prefetch": True,    # 让 simulator_dag 走 copy 独立 channel (类似 ZeRO-3 AG)
                "v2_offload_node": True,
            },
            inputs=_layer_acts,     # YYY: swap source (host copies, 全 layer)
            outputs=_layer_acts,    # YYY: swap back to GPU (全 layer, 改 owner)
        )
        # bwd_first_compute deps on h2d_L (data dep: activation 从 host 拿回)
        bwd_first_node = dag_nodes[bwd_first_id]
        new_deps = tuple(bwd_first_node.deps) + (h2d_id,)
        # frozen dataclass → 用 dataclasses.replace 重建
        dag_nodes[bwd_first_id] = dataclasses.replace(bwd_first_node, deps=new_deps)


# **KKK-7 修 (2026-05-28)**: fine-grained activation offload — 给单个 op 的 output
# (size > threshold 的 MoE expert / MLA up-proj 等) 加 op-level d2h/h2d, 减 GPU peak。
# 跟 PyTorch DeepSpeed selective activation offloading 一致。 现 _inject_offload_copy_nodes
# 仅 offload layer-boundary (residual_ffn), 不够覆盖 DSV3-Paper pp=1 sublayer 物理 marginal
# case (MoE/MLA 持 70 GB 撞 96 GB cap)。 KKK-7 让大 op activation 也 swap to host。
_FINE_GRAINED_OFFLOAD_MIN_SIZE_BYTES = 100e6   # 100 MB 阈值
# **LLL-2A 修 (2026-05-28)**: cap 从 4 降到 2, 跟 layer-boundary FFF-B2 一致, 让
# in-flight op-level activation 严格 ≤ 2, 模拟真实 PyTorch FSDP `_post_forward_hook`
# 严格 backpressure。 之前 cap=4 让 scheduler 自由排导致 4 layer in-flight, 加 layer
# activation 累 ~80 GB 撞 cap。
_MAX_INFLIGHT_FINE_GRAINED_OFFLOAD = 2


def _inject_fine_grained_offload_nodes(
    dag_nodes: dict,
    cluster: ClusterConfig,
    mb_idx: int,
    stage_idx: int,
    rep_rank: int,
    *,
    enable_memory_lifecycle: bool = False,
    min_size_bytes: float = _FINE_GRAINED_OFFLOAD_MIN_SIZE_BYTES,
) -> None:
    """**KKK-7 修 (2026-05-28)**: op-level activation offload (大 op output 加 d2h/h2d)。

    跟 `_inject_offload_copy_nodes` (layer-boundary residual_ffn offload) 互补 —
    这里给单个 fwd op 的 output ACTIVATION (size > min_size_bytes 的 MoE expert /
    MLA up-proj 等) 加 d2h_fwd + h2d_bwd 对, 让大 activation 跨 layer 边界也 swap
    to host, 不占 GPU。

    跟 PyTorch DeepSpeed `selective_activation_offloading` 一致 (op-level granularity)。

    跟 EEE-3 lifecycle hook 协同:
    - d2h_fwd_op activate 时 add_ref (锁住 fwd activation 防 release_ref → free)
    - d2h_fwd_op deactivate 时 swap GPU→HOST (释放 GPU bytes)
    - bwd op consume 前, h2d_bwd_op fire 拉回 GPU
    - bwd op 完 (FFF-A 加 free hook), activation 立即 free

    跟 FFF-B2 dep chain 协同:
    - 限 `_MAX_INFLIGHT_FINE_GRAINED_OFFLOAD = 4` 个 op-level d2h 并发
    - fwd op[i+cap] 必须等 d2h_op[i] 完才能 fire (类似 FFF-B2 但 op-level)
    """
    import dataclasses

    gpu_spec = cluster.nodes[0].gpu_specs
    pcie_bw = float(getattr(gpu_spec, "pcie_bandwidth", 32e9) or 32e9)
    PCIE_UTIL = 0.65
    effective_pcie = pcie_bw * PCIE_UTIL
    copy_rank_set = frozenset({rep_rank})

    # 1) 扫所有 fwd compute op, 检测 mem_write_bytes > threshold + 有 outputs
    eligible_fwd_ops: list[tuple[str, str, float]] = []   # (node_id, act_obj_id, size_bytes)
    for nid, n in dag_nodes.items():
        if (n.phase != "fwd" or n.node_type != "compute"
                or n.layer_idx is None or not n.outputs):
            continue
        mw = (n.extras or {}).get("mem_write_bytes")
        if mw is None or float(mw) <= 0:
            continue
        # 单 op output size (mem_write_bytes 是 op 总 W bytes, 若多 outputs 平均)
        n_out = max(len(n.outputs), 1)
        size_per_obj = float(mw) / n_out
        if size_per_obj < min_size_bytes:
            continue
        # 取第一个 output 作 swap obj (single-output 占多数)
        act_obj_id = n.outputs[0]
        eligible_fwd_ops.append((nid, act_obj_id, size_per_obj))

    if not eligible_fwd_ops:
        return

    # 2) 找 bwd op 对应 (按 act_obj_id 反查 = bwd op inputs 含 act_obj_id 的 op)
    # bwd op consume fwd output, 用 obj_id 反向 index
    bwd_consumer_by_act: dict[str, str] = {}
    for nid, n in dag_nodes.items():
        if n.phase != "bwd" or n.node_type != "compute" or not n.inputs:
            continue
        for inp in n.inputs:
            if inp not in bwd_consumer_by_act:
                bwd_consumer_by_act[inp] = nid

    # 3) emit d2h_fwd + h2d_bwd per eligible op
    op_offload_seq = 0
    fwd_op_d2h_by_seq: list[tuple[str, int]] = []  # [(d2h_id, fwd_op_seq_in_eligible_list)]
    for fwd_seq, (fwd_op_id, act_obj_id, size_bytes) in enumerate(eligible_fwd_ops):
        fwd_node = dag_nodes[fwd_op_id]
        layer = fwd_node.layer_idx
        op_class = fwd_node.op_class
        copy_dur = size_bytes / max(effective_pcie, 1.0)
        if copy_dur <= 0:
            continue
        pcie_demand = ResourceDemand(pcie_bytes=size_bytes)

        # d2h_fwd_op
        d2h_id = (
            f"mb{mb_idx}/s{stage_idx}/op_offload/L{layer}/"
            f"d2h_op_{op_class}_{op_offload_seq:04d}"
        )
        op_offload_seq += 1
        dag_nodes[d2h_id] = DagNode(
            node_id=d2h_id,
            op_class="d2h",
            node_type="comm",
            phase="fwd",
            stream_kind="copy",
            rank_set=copy_rank_set,
            mb_idx=mb_idx,
            layer_idx=layer,
            stage_idx=stage_idx,    # Phase 0: fine-grained offload 落本 stage die
            duration=copy_dur,
            flops_useful=0.0, flops_hw=0.0,
            mem_bytes=size_bytes,
            work_demand=pcie_demand,
            primary_resource="pcie",
            deps=(fwd_op_id,),     # offload 紧跟 fwd op 跑完
            extras={
                "offload_swap": True,
                "direction": "d2h",
                "v2_offload_node": True,
                "fine_grained": True,   # KKK-7 标记区分 layer-boundary offload
                "src_op_class": op_class,
            },
            inputs=(act_obj_id,),
            outputs=(act_obj_id,),
        )
        fwd_op_d2h_by_seq.append((d2h_id, fwd_seq))

        # h2d_bwd_op (bwd 前 prefetch)
        bwd_consumer_id = bwd_consumer_by_act.get(act_obj_id)
        if bwd_consumer_id is None:
            continue   # 没 bwd consumer (e.g. fwd 末尾 op), 不需要 prefetch
        h2d_id = (
            f"mb{mb_idx}/s{stage_idx}/op_offload/L{layer}/"
            f"h2d_op_{op_class}_{op_offload_seq:04d}"
        )
        op_offload_seq += 1
        dag_nodes[h2d_id] = DagNode(
            node_id=h2d_id,
            op_class="h2d",
            node_type="comm",
            phase="bwd",
            stream_kind="copy",
            rank_set=copy_rank_set,
            mb_idx=mb_idx,
            layer_idx=layer,
            stage_idx=stage_idx,    # Phase 0: fine-grained prefetch 取回本 stage die
            duration=copy_dur,
            flops_useful=0.0, flops_hw=0.0,
            mem_bytes=size_bytes,
            work_demand=pcie_demand,
            primary_resource="pcie",
            deps=(d2h_id,),    # prefetch 必须等 offload 完
            extras={
                "offload_swap": True,
                "direction": "h2d",
                "prefetch": True,
                "v2_offload_node": True,
                "fine_grained": True,
                "src_op_class": op_class,
            },
            inputs=(act_obj_id,),
            outputs=(act_obj_id,),
        )
        # bwd consumer deps += h2d
        bwd_node = dag_nodes[bwd_consumer_id]
        new_deps = tuple(bwd_node.deps) + (h2d_id,)
        dag_nodes[bwd_consumer_id] = dataclasses.replace(bwd_node, deps=new_deps)

    # 4) FFF-B2 风格 backpressure: fwd_op[i+cap].deps += d2h_op[i]
    # 仅 lifecycle=True 时启用 (避免破坏旧 aggregate-bytes 路径 golden test)
    if enable_memory_lifecycle and len(fwd_op_d2h_by_seq) > _MAX_INFLIGHT_FINE_GRAINED_OFFLOAD:
        for i, (d2h_id, _) in enumerate(fwd_op_d2h_by_seq):
            target_seq = i + _MAX_INFLIGHT_FINE_GRAINED_OFFLOAD
            if target_seq >= len(eligible_fwd_ops):
                break
            target_fwd_op_id = eligible_fwd_ops[target_seq][0]
            target_node = dag_nodes[target_fwd_op_id]
            new_deps = tuple(target_node.deps) + (d2h_id,)
            dag_nodes[target_fwd_op_id] = dataclasses.replace(target_node, deps=new_deps)


def _redistribute_bucket_deps_to_bwd_chain(dag_nodes: dict) -> None:
    """Phase F++ B22: bucket_i 分散 dep on bwd compute chain, 实现 DDP-style overlap。

    问题: `_maybe_split_into_buckets` 让 bucket_0 inherit 原 comm node 的 deps
    (= last_compute_id at HSDP AR emit time = embedding bwd, 最后一个 compute)。
    结果 838 buckets 全在 iter 末 serial 暴露 ~50ms。

    修法: 把每个 bucket 链 (e.g. 838 个 hsdp_xgroup_grad_allreduce buckets)
    分散到 bwd compute chain 上。
      - 收集所有 bwd compute (按 v1 emit 顺序, 即 layer N→...→layer 0→embedding 的反向)
      - bucket_i 加 extra dep on bwd_compute[i * N_bwd / N_buckets]
      - bucket_i 仍 dep on bucket_{i-1} (NIC serial; comm mutex 保证)
      - 综合 dep → bucket_i 实际 fire 时刻 = max(bucket_{i-1}.end,
        bwd_compute_partial.end), 实现 DDP grad-ready-driven 调度。

    物理: DDP 反向计算到第 i 层时, 该层 grad ready → 填 bucket_i → fire AR;
    后续 bucket 跟后续 bwd 自然交错。Bucket_last 跟 embedding bwd 几乎同时
    完成 → critical path 只多一个 last bucket 的 tail。
    """
    import dataclasses
    from collections import defaultdict

    # 收集所有 bucket 链 by name prefix (去掉 "/bucket_NNNN")
    bucket_chains: dict[str, list] = defaultdict(list)
    for nid, node in dag_nodes.items():
        if node.extras.get("v2_bucket_split"):
            # name = "mb0/s0/n0XXXX/hsdp_xgroup_grad_allreduce/bucket_0042"
            prefix = nid.rsplit("/bucket_", 1)[0]
            bucket_chains[prefix].append((nid, node))

    if not bucket_chains:
        return

    # 收集所有 bwd compute, 按 v1 emit seq 顺序 (= layer N bwd → embedding bwd)
    bwd_computes_ordered: list[str] = []
    for nid, n in dag_nodes.items():
        if n.node_type != "compute":
            continue
        if n.phase != "bwd":
            continue
        bwd_computes_ordered.append(nid)
    # 排序: v1 emit 顺序通过 seq 号反映 (node_id 含 "n00XXX" 前缀)
    def _seq(nid: str) -> int:
        for tok in nid.split("/"):
            if tok.startswith("n") and tok[1:].isdigit():
                return int(tok[1:])
        return 0
    bwd_computes_ordered.sort(key=_seq)

    if not bwd_computes_ordered:
        return

    n_bwd = len(bwd_computes_ordered)
    for prefix, bucket_list in bucket_chains.items():
        bucket_list.sort(key=lambda x: x[0])  # by bucket_NNNN suffix
        n_buckets = len(bucket_list)
        if n_buckets < 2:
            continue
        # 分散: bucket_i 加 dep on bwd_computes_ordered[idx_i]
        # idx_i = i * n_bwd / n_buckets, 让 buckets 均匀分布在 bwd 时间轴
        # bucket_0 → bwd 早期 (= 最后 emit 的 layer 之前 → 反向 = 末层 bwd)
        # bucket_last → bwd 最末尾 (embedding bwd)
        for i, (bn_id, bn) in enumerate(bucket_list):
            bwd_idx = min(int(i * n_bwd / n_buckets), n_bwd - 1)
            bwd_compute_id = bwd_computes_ordered[bwd_idx]
            # **关键**: bucket_0 的原 dag_node.deps 是 emit 时的 last_compute_id
            # (= embedding bwd, 最后一个 compute), 必须 **替换** 而非追加 ——
            # 否则 max(embedding_bwd.end, ...) 还是被 embedding_bwd 主导。
            # bucket_i (i>0) 只有 (prev_bucket,) 这一个 dep, 是 NIC serial 链,
            # 可以保留 + 追加 bwd_compute_at(i)。
            if i == 0:
                # 完全替换 bucket_0 deps: 只 dep on bwd_compute_at(0)
                # (NIC serial 上没有 prev bucket, 是链首)
                new_deps = (bwd_compute_id,)
            else:
                # bucket_i: keep prev_bucket dep + add bwd dep
                new_deps = tuple(bn.deps) + (bwd_compute_id,)
            dag_nodes[bn_id] = dataclasses.replace(bn, deps=new_deps)


def _maybe_split_into_buckets(
    dag_node: DagNode,
    v1_node: ComputeNode,
    *,
    mb_idx: int,
    stage_idx: int,
    seq: int,
) -> list[DagNode] | None:
    """如果 dag_node 是 bwd DP collective + bucket_count > 1，拆成 N 个串行 bucket。

    拆法（plan §4）：
    - bucket_0 deps = 原 dag_node.deps（包括 last bwd compute → bucket_0 等
      第一个 grad ready 才能 fire；这是 last bucket 暴露在 critical path 的
      物理来源）
    - bucket_i deps = (bucket_{i-1},)
    - 每个 bucket duration = total_duration / N（简化均分；精确版应该
      调 comm_model.estimate(bytes_per_rank=25MB) 算 single bucket 在 v2 reroute
      tier 上的时间，但简化版误差小于 5%，先用均分）
    - bucket_i 的 stream_kind / rank_set / op_class 跟原 node 一致
    - mem_bytes / flops 也均分

    返回 N 个 bucket DagNode 列表 (按顺序)；如果不需要拆 (N≤1)，返回 None。
    """
    if not _is_bucketable_comm(v1_node):
        return None

    bucket_count = int(v1_node.extras.get("bucket_count", 1) or 1)
    if bucket_count <= 1:
        return None

    total_dur = dag_node.duration   # 已经 Phase D 重算过（含 placement 反推）
    if total_dur <= 0:
        return None
    per_bucket_dur = total_dur / bucket_count
    per_bucket_mem = dag_node.mem_bytes / bucket_count

    # **J 修 (2026-05)**: 给每 bucket 加 per-bucket work_demand (tier_bytes 1/N)。
    # 原实现 work_demand=ResourceDemand() 空 → simulator activate 后立即 deactivate
    # (空 demand drain 0) → bucket t_end = t_start → dashboard Comm lane 画不出
    # visible bar (plotly Bar width=0)。 用户报告 "看不到算子但 HBM 有消耗"
    # 实际是 N=6710 个 hsdp_xgroup_grad_allreduce buckets 全部 dur=0 不可见,
    # bwd compute event 占用 cube/HBM 仍在跑 → lane 显示矛盾。
    #
    # 修法: 继承原 dag_node.work_demand 但 tier_bytes / hbm_bytes / nic_bytes
    # 按 1/bucket_count 分配, 让 simulator 真实 drain 每 bucket (per_bucket_bytes
    # / fair_share_bw), serial N buckets 在 comm stream 自然 expose 物理 NIC 时间,
    # 跟 bwd compute 在 cube stream 自然 overlap (last bucket 暴露 critical path)。
    orig_wd = dag_node.work_demand
    per_bucket_wd = ResourceDemand(
        cube_flops=orig_wd.cube_flops / bucket_count,
        vector_flops=orig_wd.vector_flops / bucket_count,
        fa_flops=orig_wd.fa_flops / bucket_count,
        hbm_bytes=orig_wd.hbm_bytes / bucket_count,
        pcie_bytes=orig_wd.pcie_bytes / bucket_count,
        nic_bytes=orig_wd.nic_bytes / bucket_count,
        tier_bytes={k: v / bucket_count for k, v in orig_wd.tier_bytes.items()},
    )

    # 构造 N 个 bucket node
    buckets: list[DagNode] = []
    prev_id: str | None = None
    base_name = v1_node.name or "bwd_collective"
    for i in range(bucket_count):
        bn_id = f"mb{mb_idx}/s{stage_idx}/n{seq:05d}/{base_name}/bucket_{i:04d}"
        # deps：bucket_0 用原 dag_node.deps，后续 bucket 串行 deps prev bucket
        bn_deps = dag_node.deps if i == 0 else (prev_id,)   # type: ignore[arg-type]
        bn_extras = {
            **dag_node.extras,
            "bucket_idx": i,
            "bucket_count": bucket_count,
            "is_last_bucket": (i == bucket_count - 1),
            "v2_bucket_split": True,
        }
        bn = DagNode(
            node_id=bn_id,
            op_class=dag_node.op_class,
            node_type="comm",
            phase=dag_node.phase,
            stream_kind=dag_node.stream_kind,
            rank_set=dag_node.rank_set,
            mb_idx=dag_node.mb_idx,
            layer_idx=dag_node.layer_idx,
            stage_idx=dag_node.stage_idx,   # Phase 0: bucket 继承父节点 stage
            duration=per_bucket_dur,
            flops_useful=0.0,
            flops_hw=0.0,
            mem_bytes=per_bucket_mem,
            work_demand=per_bucket_wd,    # **J 修**: per-bucket work_demand (1/N tier_bytes)
            primary_resource=dag_node.primary_resource,
            deps=bn_deps,
            # **EEE-2d (2026-05-27)**: 每 bucket 继承 IO (= sync 同 obj_id)
            inputs=dag_node.inputs,
            outputs=dag_node.outputs,
            extras=bn_extras,
        )
        buckets.append(bn)
        prev_id = bn_id
    return buckets


def _recompute_comm_duration(
    v1_node: ComputeNode,
    cluster: ClusterConfig,
    placement: RankPlacement,
    rank_set: frozenset[int],
) -> tuple[float, str, bool]:
    """Phase D：用 placement 反推 scope + disable_hier 重算 comm duration。

    修以下三类 v1 placement bug：
    - HSDP xgroup AR：v1 部分 path scope=None → comm_model._pick_tier(n_ranks=128)
      误选 superpod_1024；v2 placement 反推 → inter_superpod + disable_hier=True
    - PP P2P 跨 SuperPoD：v1 n_ranks=2 自动选 fastest tier；v2 反推 stage 间距
      推 inter_superpod
    - cross-pod EP A2A：同理

    返回 (new_duration, resolved_scope, disable_hier)。
    """
    from llmperf.models.comm_model import CommModel
    cm = CommModel(cluster)

    op_class = v1_node.op_class
    n_ranks = int(v1_node.extras.get("n_ranks", len(rank_set)) or len(rank_set))
    bytes_per_rank = v1_node.mem_bytes
    balancing = v1_node.extras.get("balancing_strategy")
    lbf = v1_node.extras.get("load_balance_factor")

    # 调 comm_model.estimate 走新 rank_set + placement 路径，自动反推
    est = cm.estimate(
        op_class,
        n_ranks=n_ranks,
        bytes_per_rank=bytes_per_rank,
        balancing_strategy=balancing,
        load_balance_factor=lbf,
        rank_set=rank_set,
        placement=placement,
    )
    # **B16 修正 (Phase F++)**: disable_hier 直接从 placement 拿, 不再
    # `"ring" in est.algorithm` 反推 (hier_switch_64 内层也是 ring → 误判).
    # placement.resolve_collective_tiers 是 Phase D 写好的权威 source。
    explicit_disable = bool(v1_node.extras.get("disable_hier", False))
    if rank_set and hasattr(placement, "resolve_collective_tiers"):
        try:
            _scope, placement_disable_hier = placement.resolve_collective_tiers(
                rank_set,
            )
            disable_hier = explicit_disable or placement_disable_hier
        except Exception:  # noqa: BLE001
            disable_hier = explicit_disable
    else:
        disable_hier = explicit_disable
    return est.duration, est.scope, disable_hier


__all__ = [
    "build_v2_graph",
    "build_v2_staged",
    "convert_v1_graph_to_dag",
    "_recompute_comm_duration",
]
