"""Parallel-strategy → graph annotator (M1: + EP, + PP/1F1B).

Responsibilities:
  - Annotate scope (intra_package / intra_node / inter_node) on every
    comm node based on the cluster topology and strategy size.
  - Append DP-grad-AllReduce edge at end of backward.
  - Build the per-stage graph for each PP stage; the simulator handles
    1F1B / GPipe / DualPipe scheduling on top of these stage-local graphs.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph import ComputeGraph, ComputeNode, build_graph
from llmperf.core.memory_object import (   # EEE-2d (2026-05-27): comm 节点 IO 命名
    act_name,
    grad_name,
    param_name,
)
from llmperf.models.op_model import DTYPE_BYTES, OpModel


# ─── II 修 (2026-05): bucket_count cap ────────────────────────────────────
# fake-kimi-10T 10T param + pp=1 + zero=3 case 让 per_rank_iter_bytes = 20 TB,
# bucket_count = 20 TB / 25 MB = 800k+ (实际受 dp_size 缩到 ~12k), simulator
# 内 emit 12k+ DagNode → 主循环 9-16 秒。
#
# 物理上 bucket pipelining `exposed = max(nominal_AR / N, single_bucket_time)`:
#   - N 小 (~10): nominal/N dominant
#   - N 大 (~12k): nominal/N << single_bucket_time, 物理下界 dominate, 加 cap
#     不影响 iter_time 数学 (严格等价)
#
# 选 256: 跟 Atlas/NVLink 实际 ring hop 数 (~ switch_64 + superpod_1024) 数量级
# 一致, 足够 hide; nominal/256 跟 single_bucket_time 已在物理下界附近。
# sim 加速 5-10× (12k → 256 节点 ≈ 50× 缩, simulator Python overhead 同比降)。
MAX_BUCKETS = 256


@dataclass
class StagedGraph:
    """One ComputeGraph per PP stage."""

    stages: list[ComputeGraph]
    pp_size: int
    n_microbatches: int

    @property
    def is_pipelined(self) -> bool:
        return self.pp_size > 1


def _annotate_scope(graph: ComputeGraph, gpus_per_node_with_dies: int) -> None:
    """M3-A: leave `scope=None` so comm_model auto-picks tier by n_ranks.

    Legacy 2-tier clusters still resolve correctly (auto-pick lands on
    the right tier). Chiplet / multi-tier clusters need this auto-pick to
    catch intra_package / fullmesh_8 / switch_64 / superpod_1024 etc.
    """
    for n in graph.nodes:
        if n.node_type != "comm":
            continue
        # Set explicit scope=None to trigger tier auto-pick downstream.
        n.extras["scope"] = None


def _grad_ar_bytes(model: ModelConfig, strategy: ParallelStrategy) -> float:
    """Per-rank grad AllReduce bytes (pre-AR).

    Uses explicit per-component TP/EP fields:
      - attention params: shard by attn_tp
      - dense FFN params: shard by dense_ffn_tp
      - MoE routed expert: shard by moe_tp × moe_ep
      - MoE shared expert: shard by moe_shared_tp
      - router / norm / embed / lm_head: shard by global tp (vocab dim)
    """
    from llmperf.models.memory_model import (
        _attention_params,
        _dense_ffn_params,
    )

    L = model.num_layers
    d = model.hidden_size

    attn_total = _attention_params(model) * L
    n_dense = sum(1 for i in range(L) if not (model.is_moe and model.is_layer_moe(i)))
    n_moe = L - n_dense
    dense_ffn_total = _dense_ffn_params(model) * n_dense
    norm_total = 2 * d * L
    embed_total = model.vocab_size * d
    lm_head_total = 0 if model.tie_word_embeddings else model.vocab_size * d

    attn_per_rank = attn_total / strategy.attn_tp
    dense_ffn_per_rank = dense_ffn_total / strategy.dense_ffn_tp
    norm_per_rank = norm_total          # not TP-sharded
    embed_per_rank = embed_total / strategy.tp
    lm_head_per_rank = lm_head_total / strategy.tp

    moe_per_rank = 0.0
    if model.is_moe and model.num_routed_experts and model.moe_intermediate_size:
        n_routed = model.num_routed_experts
        n_shared = model.num_shared_experts or 0
        expert_p = 3 * d * model.moe_intermediate_size
        routed_total = n_moe * n_routed * expert_p
        shared_total = n_moe * n_shared * expert_p
        router_total = n_moe * d * n_routed
        moe_per_rank = (
            routed_total / (strategy.moe_tp * strategy.moe_ep)
            + shared_total / strategy.moe_shared_tp
            + router_total / strategy.moe_tp
        )

    per_rank = (
        attn_per_rank + dense_ffn_per_rank + norm_per_rank
        + embed_per_rank + lm_head_per_rank + moe_per_rank
    )
    return per_rank * DTYPE_BYTES[strategy.amp_dtype]


def _zero3_layer_bytes(
    model: ModelConfig, strategy: ParallelStrategy, layer_idx: int,
) -> int:
    """ZeRO-3 单层 AG/RS 字节数（per rank, per layer）。

    每 component 用各自的 TP shard：
      - attention：attn_tp
      - dense FFN：dense_ffn_tp
      - MoE routed expert：moe_tp × moe_ep
      - MoE shared expert：moe_shared_tp
      - rmsnorm：不切（gain 只 d 维）
    """
    from llmperf.models.memory_model import (
        _attention_params,
        _dense_ffn_params,
    )
    d = model.hidden_size
    rmsnorm = 2 * d
    attn = _attention_params(model) / strategy.attn_tp
    is_moe_layer = model.is_moe and model.is_layer_moe(layer_idx)
    if is_moe_layer:
        assert model.num_routed_experts is not None
        assert model.moe_intermediate_size is not None
        n_routed = model.num_routed_experts
        n_shared = model.num_shared_experts or 0
        expert_p = 3 * d * model.moe_intermediate_size
        routed = n_routed * expert_p / (strategy.moe_tp * strategy.moe_ep)
        shared = n_shared * expert_p / strategy.moe_shared_tp
        router = d * n_routed / strategy.moe_tp
        ffn = routed + shared + router
    else:
        ffn = _dense_ffn_params(model) / strategy.dense_ffn_tp
    layer_params = attn + ffn + rmsnorm
    bytes_per = DTYPE_BYTES[strategy.amp_dtype]
    return int(layer_params * bytes_per)


def _pp_p2p_scope(
    cluster: ClusterConfig, pp: int,
) -> tuple[str | None, bool]:
    """物理推导 PP P2P 实际跨过的 tier scope。

    **物理**：PP 把 total_dies 切成 pp 段连续 die block，每段大小
    `dies_per_stage = total_dies / pp`。相邻 stage 的同 rank-idx pair 的两个 die
    相距 `dies_per_stage` 个 die（不是 1 个！），所以 P2P 实际跨的 tier 是
    "domain ≥ 2 × dies_per_stage 的最小 tier"——这个 tier 才同时包含两侧 die。

    举例 (Ascend_950DT_8192, 3 tier: switch_64 / superpod_1024 / inter_superpod_8192):
      - pp=2:    dies/stage=4096, span=8192 → inter_superpod (50 GB/s RoCE)
      - pp=8:    dies/stage=1024, span=2048 → inter_superpod (50 GB/s RoCE)
      - pp=128:  dies/stage=64,   span=128  → superpod_1024 (200 GB/s UB)
      - pp=8192: dies/stage=1,    span=2    → switch_64 (400 GB/s UB)

    旧版 `scope=None + n_ranks=2` 让 comm_model._pick_tier 永远选最小 tier
    (switch_64)，**对大模型 pp=8 / pp=16 严重低估 P2P 时间**（实际 RoCE 50 GB/s
    被算成 switch_64 400 GB/s, 8× 差距）。

    Returns: (scope_name, disable_hier)
      - scope_name = 实际 tier 的名字（comm_model 走那个 tier 的 link 参数）
      - disable_hier = 当 span 不是 tier domain 整除时强制 ring（rank set 非物理连续）
    """
    if pp <= 1:
        return None, False
    total_dies = cluster.total_dies
    dies_per_stage = max(1, total_dies // pp)
    span = 2 * dies_per_stage
    tiers = list(cluster.tiers())
    non_pkg_tiers = [t for t in tiers if t.name != "intra_package"]
    if not non_pkg_tiers:
        return None, False
    for tier in non_pkg_tiers:
        if tier.domain_size >= span:
            # P2P stays within this tier
            return tier.name, False
    # span > 所有 tier 域 → 用 outermost + disable_hier（rank pair 跨多个最外层 domain）
    return non_pkg_tiers[-1].name, True


def _append_pp_p2p(
    stages: list[ComputeGraph],
    strategy: ParallelStrategy,
    model: ModelConfig,
    cluster: ClusterConfig,
    *,
    bidirectional: bool = False,
) -> None:
    """For PP > 1, append send/recv P2P events at stage boundaries.

    P2P 走 `_pp_p2p_scope(cluster, pp)` 算的实际跨过的 tier，不再 `scope=None`
    让 `_pick_tier(n_ranks=2)` 一刀切选 switch_64（对大 pp 严重低估 P2P 时间）。

    **Phase 0 (2026-05) 补齐 4 向 p2p**: 默认 (bidirectional=False) 只 emit 2 向
    (`pp_send_fwd` + `pp_recv_grad`, 跟历史一致 —— 当前 pp>1 闭式路径用中间代表
    stage, 行为不变, 零回归)。 bidirectional=True (Phase 3 真实多 stage DAG 拼接用)
    时额外 emit 缺失的 2 向: `pp_recv_fwd` (收上游 stage 送来的 activation, out=recv
    buffer) + `pp_send_bwd` (送 grad 给上游 stage, in=grad), 配齐 4 向让
    build_v2_pipeline_dag 能把 stage S 的 `pp_send_fwd` 连 S+1 的 `pp_recv_fwd`、
    S+1 的 `pp_send_bwd` 连 S 的 `pp_recv_grad`。
    """
    if strategy.pp <= 1:
        return
    # **V 修 (2026-05)**: DualPipe-V Cut-in-half — paper Table 1 PP comm 加倍。
    # Cut-in-half 让单 rank 跟 2 个 neighbor 通信 (vs dualpipe 1 个), 反映在
    # p2p payload 加倍上 (comm_model.estimate 时间 ∝ bytes, 等价 dur ×2)。
    # 精确 emit 2 个独立 p2p event 留 Phase F++ (需重构 stages emission)。
    pp_p2p_multiplier = 2.0 if strategy.pp_schedule == "dualpipe_v" else 1.0
    payload = (
        strategy.micro_batch
        * strategy.seq_len
        * model.hidden_size
        * DTYPE_BYTES[strategy.amp_dtype]
        * pp_p2p_multiplier
    )
    p2p_scope, p2p_disable_hier = _pp_p2p_scope(cluster, strategy.pp)
    # **EEE-2d (2026-05-27)**: PP p2p IO 命名 — 跨 stage activation/grad payload。
    # pp_send_fwd: 输入 = 本 stage 最后 layer 的 activation (= residual_ffn output),
    #              输出 = () (远端 stage 收, 本 rank 不再持; swap to "wire")
    # pp_recv_grad: 输入 = () (从 next stage 拉 grad), 输出 = pp_recv_grad_{k}
    #               (= 本 stage 最后 layer 的 grad, 给 bwd 用)
    # simulator hook 在 EEE-3 加 send/recv 时机管理 (send 完释放 GPU; recv 完 alloc)
    for k, sg in enumerate(stages):
        if k < strategy.pp - 1:
            _send_act = act_name(None, f"pp_send_fwd_stage{k}")
            _recv_grad = grad_name(None, f"pp_recv_grad_stage{k}")
            sg.nodes.append(
                ComputeNode(
                    name=f"pp_send_fwd_{k}",
                    node_type="comm", stream="comm", phase="fwd",
                    duration=0.0, flops_useful=0.0, flops_hw=0.0,
                    mem_bytes=payload, op_class="p2p",
                    extras={"n_ranks": 2, "scope": p2p_scope, "dim": "pp",
                            "disable_hier": p2p_disable_hier},
                    inputs=(_send_act,),
                    outputs=(),
                )
            )
            sg.nodes.append(
                ComputeNode(
                    name=f"pp_recv_grad_{k}",
                    node_type="comm", stream="comm", phase="bwd",
                    duration=0.0, flops_useful=0.0, flops_hw=0.0,
                    mem_bytes=payload, op_class="p2p",
                    extras={"n_ranks": 2, "scope": p2p_scope, "dim": "pp",
                            "disable_hier": p2p_disable_hier},
                    inputs=(),
                    outputs=(_recv_grad,),
                )
            )
        # **Phase 0**: 上游收 / 下游送 2 向 (仅 bidirectional, 供 Phase 3 拼接)。
        # stage k>0 收 k-1 送来的 activation (pp_recv_fwd) + 送 grad 回 k-1 (pp_send_bwd)。
        if bidirectional and k > 0:
            # **Phase 0 命名对齐**: recv_fwd 产出的 stage 入口 activation 必须叫
            # `act_pp_recv_fwd` —— compute_graph.py:888 `_layer_input_id` 里 stage>0
            # 第一层 (rmsnorm1) 正是消费这个 obj_id (注释明示 "parallel_mapper 的
            # pp_recv_fwd 节点应 produce 同名")。 send_bwd 送回的是该入口 activation
            # 的 grad = `grad_act_pp_recv_fwd` (stage 第一层 bwd 产)。 经 Phase 0
            # namespace 后各带 mb{k}/s{s}/ 前缀, 跨 stage handoff 由 Phase 3 显式 dep 串。
            _recv_fwd = act_name(None, "pp_recv_fwd")        # = act_pp_recv_fwd
            _send_grad = grad_name(None, "act_pp_recv_fwd")  # = grad_act_pp_recv_fwd
            sg.nodes.append(
                ComputeNode(
                    name=f"pp_recv_fwd_{k}",
                    node_type="comm", stream="comm", phase="fwd",
                    duration=0.0, flops_useful=0.0, flops_hw=0.0,
                    mem_bytes=payload, op_class="p2p",
                    extras={"n_ranks": 2, "scope": p2p_scope, "dim": "pp",
                            "disable_hier": p2p_disable_hier},
                    inputs=(),
                    outputs=(_recv_fwd,),   # 收来的 activation → recv buffer (本 die HBM)
                )
            )
            sg.nodes.append(
                ComputeNode(
                    name=f"pp_send_bwd_{k}",
                    node_type="comm", stream="comm", phase="bwd",
                    duration=0.0, flops_useful=0.0, flops_hw=0.0,
                    mem_bytes=payload, op_class="p2p",
                    extras={"n_ranks": 2, "scope": p2p_scope, "dim": "pp",
                            "disable_hier": p2p_disable_hier},
                    inputs=(_send_grad,),   # 送出的 grad (送完释放本 die buffer)
                    outputs=(),
                )
            )


def _layer_idx_from_node_name(name: str) -> int | None:
    """从 'L3/qkv_fwd' 这种事件名解析 layer idx。找不到返回 None."""
    for tok in name.split("/"):
        if tok.startswith("L") and tok[1:].isdigit():
            return int(tok[1:])
    return None


def _inject_zero3_layer_comm(
    sg: ComputeGraph, model: ModelConfig, strategy: ParallelStrategy,
) -> None:
    """ZeRO-3：每层 fwd / bwd 前后插入 AG / RS 通信事件。

    真实 ZeRO-3 + PP 里，AG(params) 在 iter 起点（每层一次），所有 m 个
    microbatch 共用；RS(grads) 在 iter 终点累加 m 个 mb 的梯度后做一次。
    我们的 simulator 把每 stage 的 graph 复制 m 份（每 mb 一份）跑出
    per_mb 时间再 × m 得 iter，所以**这里把 ZeRO-3 字节数除以 m**，
    被 simulator × m 之后总通信量就跟真实一致。

    HSDP 模式（hsdp_group_size 设了）：AG/RS 仅在 hsdp_group_size 张卡内
    做 ring，bytes 不变（每张卡 fwd 时仍需 layer_params/tp）但 ring 短得多。
    跨 group 的 grad 同步走单独的 cross-group AR（_inject_hsdp_cross_group_ar）。
    """
    if strategy.zero_stage != 3 or strategy.attn_dp <= 1:
        return
    m = max(strategy.num_microbatches, 1)
    # HSDP 模式下 AG/RS 范围 = hsdp_group_size；非 HSDP = 全 dp
    n_ranks = strategy.hsdp_group_size if strategy.hsdp_group_size else strategy.attn_dp
    # comm 维度归类：HSDP 走"hsdp" tier，否则当作 DP-side 通信
    zero3_dim = "hsdp" if strategy.hsdp_group_size else "dp"

    # 找出每个 phase + layer 的事件区间（在节点列表里第一次出现的位置）
    fwd_layer_first: dict[int, int] = {}
    bwd_layer_first: dict[int, int] = {}
    bwd_layer_last: dict[int, int] = {}
    for i, n in enumerate(sg.nodes):
        layer = _layer_idx_from_node_name(n.name)
        if layer is None:
            continue
        if n.phase in ("fwd", "embed"):
            fwd_layer_first.setdefault(layer, i)
        elif n.phase in ("bwd", "recompute"):
            if layer not in bwd_layer_first:
                bwd_layer_first[layer] = i
            bwd_layer_last[layer] = i

    # 倒序插入（从后往前），避免插入后下标错乱
    insertions: list[tuple[int, ComputeNode]] = []

    # **BBB-P0 修 (2026-05-27)**: ZeRO-3 AG/RS 显存生命周期建模 — 加
    # `gpu_weight_bytes` extras (= full layer weight 不 / m), 让 simulator
    # 累加真实 GPU 上 AG 完成后持有的 full unsharded weight, 而不是 wire
    # payload / n_ranks (后者会让 peak 偏低 N²×, e.g. attn_dp=8192 时低估 67M×)。
    # gpu_weight_bytes 不 / m 因为 layer weight 是 persistent (不分 mb), 而
    # `mem_bytes` (wire payload) 仍 / m 保 comm_model 算 dur 不变。
    # **EEE-2d 修 (2026-05-27)**: inputs/outputs 用 layer param obj_id —
    # AG 物理上 in-place 把 `param_shard` 升级成 `param_full` (simulator hook
    # 在 BBB-P1 用 `gpu_weight_bytes` extras 累加; 同 obj_id 让下游 compute
    # 直接 consume 同名 param)。 RS 则 in-place 把 `grad_full` 降级成
    # `grad_shard` (同 obj_id, simulator hook 释放 (n-1)/n × full)。
    for layer, idx in fwd_layer_first.items():
        full_layer_bytes = _zero3_layer_bytes(model, strategy, layer)
        bytes_l = full_layer_bytes // m
        # AG 是预取下一层 params，可比当前 layer 计算更早开始 → 标 prefetch
        # IO: in = PARAM_SHARD (1/dp 切片, persistent); out = PARAM_FULL (full layer
        # weight, transient — fwd 完毕后 BBB-P1 hook 释放, 模拟 PyTorch FSDP
        # `reshard_after_forward=True`)
        # **HHHH-3 修 (2026-05-29)**: AG output 改用 `param_full_*` 前缀让
        # `_classify_tensor_type` 归 PARAM_FULL (=transient, ref=0 释放), input 仍
        # `param_*` (PARAM_SHARD, persistent)。 同时 AAAA aliasing 排除 AG, 让 PARAM_FULL
        # 真 alloc full_layer_bytes 反映 ZeRO-3 单 die 持 full 状态。
        _layer_param_shard = param_name(layer, "layer_weights")
        _layer_param_full = f"L{layer}/param_full_layer_weights"
        insertions.append((idx, ComputeNode(
            name=f"L{layer}/zero3_ag_fwd",
            node_type="comm", stream="comm", phase="fwd",
            duration=0.0, flops_useful=0.0, flops_hw=0.0,
            mem_bytes=bytes_l, op_class="allgather",
            extras={"n_ranks": n_ranks, "scope": None, "zero3": True,
                    "prefetch": True, "dim": zero3_dim,
                    "gpu_weight_bytes": full_layer_bytes,   # BBB-P0
                    "param_full_layer": layer},
            inputs=(_layer_param_shard,),
            outputs=(_layer_param_full,),
        )))
    for layer, idx in bwd_layer_first.items():
        full_layer_bytes = _zero3_layer_bytes(model, strategy, layer)
        bytes_l = full_layer_bytes // m
        _layer_param_shard = param_name(layer, "layer_weights")
        _layer_param_full = f"L{layer}/param_full_layer_weights"
        # bwd AG 同样是预取（bwd 需要前向 params 重建）
        insertions.append((idx, ComputeNode(
            name=f"L{layer}/zero3_ag_bwd",
            node_type="comm", stream="comm", phase="bwd",
            duration=0.0, flops_useful=0.0, flops_hw=0.0,
            mem_bytes=bytes_l, op_class="allgather",
            extras={"n_ranks": n_ranks, "scope": None, "zero3": True,
                    "prefetch": True, "dim": zero3_dim,
                    "gpu_weight_bytes": full_layer_bytes,   # BBB-P0
                    "param_full_layer": layer},
            inputs=(_layer_param_shard,),
            outputs=(_layer_param_full,),
        )))
    for layer, idx in bwd_layer_last.items():
        full_layer_bytes = _zero3_layer_bytes(model, strategy, layer)
        bytes_l = full_layer_bytes // m
        _layer_grad = grad_name(layer, "layer_weights")
        # +1 表示插入"该层最后一个 bwd 节点之后"。RS 必须等 grad 算完，
        # 不能标 prefetch（数据依赖 bwd 输出）。
        insertions.append((idx + 1, ComputeNode(
            name=f"L{layer}/zero3_rs_bwd",
            node_type="comm", stream="comm", phase="bwd",
            duration=0.0, flops_useful=0.0, flops_hw=0.0,
            mem_bytes=bytes_l, op_class="reducescatter",
            extras={"n_ranks": n_ranks, "scope": None, "zero3": True,
                    "dim": zero3_dim,
                    "gpu_weight_bytes": full_layer_bytes},   # BBB-P0
            inputs=(_layer_grad,),
            outputs=(_layer_grad,),
        )))

    # 排序：按原 idx 倒序插入；同 idx 时保持插入顺序（fwd_AG / bwd_AG / RS）
    insertions.sort(key=lambda t: -t[0])
    for idx, node in insertions:
        sg.nodes.insert(idx, node)


def map_strategy(
    cluster: ClusterConfig,
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    pp_bidirectional_p2p: bool = False,
) -> StagedGraph:
    """Produce the staged graph for the given strategy.

    **Phase 0 (2026-05)**: pp_bidirectional_p2p=True (Phase 3 真实多 stage DAG 用)
    让 `_append_pp_p2p` 额外 emit `pp_recv_fwd`/`pp_send_bwd` 2 向, 配齐 4 向供
    跨 stage 拼接。 默认 False = 历史 2 向行为 (闭式单代表 stage 路径不变)。
    """
    gpus_per_node = cluster.nodes[0].gpus_per_node * cluster.nodes[0].gpu_specs.dies_per_package

    # Build one ComputeGraph per PP stage.
    stages: list[ComputeGraph] = []
    for s in range(strategy.pp):
        g = build_graph(model, strategy, op, stage_idx=s)
        _annotate_scope(g, gpus_per_node)
        # ZeRO-3：每层 AG/RS 事件
        _inject_zero3_layer_comm(g, model, strategy)
        stages.append(g)

    _append_pp_p2p(stages, strategy, model, cluster,
                   bidirectional=pp_bidirectional_p2p)

    # ZeRO-1 / ZeRO-2 才发"末段一次大 AR"。ZeRO-3 已经在每层 RS 了 grads。
    #
    # ZeRO-1：grads 不分片，单次 AllReduce（comm_model 内部走 ring = RS + AG），
    #         optim 之后 BF16 working params 需要 sync——但 ZeRO-1 通常用 master-copy
    #         本地更新，这里简化只算 grad AR。
    # ZeRO-2：grads 分片。真实通信结构是 **ReduceScatter (grads) + AllGather
    #         (updated params)** 两个 collective，总 bytes ≈ 1× AR（因为 ring
    #         AR 本来就 = RS + AG）。但显式拆分能：
    #           1) 让通信分项表看到这两个分项，符合 NCCL / HCCL 实际行为
    #           2) RS / AG 跟 AR 在 latency 模型上有差异，更准
    if strategy.attn_dp > 1 and strategy.zero_stage in (1, 2):
        # **关键：bytes 除以 m**。simulator 把 phase="bwd" 节点跨 m 个 microbatch
        # 复制 m 次（每 mb 一份），所以 ZeRO-1/2 末段的「per-iter 1 次大 AR」节点
        # 在 timeline 上会出现 m 次。同 ZeRO-3 的处理（`_inject_zero3_layer_comm`
        # 也 `bytes // m`）保持一致——这样 m 个 mb 累加后总 bytes ≈ 1× per_stage_ar，
        # 跟真实 iter 末"一次大 AR"匹配。
        # 历史 bug：之前每个复制副本都用 full per_stage_ar 字节，total grad-AR
        # 字节高估 m × pp 倍（实测 256 events × 4.6ms = 1178ms，应只 30ms 量级）。
        m = max(strategy.num_microbatches, 1)
        per_stage_ar = _grad_ar_bytes(model, strategy) / max(strategy.pp, 1) / m
        # PyTorch DDP bucket pipelining: bucket size 默认 25 MB。per-rank per-iter
        # 真实 grad-AR bytes = per_stage_ar × m × pp（× m 回补 simulator 复制，
        # × pp 因为每 rank 在所有 stage 上累加，但 actually rank 只持自己 stage 的
        # grad，所以 per-rank-iter = per_stage_ar × m）。
        # bucket_count = max(1, per-rank-iter-bytes / 25MB)
        # → exposed = AR_total / bucket_count（last bucket 仍要等其 grad 出来）
        # 大模型 (≥ 25MB shard) bucket 数 > 1，K 自动放宽；小模型 K=1 即"全顺序"
        # **II 修 (2026-05)**: cap MAX_BUCKETS=256 防 10T 类大模型节点爆炸,
        # 物理下界 single_bucket_time 主导 → 数学等价 (见 module 顶 MAX_BUCKETS comment)
        per_rank_iter_bytes = per_stage_ar * m
        bucket_count = min(max(1, int(per_rank_iter_bytes / 25e6)), MAX_BUCKETS)
        # **关键的 last-bucket 物理下界**：用 comm_model 真的算一个 25 MB bucket
        # 在当前 dp 拓扑上的 AR 时间。这是 exposed 的物理下界——再多 bucket
        # 流水也不能把 last bucket 缩到 < 1 个 NCCL kernel 时间。
        #
        # 旧公式 `exposed = nominal / K` 假设 per-bucket 时间跟 bytes 严格成
        # 比例（线性 bandwidth 模型），对大集群严重低估：
        #   DSV3 × 950DT_8192：nominal=109ms, K=1573 → exposed=0.07ms
        #   真实 25MB AR(8192 ranks) ≈ 1.26ms（含 hier alpha+beta 项）
        #   差 18×。Simulator 把 99.93% AR "藏"在 bwd 里，MFU 被高估约 0.5-1pt。
        from llmperf.models.comm_model import CommModel as _CM
        _cm_for_bucket = _CM(cluster)
        # 用 op_class="allreduce" 模拟 last bucket（ZeRO-1 单次 AR；ZeRO-2
        # RS+AG 也按 hier_AR 时间，跟 mem_bytes=per_stage_ar/2 那两个事件一致）
        single_bucket_time = _cm_for_bucket.estimate(
            "allreduce",
            n_ranks=strategy.attn_dp,
            bytes_per_rank=25e6,   # DDP 默认 bucket_cap_mb=25
            scope=None,            # 跟主 AR 同 tier 选择
        ).duration
        for sg in stages:
            optim_idx = next(
                (i for i, n in enumerate(sg.nodes) if n.phase == "optim"),
                len(sg.nodes),
            )
            if strategy.zero_stage == 1:
                # ZeRO-1：单 AR（含 RS+AG 隐式两步）
                # **EEE-2d**: in-place sync 整 stage grads, in/out 同 obj_id
                _dp_grad = grad_name(None, "dp_stage_all")
                sg.nodes.insert(
                    optim_idx,
                    ComputeNode(
                        name="dp_grad_allreduce",
                        node_type="comm", stream="comm", phase="bwd",
                        duration=0.0, flops_useful=0.0, flops_hw=0.0,
                        mem_bytes=per_stage_ar, op_class="allreduce",
                        extras={"n_ranks": strategy.attn_dp, "scope": None,
                                "dim": "dp",
                                "bucket_count": bucket_count,
                                "single_bucket_time": single_bucket_time},
                        inputs=(_dp_grad,),
                        outputs=(_dp_grad,),
                    ),
                )
            else:
                # ZeRO-2：拆成 RS (grads) + AG (updated params) 两个事件。
                #
                # bytes 分配：ring AR 字节 = RS + AG，各占一半。每个事件用
                # per_stage_ar / 2，total bytes 跟原 ZeRO-1 单 AR 持平。
                #
                # **op_class 都用 "allreduce" 不用 "reducescatter"/"allgather"** 的理由：
                # comm_model 的 AR 算法支持 hierarchical 优化（intra-node RS +
                # inter-node AR + intra-node AG），IB 上只传 P/n_inner；而单独的
                # RS / AG 现在只走 ring 没 hier 优化，会让 inter-node 慢链路传
                # full P，时间膨胀 ~8-12×。NCCL/HCCL 实际上对 ZeRO-2 的 RS/AG
                # 也做 hierarchical 优化，跟 hier AR 时间接近——所以"两个 hier AR
                # 各半 bytes"是更准的代理。
                # 等 comm_model 给 RS/AG 加 hier 算法后再切回精确 op_class。
                #
                # name + extras 标签让 dashboard 按 ZeRO-2 RS / AG 分项展示。
                half_bytes = per_stage_ar / 2.0
                # ZeRO-2 单个 bucket 的 RS+AG 时间 ≈ 单个 25MB hier_AR 的一半
                # （RS 和 AG 各 12.5 MB），但 last bucket 的物理下界仍然是
                # 一个完整 NCCL 调度周期。保守用 single_bucket_time / 2 给每个
                # 事件（RS 和 AG 各一）的下界，加起来 = single_bucket_time。
                half_bucket_time = single_bucket_time / 2.0
                # **顺序：RS → optim → AG**（物理正确）
                # ZeRO-2 pipeline 标准顺序：
                #   1. bwd 计算 grads
                #   2. RS：把 grads 跨 rank 切片 reduce-scatter
                #   3. Optim step：每张卡更新自己持有的那片参数 (local shard)
                #   4. AG：把更新后的参数 all-gather 回所有 rank，给下个 iter
                #      的 fwd 用
                # AG 必须在 optim 之后（all-gather 的是 **updated** params；
                # optim 前的 AG 没意义，且容易让用户误以为 AG 是 "prefetch
                # params for bwd" 那种 ZeRO-3 语义）。
                #
                # 实现：先 insert RS at optim_idx → 列表 [...,RS,optim,...]
                #       再 insert AG at optim_idx + 2 → [...,RS,optim,AG,...]
                #       （optim_idx 是 RS 插入前的 optim 位置；插完 RS 后 optim
                #       在 optim_idx+1，再在 optim_idx+2 插 AG 就放到 optim 后）
                # **EEE-2d**: ZeRO-2 RS/AG in-place sync (跟 ZeRO-1 同 grad obj_id)
                _zero2_grad = grad_name(None, "dp_stage_all")
                _zero2_param = param_name(None, "dp_stage_all")
                sg.nodes.insert(
                    optim_idx,
                    ComputeNode(
                        name="dp_grad_reducescatter",
                        node_type="comm", stream="comm", phase="bwd",
                        duration=0.0, flops_useful=0.0, flops_hw=0.0,
                        mem_bytes=half_bytes, op_class="allreduce",
                        extras={
                            "n_ranks": strategy.attn_dp, "scope": None,
                            "dim": "dp",
                            "zero2_grad": True,
                            "bucket_count": bucket_count,
                            "single_bucket_time": half_bucket_time,
                        },
                        inputs=(_zero2_grad,),
                        outputs=(_zero2_grad,),
                    ),
                )
                sg.nodes.insert(
                    optim_idx + 2,  # AFTER optim (was optim_idx + 1 = before optim)
                    ComputeNode(
                        name="dp_param_allgather",
                        node_type="comm", stream="comm", phase="bwd",
                        duration=0.0, flops_useful=0.0, flops_hw=0.0,
                        mem_bytes=half_bytes, op_class="allreduce",
                        extras={
                            "n_ranks": strategy.attn_dp, "scope": None,
                            "dim": "dp",
                            "zero2_param": True,
                            "bucket_count": bucket_count,
                            "single_bucket_time": half_bucket_time,
                        },
                        inputs=(_zero2_param,),
                        outputs=(_zero2_param,),
                    ),
                )

    # HSDP：ZeRO-3 + hsdp_group_size 时，iter 末追加一次"跨 group AllReduce"
    # 同步 grad shard。bytes per rank = layer_params/(tp×hsdp_group_size)。
    #
    # **scope 必须显式锁到最外层 tier**：HSDP cross-group AR 的 num_replicas
    # 个 group leader 在物理上跨**多个最外层 domain**分布（例如 950DT_8192 拓扑
    # 下 128 个 replica leader 分散在 8 个 SuperPoD，每 SuperPoD 持 16 个 leader）。
    # 如果 scope=None，comm_model._pick_tier(n_ranks=128) 会看 128 < 1024 就
    # 选 superpod_1024 tier（200 GB/s 单 SuperPoD 内带宽），物理上是错的——这些
    # leaders 物理上根本不在同一个 SuperPoD。修复：显式传最外层非 intra_package
    # tier name（一般是 inter_superpod / inter_node / RoCE），强制走慢链路 BW。
    # comm_model.estimate 仍会枚举 hier 候选并取 min，所以 inner-tier 优化
    # 不会丢；只是 outer 路径被锁死到正确 tier。
    # （TODO comm_model audit：现行 hier 候选还是按 inner_tier.domain_size 数字
    # 选 inner_size，HSDP 真实的 inner subgrouping 是「每最外层 domain 持
    # num_replicas/num_outermost_domain 个 leader」，跟 tier domain_size 无关。
    # 当前 hier 候选 hier_switch_64 / hier_superpod_1024 物理上不可达，只是公式
    # 凑得过。后续需要把"按物理 rank placement 选 hier inner"建模进去。）
    if (strategy.zero_stage == 3 and strategy.hsdp_group_size is not None
            and strategy.attn_dp > strategy.hsdp_group_size):
        from llmperf.models.memory_model import _count_params
        m_hsdp = max(strategy.num_microbatches, 1)
        num_replicas = strategy.attn_dp // strategy.hsdp_group_size
        # 每张卡持的 grad shard bytes（已被 tp + hsdp_group 双层 shard）
        total_params = _count_params(model)
        per_rank_grad_bytes = (
            total_params * DTYPE_BYTES[strategy.amp_dtype]
            // (strategy.tp * strategy.hsdp_group_size)
        )
        # /m 补偿：同 ZeRO-1/2 套路（phase="bwd" 被复制 m 次）
        per_stage_xgroup_ar = per_rank_grad_bytes // max(strategy.pp, 1) // m_hsdp
        # bucket count: based on per-rank per-iter total bytes
        # **II 修 (2026-05)**: cap MAX_BUCKETS=256 防 10T 类大模型节点爆炸,
        # 用户截图 fake-kimi-10T pp=1 z=3 见 bucket 12671 → simulator 9-16s。
        # 物理 max(nominal/N, single_bucket_time) 在 N>~80 下界主导, cap 数学等价。
        per_rank_iter_bytes_hsdp = per_stage_xgroup_ar * m_hsdp
        bucket_count_hsdp = min(
            max(1, int(per_rank_iter_bytes_hsdp / 25e6)),
            MAX_BUCKETS,
        )
        # 找最外层 tier name（跳过 intra_package；通常是 inter_superpod / inter_node）
        non_pkg_tiers = [t for t in cluster.tiers() if t.name != "intra_package"]
        outermost_tier_name = non_pkg_tiers[-1].name if non_pkg_tiers else None
        # 同 ZeRO-1/2 last-bucket 物理下界：跨 group 的 25 MB AR 真实时间
        # **关键**：显式 scope=outermost_tier_name + disable_hier=True
        # （num_replicas 个 group leader 物理上跨多个最外层 domain 分布，
        # 任何 hier_inner 候选都物理不可达；详见 doc/modeling/comm_placement.md §2.2）
        from llmperf.models.comm_model import CommModel as _CM_hsdp
        single_bucket_time_hsdp = _CM_hsdp(cluster).estimate(
            "allreduce", n_ranks=num_replicas,
            bytes_per_rank=25e6, scope=outermost_tier_name,
            disable_hier=True,
        ).duration
        for sg in stages:
            optim_idx = next(
                (i for i, n in enumerate(sg.nodes) if n.phase == "optim"),
                len(sg.nodes),
            )
            # **EEE-2d**: HSDP xgroup AR in-place sync (跟 ZeRO grad obj_id 同)
            _hsdp_grad = grad_name(None, "hsdp_xgroup_all")
            sg.nodes.insert(
                optim_idx,
                ComputeNode(
                    name="hsdp_xgroup_grad_allreduce",
                    node_type="comm", stream="comm", phase="bwd",
                    duration=0.0, flops_useful=0.0, flops_hw=0.0,
                    mem_bytes=per_stage_xgroup_ar, op_class="allreduce",
                    extras={"n_ranks": num_replicas,
                            "scope": outermost_tier_name,
                            "disable_hier": True,
                            "hsdp_xgroup": True, "dim": "hsdp",
                            "bucket_count": bucket_count_hsdp,
                            "single_bucket_time": single_bucket_time_hsdp},
                    inputs=(_hsdp_grad,),
                    outputs=(_hsdp_grad,),
                ),
            )

    return StagedGraph(
        stages=stages,
        pp_size=strategy.pp,
        n_microbatches=strategy.num_microbatches,
    )
