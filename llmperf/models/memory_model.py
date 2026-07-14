"""Per-GPU memory breakdown (doc/modeling/parallel_strategy.md §3).

Captures: param shard + grad shard + optimizer state + master weights +
activations (with 1F1B in-flight modeling) + comm buffer + PP buffer +
fragmentation.

M0 scope: dense models only, no PP/EP/SP/CP/recompute (those defaulted to
the simplest cases). MoE & PP arrive in M1/M2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.models.op_model import DTYPE_BYTES

# Activation cost per (B, S, d) per layer (rough Megatron formula)
# act_per_layer ≈ B*S*d * (10 + 24/tp) bytes — design §3.4
_ACT_BASE_COEF = 10.0
_ACT_TP_COEF = 24.0

# Bytes per param of master copy (FP32) and optimizer states (FP32 m,v)
_MASTER_BYTES_PER_PARAM = 4
_OPTIM_BYTES_PER_PARAM = 8  # AdamW: m + v (both FP32)
# V4 Muon optimizer: 不存 m+v 两份动量，仅复用 grad buffer 做 Newton-Schulz
# orthogonalization → optimizer state ≈ 0 bytes/param。这是 V4 训练显存
# 大头省的地方（V4 paper §3.5）。
_MUON_OPTIM_BYTES_PER_PARAM = 0


# V4 muon_hybrid 路由：哪些 component 走 Muon vs 走 AdamW
# Paper §3.5: "AdamW retained for the embedding module, prediction head,
# static biases and gating factors of mHC modules, and all RMSNorm weights"
# → AdamW: embed_lm_head, norm, mtp（含 MTP head）
# → Muon: attn, dense_ffn, moe_expert, router
_MUON_HYBRID_ADAMW_COMPONENTS = {"embed_lm_head", "norm", "mtp"}


def _is_muon_param(component: str, optimizer: str) -> bool:
    """Return True if the given component goes through Muon optimizer."""
    if optimizer == "muon":
        return True
    if optimizer == "muon_hybrid":
        return component not in _MUON_HYBRID_ADAMW_COMPONENTS
    return False    # adamw


def _optim_bytes_per_param(component: str, optimizer: str) -> int:
    """Per-param optimizer state bytes. Muon: 0; AdamW: 8 (m+v FP32)."""
    return (
        _MUON_OPTIM_BYTES_PER_PARAM
        if _is_muon_param(component, optimizer)
        else _OPTIM_BYTES_PER_PARAM
    )


@dataclass
class MemoryBreakdown:
    param_bytes: float
    grad_bytes: float
    optim_bytes: float
    master_bytes: float
    activation_bytes: float
    comm_buffer_bytes: float
    pp_buffer_bytes: float
    fragmentation_extra: float

    # ─── 组件级细分（默认 0 保后向兼容；新代码可读）──────────────────────────
    # 按组件拆 params（ Σ 应近似 = param_bytes，差额是 dtype 截断/边界）
    param_attention_bytes: float = 0.0
    param_dense_ffn_bytes: float = 0.0
    param_moe_expert_bytes: float = 0.0     # routed + shared expert FFN
    param_router_bytes: float = 0.0         # router 矩阵 d × n_routed
    param_embed_lm_head_bytes: float = 0.0
    param_norm_bytes: float = 0.0           # rmsnorm gain/bias
    param_mtp_bytes: float = 0.0            # MTP heads (DSV3 §5；仅最后 stage)
    param_engram_bytes: float = 0.0         # sparse Engram table shard

    # 按组件拆 activation（Σ ≈ activation_bytes）。Megatron Selective Activation
    # Recomputation 表 2：attn_per_layer ≈ B*S*d * (5 + 10/tp), ffn_per_layer
    # ≈ B*S*d * (5 + 14/tp). 相加 = 10 + 24/tp 与 _ACT_BASE_COEF + _ACT_TP_COEF/tp
    # 一致。
    activation_attention_bytes: float = 0.0
    activation_ffn_bytes: float = 0.0

    # 透明度字段（dashboard 用，方便用户看激活公式底层数）
    activation_per_layer_per_mb_bytes: float = 0.0
    inflight_microbatches: int = 1
    recompute_factor_used: float = 1.0
    layers_per_stage: int = 1

    # PP buffer 拆 send / recv（方便看双 buffer 含义）
    pp_send_bytes: float = 0.0
    pp_recv_bytes: float = 0.0
    # **EEE-4 修 (2026-05-28)** + **(2026-05-29) 字段移到 cluster**: host_offload_bytes
    # — strategy.offload_activations=True 时 activation 搬到 CPU pinned memory 的总
    # 字节数。 dashboard tooltip 显示 host 用量, validate_strategy 比较
    # cluster.host_memory_per_gpu_bytes (集群级) 判 host OOM。
    host_offload_bytes: float = 0.0

    # ─── Per-stage 激活分布（dashboard "PP 在飞激活分布" 用）─────────────────
    # 这些 list 在 PP > 1 时由 estimate() 填充；len == strategy.pp。
    # PP == 1 时 len == 1（[bd_max 自身]）。Default-空保后向兼容。
    per_stage_activation_bytes: list[float] = field(default_factory=list)
    per_stage_attn_bytes: list[float] = field(default_factory=list)
    per_stage_ffn_bytes: list[float] = field(default_factory=list)
    per_stage_inflight: list[int] = field(default_factory=list)
    per_stage_layers: list[int] = field(default_factory=list)
    pp_schedule_used: str = "1f1b"

    # ─── Aggregations ───
    @property
    def static_bytes(self) -> float:
        """Persistent model state: weights + grads + optimizer + FP32 master.

        These bytes live for the whole training run and don't grow with
        microbatch / sequence length.
        """
        return (
            self.param_bytes
            + self.grad_bytes
            + self.optim_bytes
            + self.master_bytes
        )

    @property
    def runtime_bytes(self) -> float:
        """Peak runtime memory: activations + comm buffers + PP send/recv.

        Grows with microbatch × seq_len × layers_per_stage. This is what
        recomputation, SP, and CP are designed to reduce.
        """
        return (
            self.activation_bytes
            + self.comm_buffer_bytes
            + self.pp_buffer_bytes
        )

    @property
    def total(self) -> float:
        return self.static_bytes + self.runtime_bytes + self.fragmentation_extra

    @property
    def fragmentation_share_static(self) -> float:
        """Approximate split of fragmentation between static and runtime."""
        if self.total <= 0:
            return 0.0
        return self.fragmentation_extra * (
            self.static_bytes / max(self.static_bytes + self.runtime_bytes, 1)
        )

    @property
    def static_total(self) -> float:
        """Static incl. its share of fragmentation."""
        return self.static_bytes + self.fragmentation_share_static

    @property
    def runtime_total(self) -> float:
        """Runtime incl. its share of fragmentation."""
        return self.runtime_bytes + (
            self.fragmentation_extra - self.fragmentation_share_static
        )


def _attention_params(model: ModelConfig) -> int:
    """Per-layer attention parameter count."""
    d = model.hidden_size
    h = model.num_attention_heads

    if model.attn_type in ("mla", "mla_dsa"):
        # MLA: c_q + c_kv + q_nope_up + q_rope_up + kv_up + out_proj
        assert model.q_lora_rank is not None
        assert model.kv_lora_rank is not None
        assert model.qk_nope_head_dim is not None
        assert model.qk_rope_head_dim is not None
        assert model.v_head_dim is not None
        q_lora = model.q_lora_rank
        kv_lora = model.kv_lora_rank
        nope = model.qk_nope_head_dim
        rope = model.qk_rope_head_dim
        v_dim = model.v_head_dim
        c_q = d * q_lora
        c_kv = d * (kv_lora + rope)
        q_nope_up = q_lora * h * nope
        q_rope_up = q_lora * h * rope
        kv_up = kv_lora * h * (nope + v_dim)
        out_proj = h * v_dim * d
        return c_q + c_kv + q_nope_up + q_rope_up + kv_up + out_proj
    else:
        kv = model.num_kv_heads or h
        qkv = d * d + 2 * d * (d * kv // h)
        o = d * d
        return qkv + o


def _dense_ffn_params(model: ModelConfig) -> int:
    """Per-layer dense SwiGLU FFN parameter count."""
    return 3 * model.hidden_size * model.ffn_hidden_size


def _moe_ffn_params(model: ModelConfig) -> int:
    """Per-layer MoE FFN parameter count: shared FFN + N×routed FFN + router.

    Each expert is a SwiGLU FFN with `moe_intermediate_size`.
    """
    assert model.num_routed_experts is not None
    assert model.moe_intermediate_size is not None
    d = model.hidden_size
    me = model.moe_intermediate_size
    n_routed = model.num_routed_experts
    n_shared = model.num_shared_experts or 0
    expert_params = 3 * d * me
    router_params = d * n_routed
    return router_params + (n_routed + n_shared) * expert_params


def _count_params(model: ModelConfig) -> int:
    """Total parameter count for any model in the registry (dense or MoE)."""
    d = model.hidden_size
    L = model.num_layers
    V = model.vocab_size

    attn = _attention_params(model)
    rmsnorm = 2 * d
    dense_ffn = _dense_ffn_params(model)
    moe_ffn = _moe_ffn_params(model) if model.is_moe else 0

    total = 0
    for i in range(L):
        is_moe_layer = model.is_moe and model.is_layer_moe(i)
        ffn = moe_ffn if is_moe_layer else dense_ffn
        total += attn + ffn + rmsnorm

    embed = V * d
    lm_head = 0 if model.tie_word_embeddings else V * d
    return int(total + embed + lm_head + float(getattr(model, "engram_params", 0.0)))


def _count_active_params(model: ModelConfig) -> int:
    """Active parameters per token (for MoE: dense_part + (top_k+shared)/routed × moe_ffn)."""
    if not model.is_moe:
        return _count_params(model)

    d = model.hidden_size
    L = model.num_layers
    V = model.vocab_size
    assert model.top_k is not None
    assert model.num_routed_experts is not None
    assert model.moe_intermediate_size is not None

    attn = _attention_params(model)
    rmsnorm = 2 * d
    dense_ffn = _dense_ffn_params(model)

    me = model.moe_intermediate_size
    n_shared = model.num_shared_experts or 0
    active_routed = model.top_k
    expert_params = 3 * d * me
    router_params = d * model.num_routed_experts
    moe_active = router_params + (active_routed + n_shared) * expert_params

    total = 0
    for i in range(L):
        is_moe_layer = model.is_moe and model.is_layer_moe(i)
        ffn_active = moe_active if is_moe_layer else dense_ffn
        total += attn + ffn_active + rmsnorm

    embed = V * d
    lm_head = 0 if model.tie_word_embeddings else V * d
    return total + embed + lm_head


def _count_optimizer_params(model: ModelConfig) -> int:
    """Dense optimizer/grad-clip parameter count.

    Engram is modeled as a sparse table: it contributes to total parameters and
    persistent HBM, but not to full dense optimizer scans every iteration.
    """
    return int(_count_params(model) - float(getattr(model, "engram_params", 0.0)))


# Backwards-compat alias used by tests / CLI
def _count_dense_params(model: ModelConfig) -> int:  # noqa: D401
    """Alias kept for back-compat with M0 tests; works for any model."""
    return _count_params(model)


def _count_params_expert(model: ModelConfig) -> int:
    """Count of expert FFN params only (the EP-shardable portion).

    Includes routed + shared expert FFN matrices, excludes router and dense FFN.
    """
    if not model.is_moe:
        return 0
    assert model.num_routed_experts is not None
    assert model.moe_intermediate_size is not None
    d = model.hidden_size
    me = model.moe_intermediate_size
    n_routed = model.num_routed_experts
    n_shared = model.num_shared_experts or 0
    expert_params = 3 * d * me

    moe_layers = sum(1 for i in range(model.num_layers) if model.is_layer_moe(i))
    return moe_layers * (n_routed + n_shared) * expert_params


def _count_params_non_expert(model: ModelConfig) -> int:
    """Total params minus expert FFN."""
    return _count_params(model) - _count_params_expert(model)


def _layer_range_for_stage(num_layers: int, pp: int, stage_idx: int) -> tuple[int, int]:
    """Mirror compute_graph._layer_range_for_stage so memory model uses the
    SAME per-stage layer assignment as the simulator.

    Stage 0 holds embedding and stage pp-1 holds lm_head; both get one fewer
    transformer layer when pp >= 4 and num_layers >= pp + 2 ("end-stage relief").
    """
    if pp <= 1:
        return 0, num_layers
    relief = pp >= 4 and num_layers >= pp + 2
    if relief:
        middle_size = (num_layers + 2) // pp
        edge_size = max(1, middle_size - 1)
        sizes = [edge_size] + [middle_size] * (pp - 2) + [edge_size]
        residual = num_layers - sum(sizes)
        i = 1
        while residual > 0 and i < pp - 1:
            sizes[i] += 1
            residual -= 1
            i = i + 1 if i + 1 < pp - 1 else 1
        while residual < 0 and any(sizes[1:-1]):
            sizes[pp // 2] = max(1, sizes[pp // 2] - 1)
            residual += 1
    else:
        base = num_layers // pp
        extra = num_layers - base * pp
        sizes = [base + (1 if i < extra else 0) for i in range(pp)]
    start = sum(sizes[:stage_idx])
    end = start + sizes[stage_idx]
    return start, end


def _count_attn_params_in_range(model: ModelConfig, start: int, end: int) -> int:
    return _attention_params(model) * (end - start)


def _count_dense_ffn_in_range(model: ModelConfig, start: int, end: int) -> int:
    """Sum dense FFN params for layers in [start, end) that are NOT MoE."""
    if not model.is_moe:
        return _dense_ffn_params(model) * (end - start)
    n_dense = sum(1 for i in range(start, end) if not model.is_layer_moe(i))
    return _dense_ffn_params(model) * n_dense


def _count_moe_expert_in_range(model: ModelConfig, start: int, end: int) -> int:
    """Sum routed + shared expert FFN params for MoE layers in [start, end)."""
    if not model.is_moe:
        return 0
    assert model.num_routed_experts is not None
    assert model.moe_intermediate_size is not None
    n_routed = model.num_routed_experts
    n_shared = model.num_shared_experts or 0
    expert_p = 3 * model.hidden_size * model.moe_intermediate_size
    n_moe = sum(1 for i in range(start, end) if model.is_layer_moe(i))
    return n_moe * (n_routed + n_shared) * expert_p


def _count_router_in_range(model: ModelConfig, start: int, end: int) -> int:
    """Router matrix d × n_routed per MoE layer."""
    if not model.is_moe:
        return 0
    assert model.num_routed_experts is not None
    n_moe = sum(1 for i in range(start, end) if model.is_layer_moe(i))
    return n_moe * model.hidden_size * model.num_routed_experts


def _count_norm_in_range(model: ModelConfig, start: int, end: int) -> int:
    """2 RMSNorm per layer (pre-attn + pre-FFN), each d params."""
    return 2 * model.hidden_size * (end - start)


def _inflight_for_stage(
    stage_idx: int,
    pp: int,
    m: int,
    schedule: str,
    num_chunks: int = 1,
) -> int:
    """In-flight microbatch count for activation memory, by PP schedule.

    1F1B 阶梯：stage_i 在 warmup 末持有 min(pp-i, m) 份激活；stage 0 最重。
    ZB-1P 与 1F1B 等价（仅延迟 grad）；ZB-2P 多 1 份 split B-pass。
    Interleaved 1F1B：v chunks → warmup 期 ≈ base × (1 + (v-1)/v)，cap m。
    DualPipe：DSV3 paper §3.4 明确说 activation memory "comparable to ZB1P"，
        即 ≈ 1F1B。双向流水靠 chunks 切半而非整 mb 翻倍，所以每 stage 持的
        激活量级跟 1F1B 一样。dashboard 上 dualpipe 跟 1f1b 显示相同高度。
    GPipe 全 m 份（warmup 期所有 fwd 都做完才开始 bwd）。
    """
    if pp <= 1:
        return 1
    base = min(pp - stage_idx, m)
    if schedule == "gpipe":
        return m
    if schedule in ("1f1b", "zb1p", "dualpipe"):
        # dualpipe per paper §3.4: comparable activation memory to ZB1P
        return base
    if schedule == "dualpipe_v":
        # **V 修 (2026-05)**: DualPipe-V Cut-in-half. paper Table 1: activation
        # = (d+1)/2 vs dualpipe d+1 = **memory 减半 per device**。 V-shape 让单
        # rank 只持 1 stage activation (vs dualpipe 持 2 stage activation buffer)。
        # 简化: max(1, base // 2) 反映 stage-level 减半 (精确 per-stage_idx
        # cut-in-half 拓扑留 Phase F++)。
        return max(1, base // 2)
    if schedule == "zb2p":
        return min(base + 1, m)
    if schedule == "interleaved_1f1b":
        v = max(num_chunks, 1)
        return min(round(base * (1 + (v - 1) / v)), m)
    return base  # 未识别 schedule → 1F1B 保守


class MemoryModel:
    def __init__(self, cluster: ClusterConfig) -> None:
        self.cluster = cluster
        self.gpu_capacity = cluster.nodes[0].gpu_specs.memory_capacity

    def estimate(
        self,
        model: ModelConfig,
        strategy: ParallelStrategy,
        fragmentation_factor: float = 1.12,
    ) -> MemoryBreakdown:
        """
        fragmentation_factor 默认 1.12（PyTorch caching allocator 在大模型训练
        实测 frag 10-15%；之前 1.07 偏激进，对应 expandable_segments 调过的
        最优值，不代表大多数部署）。
        """
        """Estimate per-die memory.

        With PP > 1 we compute per-stage breakdowns (using the SAME layer
        assignment as compute_graph._layer_range_for_stage) and return the
        **bottleneck** (max-total) stage — that's what determines OOM. Without
        this, paper configs (DSV3 PP=16) wrongly report all 671B params on
        every die and falsely OOM.
        """
        if strategy.pp <= 1:
            bd = self._estimate_for_stage(
                model, strategy, 0, model.num_layers,
                has_embed=True, has_lm_head=True,
                fragmentation_factor=fragmentation_factor,
                stage_idx=0,
            )
            # Pp=1 path: 单元素 list 让 dashboard 统一处理
            bd.per_stage_activation_bytes = [bd.activation_bytes]
            bd.per_stage_attn_bytes = [bd.activation_attention_bytes]
            bd.per_stage_ffn_bytes = [bd.activation_ffn_bytes]
            bd.per_stage_inflight = [bd.inflight_microbatches]
            bd.per_stage_layers = [bd.layers_per_stage]
            bd.pp_schedule_used = strategy.pp_schedule
            return bd
        breakdowns = []
        for stage_idx in range(strategy.pp):
            start, end = _layer_range_for_stage(
                model.num_layers, strategy.pp, stage_idx,
            )
            bd = self._estimate_for_stage(
                model, strategy, start, end,
                has_embed=(stage_idx == 0),
                has_lm_head=(stage_idx == strategy.pp - 1),
                fragmentation_factor=fragmentation_factor,
                stage_idx=stage_idx,
            )
            breakdowns.append(bd)
        # Bottleneck stage = whichever uses the most memory (drives OOM)
        bd_max = max(breakdowns, key=lambda b: b.total)
        # 把 per-stage 视图 attach 到 bottleneck（保 return 单 breakdown 兼容）
        bd_max.per_stage_activation_bytes = [
            b.activation_bytes for b in breakdowns
        ]
        bd_max.per_stage_attn_bytes = [
            b.activation_attention_bytes for b in breakdowns
        ]
        bd_max.per_stage_ffn_bytes = [
            b.activation_ffn_bytes for b in breakdowns
        ]
        bd_max.per_stage_inflight = [
            b.inflight_microbatches for b in breakdowns
        ]
        bd_max.per_stage_layers = [b.layers_per_stage for b in breakdowns]
        bd_max.pp_schedule_used = strategy.pp_schedule
        return bd_max

    def _estimate_for_stage(
        self,
        model: ModelConfig,
        strategy: ParallelStrategy,
        start_layer: int,
        end_layer: int,
        *,
        has_embed: bool,
        has_lm_head: bool,
        fragmentation_factor: float = 1.07,
        stage_idx: int = 0,
    ) -> MemoryBreakdown:
        """Memory breakdown for a single PP stage holding layers [start, end).

        embed lives only on stage 0; lm_head only on stage pp-1. With pp=1
        both flags are True.
        """
        dtype_bytes = DTYPE_BYTES[strategy.amp_dtype]
        layers_in_stage = end_layer - start_layer

        # ── Per-stage param counts (only this stage's layers + opt embed/lm_head) ──
        d = model.hidden_size
        V = model.vocab_size

        # 用显式 component TP/EP（commit 1 加的字段；validator 已保证整除全局 tp）
        attn_tp = strategy.attn_tp
        moe_tp = strategy.moe_tp
        moe_ep = strategy.moe_ep if model.is_moe else 1
        moe_shared_tp = strategy.moe_shared_tp
        dense_ffn_tp = strategy.dense_ffn_tp
        global_tp = strategy.tp     # 用于 lm_head/embed/router (vocab 维)

        # 各组件 per-stage count（按 layer 范围 + per-component TP/EP 分片）
        attn_count_local = _count_attn_params_in_range(
            model, start_layer, end_layer,
        ) / attn_tp
        dense_ffn_count_local = _count_dense_ffn_in_range(
            model, start_layer, end_layer,
        ) / dense_ffn_tp
        # MoE routed expert: TP × EP 分片；shared expert: TP only (shared_tp)
        # _count_moe_expert_in_range 把 routed + shared 都算了（cluster 总量）。
        # 这里要分开：routed 用 moe_tp × moe_ep，shared 用 moe_shared_tp × ep_replication
        # 但代码里 routed/shared FFN 同结构，简单做法：拆成 routed_count / shared_count
        if model.is_moe and model.num_routed_experts:
            n_routed = model.num_routed_experts
            n_shared = model.num_shared_experts or 0
            expert_p = 3 * d * (model.moe_intermediate_size or 0)
            n_moe = sum(
                1 for i in range(start_layer, end_layer)
                if model.is_layer_moe(i)
            )
            routed_count = n_moe * n_routed * expert_p
            shared_count = n_moe * n_shared * expert_p
            # routed: 按 moe_tp × moe_ep 分片
            routed_local = routed_count / (moe_tp * moe_ep)
            # shared: 按 moe_shared_tp 分片（不 EP 切，跨 ep ranks 复制）
            shared_local = shared_count / moe_shared_tp
            moe_expert_count_local = routed_local + shared_local
        else:
            moe_expert_count_local = 0.0
        # Router: d × n_routed 矩阵；按 moe_tp 切 (与 expert 一致)
        router_count_local = _count_router_in_range(
            model, start_layer, end_layer,
        ) / moe_tp if model.is_moe else 0.0
        norm_count_local = _count_norm_in_range(
            model, start_layer, end_layer,
        )    # rmsnorm 不分 TP（gain 只 d 维）

        # Embed / lm_head — TP 切 vocab 维（用 global_tp，跟 lm_head gemm 切法一致）
        embed_count_local = (V * d / global_tp) if has_embed else 0
        lm_head_count_local = (
            0 if model.tie_word_embeddings else V * d / global_tp
        ) if has_lm_head else 0
        embed_lm_head_count_local = embed_count_local + lm_head_count_local

        # ── MTP heads (Multi-Token Prediction, DSV3 paper §5) ──
        # 每个 MTP module 包含：1 个完整 transformer block (跟主 layer 同结构)
        #                       + 1 个独立 lm_head (V × d projection)
        # 仅在最后 PP stage 持有。每 MTP 走和主 layer 同样的 TP/EP 分片。
        mtp_count_local = 0.0
        if has_lm_head and model.mtp_modules:
            n_mtp = model.mtp_modules
            # 1 transformer layer per MTP: attn + ffn + norm
            mtp_attn = n_mtp * _attention_params(model) / attn_tp
            if model.is_moe:
                # MTP layer 是 MoE 层（DSV3 paper 描述）
                assert model.num_routed_experts is not None
                assert model.moe_intermediate_size is not None
                expert_p = 3 * d * model.moe_intermediate_size
                n_routed = model.num_routed_experts
                n_shared = model.num_shared_experts or 0
                mtp_ffn = n_mtp * (
                    n_routed * expert_p / (moe_tp * moe_ep)
                    + n_shared * expert_p / moe_shared_tp
                    + d * n_routed / moe_tp                # MTP router
                )
            else:
                mtp_ffn = n_mtp * _dense_ffn_params(model) / dense_ffn_tp
            mtp_norm = n_mtp * 2 * d                       # 2 RMSNorm per layer
            mtp_lmhead = n_mtp * V * d / global_tp         # 独立 lm_head
            mtp_count_local = mtp_attn + mtp_ffn + mtp_norm + mtp_lmhead

        # Sparse Engram table: sharded across all dies and charged as
        # persistent parameter storage, not dense optimizer/grad/master state.
        engram_count_local = (
            float(getattr(model, "engram_params", 0.0))
            / max(float(self.cluster.total_dies), 1.0)
        )

        base_local = (
            attn_count_local
            + dense_ffn_count_local
            + moe_expert_count_local
            + router_count_local
            + norm_count_local
            + embed_lm_head_count_local
            + mtp_count_local
        )

        # ZeRO sharding (design §3.2)
        zero = strategy.zero_stage
        if zero == 0:
            base_param_factor = 1.0
            base_grad_factor = 1.0
            base_optim_factor = 1.0
            base_master_factor = 1.0
        elif zero == 1:
            base_param_factor = 1.0
            base_grad_factor = 1.0
            base_optim_factor = 1.0 / strategy.attn_dp
            base_master_factor = base_optim_factor
        elif zero == 2:
            base_param_factor = 1.0
            base_grad_factor = 1.0 / strategy.attn_dp
            base_optim_factor = base_grad_factor
            base_master_factor = base_optim_factor
        else:  # zero == 3
            base_param_factor = 1.0 / strategy.attn_dp
            base_grad_factor = base_param_factor
            base_optim_factor = base_param_factor
            base_master_factor = base_param_factor

        # ── V4 QAT / Muon: 每 component 算自己的 bytes / dtype / optim ──────
        # Mixed precision: expert + indexer 走 expert_qat_dtype (FP4) when set，
        # 其它走 strategy.amp_dtype。
        # Mixed optimizer: Muon params optim state=0，AdamW params=8 bytes (m+v).
        # Muon ZeRO caveat: Muon 需要 full grad → 它的 grad / optim / master
        # **不能 shard**（base_factor 实际无效，强制 = 1.0）。
        expert_qat = getattr(model, "expert_qat_dtype", None)
        indexer_qat = getattr(model, "indexer_qat_dtype", None)
        optimizer = getattr(model, "optimizer", None) or "adamw"
        amp_bytes = DTYPE_BYTES[strategy.amp_dtype]
        expert_bytes_per = DTYPE_BYTES[expert_qat] if expert_qat else amp_bytes
        indexer_bytes_per = DTYPE_BYTES[indexer_qat] if indexer_qat else amp_bytes

        def _factors_for(component: str) -> tuple[float, float, float, float]:
            """Return (param, grad, optim, master) sharding factors for a
            component. Muon params: param 可 ZeRO shard; grad 保守不 shard
            (Muon Newton-Schulz iteration 需 full grad matrix); optim & master
            **都 = 0**（Muon 是 bf16-native，没有 m/v 二阶动量，**也不需要
            fp32 master copy** — DSV4 paper §3.5: "AdamW retained only for
            embedding/norm/MTP"，意味着其它 component 走 Muon 完全不要 fp32
            master）。"""
            if _is_muon_param(component, optimizer):
                # master_factor=0 → 不算 master_bytes（Muon 跑在 bf16，没有 fp32 master）
                # 旧 bug：返回 1.0 让 master = full bytes，DSV4-Pro 上 master 累
                # 计 ~90 GB/rank，让 z=3 + offload 都救不了 80GB H800
                return (base_param_factor, 1.0, 1.0, 0.0)
            return (base_param_factor, base_grad_factor,
                    base_optim_factor, base_master_factor)

        # 各 component 的 (count, dtype_bytes_per_elem) 元组
        components = [
            ("attention",      attn_count_local,            amp_bytes),
            ("dense_ffn",      dense_ffn_count_local,       amp_bytes),
            ("moe_expert",     moe_expert_count_local,      expert_bytes_per),
            ("router",         router_count_local,          amp_bytes),
            ("norm",           norm_count_local,            amp_bytes),
            ("embed_lm_head",  embed_lm_head_count_local,   amp_bytes),
            ("mtp",            mtp_count_local,             amp_bytes),
        ]
        # Component name → memory_model 内部 optimizer routing key
        # 注：attention/dense_ffn/moe_expert/router → Muon under muon_hybrid
        component_to_optim_key = {
            "attention": "attention",
            "dense_ffn": "dense_ffn",
            "moe_expert": "moe_expert",
            "router": "router",
            "norm": "norm",
            "embed_lm_head": "embed_lm_head",
            "mtp": "mtp",
        }

        param_bytes = 0.0
        grad_bytes = 0.0
        optim_bytes = 0.0
        master_bytes = 0.0
        # 同时收集 per-component param bytes (dashboard 展示)
        comp_param_bytes: dict[str, float] = {}
        for cname, cnt, dtype_per in components:
            pf, gf, of, mf = _factors_for(component_to_optim_key[cname])
            opt_per_param = _optim_bytes_per_param(
                component_to_optim_key[cname], optimizer,
            )
            param_bytes += cnt * pf * dtype_per
            grad_bytes += cnt * gf * dtype_per
            optim_bytes += cnt * of * opt_per_param
            master_bytes += cnt * mf * _MASTER_BYTES_PER_PARAM
            comp_param_bytes[cname] = cnt * pf * dtype_per

        engram_param_bytes = engram_count_local * amp_bytes
        param_bytes += engram_param_bytes

        # ── 组件级 param 细分（per-stage 已经在上面 base_local 拆好了）─────
        param_attention_bytes   = comp_param_bytes["attention"]
        param_dense_ffn_bytes   = comp_param_bytes["dense_ffn"]
        param_moe_expert_bytes  = comp_param_bytes["moe_expert"]
        param_router_bytes      = comp_param_bytes["router"]
        param_embed_lm_head_bytes = comp_param_bytes["embed_lm_head"]
        param_norm_bytes        = comp_param_bytes["norm"]
        param_mtp_bytes         = comp_param_bytes["mtp"]
        param_engram_bytes      = engram_param_bytes

        # Legacy aliases for the rest of this function（activation 计算等仍用）
        dtype_bytes_legacy = amp_bytes
        param_factor = base_param_factor

        # Activation (design §3.4)
        # In-flight microbatch count, schedule-aware + per-stage:
        # 1F1B 阶梯 stage_i 持有 min(pp-i, m)；DualPipe 双向 2×；
        # Interleaved × (1+(v-1)/v)；GPipe 全 m。见 `_inflight_for_stage`。
        inflight = _inflight_for_stage(
            stage_idx=stage_idx,
            pp=strategy.pp,
            m=strategy.num_microbatches,
            schedule=strategy.pp_schedule,
            num_chunks=strategy.num_chunks,
        )

        # ── Recompute mode → activation factor ──
        # Megatron paper "Reducing Activation Recomputation" §4 公式：
        #   no recompute (full memory): bsd × (34 + 5as/h)   per layer
        #   selective (drop attn scores): bsd × 34            per layer
        #   full (only IO retained):     bsd × ~5             per layer
        #
        # 本文件 attn/ffn 公式 bsd × (5+10/tp + 5+14/tp) = bsd × 34 (tp=1)
        # **已经是 selective 之后的值**。
        #
        # 注意：现代训练**默认用 FlashAttention** (`compute_graph` 全部 emit
        # flash_attn / mla_attn op)，FA 不 materialize attention scores，所以
        # "none" 跟 "selective" 在 FA 体系下实际**等价**（FA 自动省掉了
        # 5as/h 项）。我们就让它们 factor 都是 1.0。如果以后加非 FA 路径，
        # 再细化 "none" 加 5as/h 项。
        recompute_factor = {
            "none": 1.0,         # 现代 FA 训练 ≈ selective
            "selective": 1.0,    # 公式已经是 selective
            "sublayer": 0.6,     # paper §3.5 sub-layer recompute
            "full": 0.15,        # 仅留 IO 张量 ≈ 5/34 of full
            "fine_grained": 0.5,
        }[strategy.recompute]

        # SP（统一命名 2026-05）切 attention sequence dim：strategy.sp 是独立
        # 并行维度，下面 common_scale 直接 ÷ sp。旧版有"sp_factor=attn_tp 当
        # attn_sp 标志开启"的 Megatron TP-SP 分支，已废弃 — 用户想要 Megatron
        # TP-SP 语义可设 sp=tp 让 sp 维独立计入。
        # 用 per-stage 实际 layer 数（end - start），不再用 num_layers // pp
        # 不均分时（DSV3 PP=16）某些 stage 4 层 / 某些 5 层，激活差 25%
        layers_per_stage = layers_in_stage
        # Megatron Selective Activation Recomputation table 2 拆分（按 component
        # TP 计算）：
        #   attn_per_layer ≈ B*S*d * (5 + 10/attn_tp)
        #   ffn_per_layer  ≈ B*S*d * (5 + 14/ffn_tp)  其中 ffn_tp 按 layer 类型选
        # 同质场景 attn_tp == moe_tp == dense_ffn_tp 时和原公式一致。
        bsd = strategy.micro_batch * strategy.seq_len * d
        attn_act_per_layer_per_mb = bsd * (5.0 + 10.0 / attn_tp)

        # FFN 激活按 layer 类型加权：dense 层用 dense_ffn_tp，MoE 层用 moe_tp
        if model.is_moe:
            n_dense = sum(
                1 for i in range(start_layer, end_layer)
                if not model.is_layer_moe(i)
            )
            n_moe_layers = layers_in_stage - n_dense
            ffn_act_dense = bsd * (5.0 + 14.0 / dense_ffn_tp) if n_dense > 0 else 0.0
            ffn_act_moe = bsd * (5.0 + 14.0 / moe_tp) if n_moe_layers > 0 else 0.0
            # 把 per-layer-mix 折算成 (avg per layer) × layers_per_stage
            ffn_act_total_in_stage = (
                n_dense * ffn_act_dense + n_moe_layers * ffn_act_moe
            )
            # 报告里的 ffn_act_per_layer_per_mb 用 stage 平均值（仅做透明度展示）
            ffn_act_per_layer_per_mb = (
                ffn_act_total_in_stage / max(layers_per_stage, 1)
            )
        else:
            ffn_act_per_layer_per_mb = bsd * (5.0 + 14.0 / dense_ffn_tp)
            ffn_act_total_in_stage = ffn_act_per_layer_per_mb * layers_per_stage
        act_per_layer_per_mb = attn_act_per_layer_per_mb + ffn_act_per_layer_per_mb

        # 激活总量 = per-layer × scale (attn 是 layer-uniform，FFN 已按层加权过)
        common_scale = recompute_factor * inflight / max(1, strategy.sp)
        activation_attention_bytes = (
            attn_act_per_layer_per_mb * layers_per_stage * common_scale
        )
        activation_ffn_bytes = ffn_act_total_in_stage * common_scale

        # MTP activation：每个 MTP module 在最后 stage 多一层 fwd + lm_head
        # logits buffer (默认 fused-softmax+CE 不 materialize logits, 所以
        # 主要是 1 transformer layer 的激活)
        if has_lm_head and model.mtp_modules:
            activation_attention_bytes += (
                attn_act_per_layer_per_mb * model.mtp_modules * common_scale
            )
            activation_ffn_bytes += (
                ffn_act_per_layer_per_mb * model.mtp_modules * common_scale
            )

        activation_bytes = activation_attention_bytes + activation_ffn_bytes

        # ── Activation offload (CPU pinned memory swap) ───────────────────────
        # 当 strategy.offload_activations=True 时，每层 activation 在 fwd 完成
        # 后 async copy 到 CPU pinned memory，bwd 时 prefetch 回 GPU。GPU 端
        # 只持 prefetch buffer ~= 2 layer activation（current + next in flight）。
        # 节省比例：(layers_per_stage - 2) / layers_per_stage，对大 PP-stage
        # （DSV3/V4 pp=1 时 60+ layer/stage）能省 ~95% activation 显存。
        # 不动 in-flight microbatch 数（multi-mb activation 仍按 inflight 累加，
        # 因为不同 mb 的 prefetch buffer 是独立的）。
        # **EEE-4 修 (2026-05-28)**: host_offload_bytes 算 offload 期间 host 端
        # 总持有的 activation 字节 (= 物理上 PyTorch CPU pinned memory 占用)。
        # offload 时 GPU 只持 2 layer (prefetch buffer + current), host 上持
        # `layers_per_stage - 2` layer × per_layer × inflight (跨 mb prefetch
        # buffer 独立)。 验 host 容量超时 reject (跟 HBM OOM 同策略)。
        host_offload_bytes = 0.0
        if strategy.offload_activations and layers_per_stage > 2:
            # host 上的 activation = offload 走的 layer × per_layer × inflight
            # (= 原 activation 大小 × (1 - offload_factor), 物理转移 GPU→host)
            _offloaded_layers = max(layers_per_stage - 2.0, 0.0)
            _pre_offload_act = (
                activation_attention_bytes + activation_ffn_bytes
            )  # 这是 offload 前的 GPU 总 activation
            offload_layers_eff = 2.0
            offload_factor = offload_layers_eff / max(layers_per_stage, 1)
            # host 持 (1 - offload_factor) 的 activation
            host_offload_bytes = _pre_offload_act * (1.0 - offload_factor)
            activation_attention_bytes *= offload_factor
            activation_ffn_bytes *= offload_factor
            activation_bytes = activation_attention_bytes + activation_ffn_bytes

        # Comm buffer (rough fixed reserve)
        comm_buffer_bytes = 2 * 1024**3  # 2 GB

        # PP send/recv double buffer (design §3.5b) — only for middle stages
        if strategy.pp > 1:
            pp_payload = (
                strategy.micro_batch
                * strategy.seq_len
                * model.hidden_size
                * dtype_bytes
            )
            # 中间 stage 同时持 send + recv 各一份，每份 double buffer
            pp_send_bytes = pp_payload * 2.0
            pp_recv_bytes = pp_payload * 2.0
            pp_buffer_bytes = pp_send_bytes + pp_recv_bytes
        else:
            pp_send_bytes = 0.0
            pp_recv_bytes = 0.0
            pp_buffer_bytes = 0.0

        subtotal = (
            param_bytes
            + grad_bytes
            + optim_bytes
            + master_bytes
            + activation_bytes
            + comm_buffer_bytes
            + pp_buffer_bytes
        )
        fragmentation_extra = subtotal * (fragmentation_factor - 1.0)

        return MemoryBreakdown(
            param_bytes=param_bytes,
            grad_bytes=grad_bytes,
            optim_bytes=optim_bytes,
            master_bytes=master_bytes,
            activation_bytes=activation_bytes,
            comm_buffer_bytes=comm_buffer_bytes,
            pp_buffer_bytes=pp_buffer_bytes,
            fragmentation_extra=fragmentation_extra,
            # 组件细分
            param_attention_bytes=param_attention_bytes,
            param_dense_ffn_bytes=param_dense_ffn_bytes,
            param_moe_expert_bytes=param_moe_expert_bytes,
            param_router_bytes=param_router_bytes,
            param_embed_lm_head_bytes=param_embed_lm_head_bytes,
            param_norm_bytes=param_norm_bytes,
            param_mtp_bytes=param_mtp_bytes,
            param_engram_bytes=param_engram_bytes,
            activation_attention_bytes=activation_attention_bytes,
            activation_ffn_bytes=activation_ffn_bytes,
            # 透明度
            activation_per_layer_per_mb_bytes=act_per_layer_per_mb,
            inflight_microbatches=inflight,
            recompute_factor_used=recompute_factor,
            layers_per_stage=layers_per_stage,
            pp_send_bytes=pp_send_bytes,
            pp_recv_bytes=pp_recv_bytes,
            host_offload_bytes=host_offload_bytes,   # EEE-4 修
        )
