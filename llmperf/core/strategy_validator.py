"""Strategy legality + OOM checks.

Implements doc/modeling/parallel_strategy.md §4 thresholds + §2.1 TP cap rule.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.models.memory_model import MemoryBreakdown, MemoryModel  # noqa: F401


@dataclass
class StrategyValidationResult:
    legal: bool
    reasons: list[str]
    memory: MemoryBreakdown
    memory_status: str  # "safe" | "swap" | "oom"
    confidence: str

    def __bool__(self) -> bool:
        return self.legal


def _tp_cap(model: ModelConfig) -> int:
    if model.attn_type in ("mla", "mla_dsa"):
        return model.num_attention_heads
    return model.num_kv_heads or model.num_attention_heads


def _attn_tp_cap(model: ModelConfig) -> int:
    """Attention 自己的 TP 上限：MLA 切 num_heads，GQA/MHA 切 num_kv_heads."""
    return _tp_cap(model)


def _moe_tp_cap(model: ModelConfig) -> int:
    """MoE intra-expert TP 上限 = moe_intermediate_size."""
    return model.moe_intermediate_size or 1


def _dense_ffn_tp_cap(model: ModelConfig) -> int:
    """Dense FFN TP 上限 = ffn_hidden_size."""
    return model.ffn_hidden_size or 1


def validate_strategy(
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
) -> StrategyValidationResult:
    reasons: list[str] = []

    # Total dies match
    expected_dies = strategy.total_dies
    if expected_dies != cluster.total_dies:
        reasons.append(
            f"strategy total_dies={expected_dies} != cluster.total_dies={cluster.total_dies}"
        )

    # TP cap (global)
    cap = _tp_cap(model)
    if strategy.tp > cap:
        reasons.append(f"tp={strategy.tp} exceeds cap {cap}")

    # ── Per-component TP/EP caps and divisibility (model-aware) ──
    # Strategy 自己已校验 attn_tp/moe_tp/dense_ffn_tp 整除 global tp 等结构性
    # 约束；此处加 model-aware 上限和 hidden_size 整除性。
    if strategy.attn_tp > _attn_tp_cap(model):
        reasons.append(
            f"attn_tp={strategy.attn_tp} exceeds attn cap {_attn_tp_cap(model)}"
        )
    if model.is_moe and strategy.moe_tp > _moe_tp_cap(model):
        reasons.append(
            f"moe_tp={strategy.moe_tp} exceeds moe cap {_moe_tp_cap(model)}"
        )
    if model.is_moe and model.moe_intermediate_size and (
        model.moe_intermediate_size % strategy.moe_tp != 0
    ):
        reasons.append(
            f"moe_tp={strategy.moe_tp} does not divide moe_intermediate_size="
            f"{model.moe_intermediate_size}"
        )
    if model.ffn_hidden_size and strategy.dense_ffn_tp > _dense_ffn_tp_cap(model):
        reasons.append(
            f"dense_ffn_tp={strategy.dense_ffn_tp} exceeds cap "
            f"{_dense_ffn_tp_cap(model)}"
        )
    if model.ffn_hidden_size and (model.ffn_hidden_size % strategy.dense_ffn_tp != 0):
        reasons.append(
            f"dense_ffn_tp={strategy.dense_ffn_tp} does not divide "
            f"ffn_hidden_size={model.ffn_hidden_size}"
        )
    # NOTE: 没在这里强制 moe_ep 整除 num_routed_experts。一些实现允许 padding
    # 让 ranks 持不同 expert 数量（auto_pick 偶尔会挑出 ep=192/256 expert 这种）。
    # 我们容忍这种情况，但 auto_pick 后续应优化为只挑 num_routed_experts 的因子。

    # PP cap
    if strategy.pp > model.num_layers // 2:
        reasons.append(f"pp={strategy.pp} too large vs num_layers={model.num_layers}")

    # EP divides DP（保留原 ep 字段的检查；moe_ep 由 ParallelStrategy 自身校验）
    if strategy.ep is not None and strategy.attn_dp % strategy.ep != 0:
        reasons.append(f"ep={strategy.ep} does not divide attn_dp={strategy.attn_dp}")

    # MoE specific：现在 moe_ep 总有 ≥1 的整数（model_validator 填默认）
    if model.is_moe and strategy.moe_ep < 1:
        reasons.append("MoE model requires moe_ep >= 1")

    # Memory (HBM)
    mm = MemoryModel(cluster)
    mem = mm.estimate(model, strategy)
    cap_bytes = cluster.nodes[0].gpu_specs.memory_capacity
    if mem.total <= 0.85 * cap_bytes:
        memory_status = "safe"
    elif mem.total <= 0.95 * cap_bytes:
        memory_status = "swap"
    elif mem.total <= cap_bytes:
        memory_status = "swap"
    else:
        memory_status = "oom"
        reasons.append(
            f"OOM: {mem.total/1e9:.1f} GB > {cap_bytes/1e9:.1f} GB capacity"
        )

    # **EEE-4 修 (2026-05-28)** + **(2026-05-29) 字段移到 cluster**: Host 内存 OOM
    # 检测 (offload_activations=True 时)。 cluster.host_memory_per_gpu_bytes 是单
    # GPU 配比的 CPU pinned memory 上限 (集群级属性)。 offload 走的 activation
    # 累到 host 上, 超容量 → reject。
    host_offload = getattr(mem, "host_offload_bytes", 0.0)
    if host_offload > 0:
        host_cap = float(getattr(
            cluster, "host_memory_per_gpu_bytes", 192 * 1024**3,
        ))
        if host_offload > host_cap:
            if memory_status == "safe":
                memory_status = "host_oom"
            reasons.append(
                f"Host OOM (offload): {host_offload/1e9:.1f} GB > "
                f"{host_cap/1e9:.0f} GB host capacity per GPU"
            )

    # Confidence: lowest among model + cluster
    levels = ("low", "medium", "high")
    rank = {lvl: i for i, lvl in enumerate(levels)}
    min_conf = "high"
    for src in (model.confidence.values(), cluster.confidence.values()):
        for c in src:
            if rank[c] < rank[min_conf]:
                min_conf = c

    return StrategyValidationResult(
        legal=len(reasons) == 0,
        reasons=reasons,
        memory=mem,
        memory_status=memory_status,
        confidence=min_conf,
    )
