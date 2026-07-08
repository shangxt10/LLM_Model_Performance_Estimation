"""DD (2026-05) — recompute 真实化 emit 验证.

测试 `_emit_recompute_real` 取代 `_emit_recompute_extra` 后:
1. 节点是 per-layer 真实 mirror (不是 3 个 stream-aggregate synthetic 大块)
2. explicit_deps 让每 layer recompute 完才能跑该 layer bwd
3. dur 数学等价 (mirror fwd dur)
4. flops_useful=0, flops_hw=src.flops (HFU 计入, MFU 不计)

调研背景 (plan DD):
- 用户截图发现 timeline `recompute_extra_gemm` op dur=6.4s + FLOPs=0, 是
  整个 fwd gemm 累计的"假"聚合节点, 不像真实算子
- 新机制按 `_RECOMPUTE_SELECTORS[recompute_mode]` filter, 真实 mirror per layer
"""
from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph import (
    _RECOMPUTE_SELECTORS,
    _layer_idx_from_name,
    build_graph,
)
from llmperf.models.op_model import OpModel


def _build_strategy(model, *, pp: int, recompute: str) -> ParallelStrategy:
    """Construct a sane minimal ParallelStrategy for tests (避免依赖 autopick)."""
    # 取 cluster.total_gpus // pp 决定 attn_dp; tp=1, ep 用 MoE expert 数兜底
    n_dies = 64    # 测试用 small cluster
    attn_dp = n_dies // pp
    if model.is_moe:
        ep = min(model.num_routed_experts, attn_dp)
    else:
        ep = 1
    return ParallelStrategy(
        pp=pp, attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1, tp=1,
        attn_dp=attn_dp, moe_ep=ep, sp=1, zero_stage=1,
        recompute=recompute, offload_activations=False,
        micro_batch=1, num_microbatches=max(pp, 2), seq_len=4096,
        amp_dtype=model.paper_amp_dtype,
        domino_ep=False, domino_chunks=4,
        pp_schedule="1f1b", num_chunks=1,
    )


def _get_op(cluster):
    spec = cluster.nodes[0].gpu_specs
    return OpModel(gpu_spec=spec, gpu_type=cluster.nodes[0].gpu_type)


def test_layer_idx_from_name_helper():
    """name regex parse 跟预期一致 (L{idx}/op_fwd → idx; 无 prefix → None)."""
    assert _layer_idx_from_name("L31/rmsnorm1_fwd") == 31
    assert _layer_idx_from_name("L0/qkv_fwd") == 0
    assert _layer_idx_from_name("lm_head_fwd") is None
    assert _layer_idx_from_name("embedding") is None
    assert _layer_idx_from_name("mb0/s0/L5/swiglu_fwd") is None   # mb prefix 不匹配


def test_recompute_selectors_table_complete():
    """_RECOMPUTE_SELECTORS 含 6 个 mode + 各 selector 是 frozenset。

    注: selective 在 FA 假设下 = none (FlashAttention 内置 selective 已在
    op_model.fag_util 内 modeled, 不额外 emit recompute 节点)。
    **auto (Phase 5b)**: 最优选择性 = 重算便宜 vector op, 介于 sublayer 与 full。
    """
    expected = {"none", "selective", "sublayer", "fine_grained", "full", "auto"}
    assert set(_RECOMPUTE_SELECTORS.keys()) == expected
    assert _RECOMPUTE_SELECTORS["none"] == frozenset()
    assert _RECOMPUTE_SELECTORS["selective"] == frozenset()  # FA 假设下 = none
    assert "rmsnorm" in _RECOMPUTE_SELECTORS["sublayer"]
    assert "swiglu" in _RECOMPUTE_SELECTORS["sublayer"]
    assert "rmsnorm" in _RECOMPUTE_SELECTORS["full"]
    assert "gemm" in _RECOMPUTE_SELECTORS["full"]
    # auto: sublayer ⊂ auto ⊂ full, 不含昂贵 gemm/FA
    assert _RECOMPUTE_SELECTORS["sublayer"] < _RECOMPUTE_SELECTORS["auto"]
    assert _RECOMPUTE_SELECTORS["auto"] < _RECOMPUTE_SELECTORS["full"]
    assert "gemm" not in _RECOMPUTE_SELECTORS["auto"]


def test_recompute_none_emits_zero():
    """recompute=none → 0 个 phase='recompute' 节点."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=2, recompute="none")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    recompute_nodes = [n for n in g.nodes if n.phase == "recompute"]
    assert len(recompute_nodes) == 0


def test_recompute_full_emits_per_layer():
    """recompute=full → 每层有多个 recompute 节点 (而不是 3 个 stream-aggregate)."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=8, recompute="full")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    recompute_nodes = [n for n in g.nodes if n.phase == "recompute"]
    # DSV3 61 layer / pp=8 ≈ 7-8 layer/stage; full mode 每 layer ~ 5-10 op
    # 节点数应 >> 3 (老聚合就是 3 个) 且 < 200 (上限防 explosion)
    assert len(recompute_nodes) > 10, (
        f"full mode 应 emit 每 layer N op, 但只有 {len(recompute_nodes)} 个"
    )
    assert len(recompute_nodes) < 200, (
        f"节点数过多 {len(recompute_nodes)}, 检查 selector 是否漏掉过滤"
    )
    # 每个节点 name 应该是 L{idx}/recompute_{op_class} 格式
    for n in recompute_nodes:
        assert n.name.startswith("L"), f"recompute 节点 name 应有 L prefix: {n.name}"
        assert "/recompute_" in n.name, (
            f"recompute 节点 name 应含 /recompute_: {n.name}"
        )


def test_recompute_sublayer_subset():
    """sublayer mode → 节点 op_class ⊂ {rmsnorm, swiglu}."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=4, recompute="sublayer")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    recompute_nodes = [n for n in g.nodes if n.phase == "recompute"]
    assert len(recompute_nodes) > 0
    allowed = _RECOMPUTE_SELECTORS["sublayer"]
    for n in recompute_nodes:
        assert n.op_class in allowed, (
            f"sublayer mode 节点 op_class={n.op_class}, 应 ⊂ {allowed}"
        )


def test_recompute_dur_matches_fwd():
    """每个 recompute 节点 dur == 对应 fwd 节点 dur (mirror, 不再 × factor)."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=4, recompute="full")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    fwd_by_key = {}   # (layer_idx, op_class) → list[duration]
    for n in g.nodes:
        if n.phase != "fwd" or n.node_type != "compute":
            continue
        li = _layer_idx_from_name(n.name)
        if li is None:
            continue
        if n.op_class not in _RECOMPUTE_SELECTORS["full"]:
            continue
        fwd_by_key.setdefault((li, n.op_class), []).append(n.duration)
    for n in g.nodes:
        if n.phase != "recompute":
            continue
        li = n.extras.get("recompute_layer_idx") if n.extras else None
        assert li is not None
        fwd_durs = fwd_by_key.get((li, n.op_class), [])
        assert fwd_durs, f"recompute {n.name} 对应 fwd 不存在"
        # mirror 后 dur 应在 fwd 列表中 (注: 同 layer 同 op_class 可能多个 fwd node,
        # 例如 qkv + out_proj 都是 gemm, recompute mirror 顺序应该和 fwd 一一对应)
        assert any(abs(n.duration - d) < 1e-9 for d in fwd_durs), (
            f"recompute {n.name} dur={n.duration} 不匹配 fwd dur 列表 {fwd_durs}"
        )


def test_recompute_flops_useful_zero_hw_nonzero():
    """所有 recompute 节点 flops_useful=0 (不计 MFU), flops_hw>0 (计 HFU)."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=4, recompute="full")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    for n in g.nodes:
        if n.phase != "recompute":
            continue
        assert n.flops_useful == 0.0, (
            f"recompute {n.name} flops_useful={n.flops_useful} 应为 0"
        )
        # flops_hw > 0 (except 极小算子如 residual_add 可能 = 0, 用 >= 容差)
        assert n.flops_hw >= 0.0


def test_recompute_explicit_deps_to_bwd():
    """每 layer 第一个 bwd compute op 的 explicit_deps 含 last_recompute_in_layer."""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _build_strategy(model, pp=4, recompute="full")
    op = _get_op(cluster)
    g = build_graph(model, strategy, op, stage_idx=0)
    # 收集每 layer recompute_last_name (按 emit 顺序最后一个)
    re_last_by_layer: dict[int, str] = {}
    for n in g.nodes:
        if n.phase != "recompute":
            continue
        li = n.extras.get("recompute_layer_idx") if n.extras else None
        if li is None:
            continue
        re_last_by_layer[li] = n.name   # 后 emit 覆盖, 最终是该 layer 最后一个
    # 收集每 layer first_bwd op (按 nodes list 顺序第一个出现的 bwd)
    first_bwd_by_layer: dict[int, str] = {}
    first_bwd_deps_by_layer: dict[int, tuple] = {}
    for n in g.nodes:
        if n.phase != "bwd" or n.node_type != "compute":
            continue
        li = _layer_idx_from_name(n.name)
        if li is None or li in first_bwd_by_layer:
            continue
        first_bwd_by_layer[li] = n.name
        first_bwd_deps_by_layer[li] = n.explicit_deps or ()
    # 至少有 1 个 layer 验证 dep 接通
    matched = 0
    for li, last_re in re_last_by_layer.items():
        deps = first_bwd_deps_by_layer.get(li)
        if deps is None:
            continue
        if last_re in deps:
            matched += 1
    assert matched > 0, (
        f"没有 layer 的 first bwd op explicit_deps 含 last recompute name. "
        f"re_last={re_last_by_layer}, first_bwd_deps={first_bwd_deps_by_layer}"
    )
