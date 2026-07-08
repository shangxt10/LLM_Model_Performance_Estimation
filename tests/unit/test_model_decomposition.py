"""模型分解 dashboard 页面的 unit tests。

核心不变式：Σ(各模块 MFU 贡献) == 全局 MFU（误差 < 1e-4pp）。
"""

from __future__ import annotations

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.dashboards.model_decomposition import (
    _aggregate,
    _classify_module,
    _classify_submodule,
    _strip_prefix,
)


def _peak_aggregate(cluster_name: str, dtype: str = "bf16") -> float:
    cluster = CLUSTER_REGISTRY[cluster_name]
    spec = cluster.nodes[0].gpu_specs
    if dtype == "fp8" and spec.fp8_tflops is not None:
        return spec.fp8_tflops * 1e12 * cluster.total_dies
    if dtype == "fp32":
        return spec.fp32_tflops * 1e12 * cluster.total_dies
    return spec.fp16_tflops * 1e12 * cluster.total_dies


def _run_and_check_sum(model_name: str, cluster_name: str, strategy: ParallelStrategy) -> None:
    """跑一次仿真，验证 Σ(各模块 MFU 贡献) == 全局 MFU。"""
    cfg = dict(model=model_name, cluster=cluster_name, strategy=strategy.model_dump())
    val, sim, m = run_simulation(cfg)
    model = MODEL_REGISTRY[model_name]
    modules = _aggregate(sim.timeline, model, strategy)
    peak_x_iter = _peak_aggregate(cluster_name, strategy.amp_dtype) * sim.iter_time

    sum_contrib = sum(
        mod.total_matmul_useful / peak_x_iter for mod in modules.values()
    )
    diff_pp = abs(sum_contrib - m.mfu) * 100
    assert diff_pp < 1e-4, (
        f"{model_name} × {cluster_name}: Σ module MFU = {sum_contrib*100:.4f}% "
        f"vs global MFU = {m.mfu*100:.4f}%, diff={diff_pp:.4f}pp > 1e-4"
    )


def test_dsv3_pp1_sum_matches_global_mfu() -> None:
    """DSV3 × 950DT 8192 pp=1 winner —— Σ 各模块 MFU 贡献 == 全局 MFU。"""
    strategy = ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, sp=1, ep=256,
        attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=2, recompute='sublayer', amp_dtype='bf16',
        pp_schedule='1f1b', num_microbatches=1, seq_len=4096, micro_batch=1,
    )
    _run_and_check_sum('DeepSeekV3-BF16', 'Ascend_950DT_8192', strategy)


def test_dsv3_pp8_sum_matches_global_mfu() -> None:
    """DSV3 × 950DT 8192 pp=8 auto_pick —— pp>1 schedule 下也能正确分桶。"""
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, sp=1, ep=256,
        attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=2, recompute='sublayer', amp_dtype='bf16',
        pp_schedule='dualpipe', num_microbatches=32, seq_len=4096, micro_batch=1,
    )
    _run_and_check_sum('DeepSeekV3-BF16', 'Ascend_950DT_8192', strategy)


def test_dsv4_flash_sum_matches_global_mfu() -> None:
    """DSV4-Flash（异质 layer）—— 用所有 layer 累加而不是 rep × N，确保正确。"""
    model = MODEL_REGISTRY['DeepSeekV4-Flash-BF16']
    cluster = CLUSTER_REGISTRY['Ascend_950DT_8192']
    auto = auto_pick(model, cluster)
    _run_and_check_sum('DeepSeekV4-Flash-BF16', 'Ascend_950DT_8192', auto.strategy)


def test_dsv4_pro_sum_matches_global_mfu() -> None:
    """DSV4-Pro（异质 layer，含 V4 compress ratios）—— 同上。"""
    model = MODEL_REGISTRY['DeepSeekV4-Pro-BF16']
    cluster = CLUSTER_REGISTRY['Ascend_950DT_8192']
    auto = auto_pick(model, cluster)
    _run_and_check_sum('DeepSeekV4-Pro-BF16', 'Ascend_950DT_8192', auto.strategy)


# ─── 辅助函数 unit tests ───


def test_strip_prefix_handles_mb_and_stage() -> None:
    """_strip_prefix 处理 simulator 加的 mb{N}/ 和 stage{S}/ 前缀。"""
    assert _strip_prefix("mb0/L3/mla_c_q_fwd") == "L3/mla_c_q_fwd"
    assert _strip_prefix("mb12/stage5/L20/moe_router_fwd") == "L20/moe_router_fwd"
    assert _strip_prefix("mb0/embedding") == "embedding"
    assert _strip_prefix("stage7/optimizer_step") == "optimizer_step"
    assert _strip_prefix("embedding") == "embedding"  # 无前缀也 OK


def test_classify_module_dsv3() -> None:
    """DSV3 layer 分类：layer 0-2 = dense, layer 3-60 = moe。"""
    model = MODEL_REGISTRY['DeepSeekV3-BF16']
    assert _classify_module("mb0/L0/mla_c_q_fwd", model) == ("dense_layer", 0)
    assert _classify_module("mb0/L2/ffn_gate_fwd", model) == ("dense_layer", 2)
    assert _classify_module("mb0/L3/moe_router_fwd", model) == ("moe_layer", 3)
    assert _classify_module("mb0/L60/mla_fa_core_bwd", model) == ("moe_layer", 60)
    assert _classify_module("mb0/embedding", model) == ("embedding", None)
    assert _classify_module("mb0/lm_head_fwd", model) == ("lm_head_mtp", None)
    assert _classify_module("mb0/mtp0_lm_head_fwd", model) == ("lm_head_mtp", None)
    assert _classify_module("stage7/optimizer_step", model) == ("optimizer", None)
    # pp>1 case: "mb{N}/stage{S}/L{layer}/...":
    assert _classify_module("mb5/stage2/L15/moe_routed_expert_gate_bwd_input", model) == ("moe_layer", 15)


def test_call_graph_dot_generation() -> None:
    """每个模块的 fwd / bwd DOT 都能成功生成（除 optimizer.bwd）。"""
    from llmperf.dashboards._model_diagrams import render_call_graph_dot

    cases = [
        ("embedding", "fwd"),
        ("embedding", "bwd"),
        ("dense_layer", "fwd"),
        ("dense_layer", "bwd"),
        ("moe_layer", "fwd"),
        ("moe_layer", "bwd"),
        ("lm_head_mtp", "fwd"),
        ("lm_head_mtp", "bwd"),
        ("optimizer", "fwd"),
    ]
    for module_key, direction in cases:
        dot = render_call_graph_dot(module_key, direction)
        assert dot is not None, f"{module_key}/{direction} should return DOT"
        assert dot.startswith("digraph "), f"{module_key}/{direction} not a digraph"
        assert dot.rstrip().endswith("}"), f"{module_key}/{direction} not closed"
        # 至少要有节点和边
        assert "->" in dot, f"{module_key}/{direction} has no edges"
        # 不该出现破坏 DOT 语法的字符（未转义的引号）
        # 简单 sanity：digraph 后面到 { 之间不能有奇怪字符
        header = dot.split("{", 1)[0]
        assert all(c.isalnum() or c in " _" for c in header.replace("digraph", "").strip()), (
            f"{module_key}/{direction} digraph name has bad chars: {header}"
        )


def test_optimizer_bwd_returns_none() -> None:
    """optimizer 没有反向传播，bwd 返回 None。"""
    from llmperf.dashboards._model_diagrams import render_call_graph_dot
    assert render_call_graph_dot("optimizer", "bwd") is None


def test_unknown_module_returns_none() -> None:
    """未知模块 / 方向返回 None。"""
    from llmperf.dashboards._model_diagrams import render_call_graph_dot
    assert render_call_graph_dot("nonexistent", "fwd") is None
    assert render_call_graph_dot("embedding", "invalid_direction") is None


def test_classify_submodule() -> None:
    """子模块分类（在某 layer 内部）。"""
    # MLA block
    assert _classify_submodule("mb0/L3/mla_c_q_fwd", "gemm", "compute") == "MLA block"
    assert _classify_submodule("mb0/L3/mla_fa_core_fwd", "mla_attn", "compute") == "MLA block"
    assert _classify_submodule("mb0/L3/rope_fwd", "rope", "compute") == "MLA block"
    # Residual + RMSNorm
    assert _classify_submodule("mb0/L3/rmsnorm1_fwd", "rmsnorm", "compute") == "Residual + RMSNorm"
    assert _classify_submodule("mb0/L3/residual_attn_fwd", "add", "compute") == "Residual + RMSNorm"
    # MoE FFN
    assert _classify_submodule("mb0/L3/moe_router_fwd", "moe_router", "compute") == "MoE FFN"
    assert _classify_submodule("mb0/L3/moe_routed_expert_gate_fwd", "gemm", "compute") == "MoE FFN"
    assert _classify_submodule("mb0/L3/moe_shared_down_fwd", "gemm", "compute") == "MoE FFN"
    assert _classify_submodule("mb0/L3/moe_combine_fwd", "moe_combine", "compute") == "MoE FFN"
    assert _classify_submodule("mb0/L3/routed_weight_scale_fwd", "mul", "compute") == "MoE FFN"
    # Dense FFN
    assert _classify_submodule("mb0/L0/ffn_gate_fwd", "gemm", "compute") == "Dense FFN"
    # Comm
    assert _classify_submodule("mb0/L0/attn_tp_allreduce", "allreduce", "comm") == "Comm (TP/EP collective)"
    assert _classify_submodule("mb0/L3/moe_a2a_fwd", "alltoall", "comm") == "Comm (TP/EP collective)"
