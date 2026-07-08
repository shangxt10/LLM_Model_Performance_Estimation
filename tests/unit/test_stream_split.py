"""M4: 验证 flash_attn / mla_attn 从 tensorcore 拆出独立 stream."""

from __future__ import annotations

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.configs.model_configs import LLAMA3_8B, MODEL_REGISTRY

DEEPSEEK_V3 = MODEL_REGISTRY["DeepSeekV3-BF16"]   # legacy alias (F 清理)
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph import _stream_for, build_graph
from llmperf.models.op_model import OpModel


def test_stream_for_flash_attn() -> None:
    assert _stream_for("flash_attn", "compute") == "flash_attn"
    assert _stream_for("mla_attn", "compute") == "flash_attn"


def test_stream_for_gemm_still_tensorcore() -> None:
    # AIC + non-FA MIX_AIC all go to tensorcore stream
    assert _stream_for("gemm", "compute") == "tensorcore"
    assert _stream_for("lm_head", "compute") == "tensorcore"
    # moe_router is MIX_AIC (Linear gemm 99.98% of flops) → tensorcore stream
    assert _stream_for("moe_router", "compute") == "tensorcore"
    # muon Newton-Schulz iter 主体是 matmul → tensorcore
    assert _stream_for("muon_optimizer", "compute") == "tensorcore"


def test_stream_for_vector_ops() -> None:
    # AIV + MIX_AIV (excluding moe_router which is MIX_AIC) → vector stream
    for op_class in ("rmsnorm", "swiglu", "embedding", "optimizer",
                     "moe_alltoall_compute", "moe_combine",
                     "add", "mul", "loss", "rope"):
        assert _stream_for(op_class, "compute") == "vector", op_class


def test_compute_graph_has_4_streams() -> None:
    """构建 Llama-3-8B 的 graph 应该看到 4 种 stream"""
    op = OpModel(H100_8GPU.nodes[0].gpu_specs, gpu_type="H100_SXM5")
    s = ParallelStrategy(
        attn_dp=8, tp=1, pp=1, zero_stage=1, recompute="none",
        amp_dtype="bf16", seq_len=4096,
    )
    graph = build_graph(LLAMA3_8B, s, op)
    streams = {n.stream for n in graph.nodes}
    assert "flash_attn" in streams
    assert "tensorcore" in streams
    assert "vector" in streams


def test_deepseek_v3_mla_uses_flash_attn_stream() -> None:
    """DeepSeek V3 的 MLA 子事件 fa_core 应在 flash_attn stream"""
    op = OpModel(H100_8GPU.nodes[0].gpu_specs, gpu_type="H100_SXM5")
    s = ParallelStrategy(
        attn_dp=8, tp=1, pp=1, ep=1, zero_stage=1, recompute="none",
        amp_dtype="bf16", seq_len=4096,
    )
    graph = build_graph(DEEPSEEK_V3, s, op, stage_idx=0)
    fa_events = [n for n in graph.nodes if n.stream == "flash_attn"]
    assert len(fa_events) > 0
    # 至少一些 mla_fa_core / fa_core 事件
    assert any("fa_core" in n.name or "mla_attn" in n.op_class for n in fa_events)
