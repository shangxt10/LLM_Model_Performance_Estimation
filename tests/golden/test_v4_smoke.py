"""DeepSeek-V4 (Flash + Pro) smoke test on 5 cluster presets.

确保 5 个 dashboard preset 都能 run_simulation + validate_strategy 不抛。
MFU 在 [10%, 70%] 区间（防止建模出现严重数字漂移）。

参考 plan: plans/pp-valiant-mango.md §验证
"""

from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.parallel_configs import ParallelStrategy


# (preset_name, model, cluster, dp_data, ep, tp, pp, mb, n_mb, zero, recompute)
V4_PRESETS = [
    ("V4-Flash × H800×2048",      "DeepSeekV4-Flash-BF16", "NV_H800_IB_2048",
     1, 256, 1, 8, 1, 16, 1, "sublayer"),
    ("V4-Pro × Atlas_950×8192",   "DeepSeekV4-Pro-BF16",   "Ascend_950DT_8192",
     2, 256, 1, 16, 1, 32, 1, "sublayer"),
    ("V4-Pro × H800×2048 (紧)",   "DeepSeekV4-Pro-BF16",   "NV_H800_IB_2048",
     1, 128, 1, 16, 1, 32, 1, "full"),
    ("V4-Pro × H800×8192",        "DeepSeekV4-Pro-BF16",   "NV_H800_IB_8192",
     2, 256, 1, 16, 1, 32, 1, "sublayer"),
    ("V4-Pro × A3×8064",          "DeepSeekV4-Pro-BF16",   "Ascend_A3_8064",
     3, 192, 1, 14, 1, 32, 1, "sublayer"),
]


@pytest.mark.parametrize(
    "preset_name, model, cluster, dp_data, ep, tp, pp, mb, n_mb, zero, recompute",
    V4_PRESETS,
    ids=[p[0] for p in V4_PRESETS],
)
def test_v4_preset_runs_end_to_end(
    preset_name, model, cluster, dp_data, ep, tp, pp, mb, n_mb, zero, recompute,
):
    """每个 V4 preset 都能跑通仿真，MFU 在 [10%, 70%] 区间。"""
    dp = dp_data * ep
    s = ParallelStrategy(
        attn_dp=dp, tp=tp, pp=pp, ep=ep, sp=1,
        attn_tp=1, moe_tp=1, moe_ep=ep, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=zero, recompute=recompute, amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=n_mb, seq_len=4096,
        micro_batch=mb,
    )
    cfg = {"model": model, "cluster": cluster, "strategy": s.model_dump()}
    val, result, metrics = run_simulation(cfg)
    assert val.legal, f"{preset_name}: validate_strategy fail — {val.reasons}"
    assert 0.10 <= metrics.mfu_bf16 <= 0.70, (
        f"{preset_name}: MFU {metrics.mfu_bf16*100:.2f}% 超合理范围 [10%, 70%]"
    )
    # V4 用 Muon hybrid → optim state 应该非常小 (≤ 5% of total)
    # 即 muon 路径在 memory_model 起作用
    optim_ratio = val.memory.optim_bytes / max(val.memory.total, 1)
    assert optim_ratio < 0.05, (
        f"{preset_name}: optim_bytes={val.memory.optim_bytes/1e9:.2f} GB "
        f"占总 {optim_ratio*100:.1f}% 应 < 5%（Muon hybrid 几乎无 optim state）"
    )


def test_v4_uses_csa_hca_attn():
    """V4 模型应该走 csa_hca attention 路径，不是 mla / mla_dsa。"""
    from llmperf.configs.model_configs import MODEL_REGISTRY

    # **F (2026-05) 清理**: 走 yaml-loaded REGISTRY, 不再直 import Python alias
    DEEPSEEK_V4_PRO = MODEL_REGISTRY["DeepSeekV4-Pro-BF16"]
    DEEPSEEK_V4_FLASH = MODEL_REGISTRY["DeepSeekV4-Flash-BF16"]
    assert DEEPSEEK_V4_PRO.attn_type == "csa_hca"
    assert DEEPSEEK_V4_FLASH.attn_type == "csa_hca"
    assert "DeepSeekV4-Pro-BF16" in MODEL_REGISTRY
    assert "DeepSeekV4-Flash-BF16" in MODEL_REGISTRY
    # V4-Pro 是 Pro 版（更大）
    assert DEEPSEEK_V4_PRO.num_routed_experts > DEEPSEEK_V4_FLASH.num_routed_experts
    assert DEEPSEEK_V4_PRO.num_layers > DEEPSEEK_V4_FLASH.num_layers
    assert DEEPSEEK_V4_PRO.hidden_size > DEEPSEEK_V4_FLASH.hidden_size


def test_v4_csa_hca_graph_builds():
    """V4 attn_type=csa_hca 走 _build_csa_hca_graph，graph 非空。"""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.compute_graph import build_graph
    from llmperf.models.op_model import OpModel

    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type="Ascend_950DT")
    s = ParallelStrategy(
        attn_dp=512, tp=1, pp=16, ep=256, sp=1,
        attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
    )
    graph = build_graph(MODEL_REGISTRY["DeepSeekV4-Pro-BF16"], s, op, stage_idx=4)
    assert len(graph.nodes) > 0
    # Should have CSA / HCA / mHC ops
    names = " ".join(n.name for n in graph.nodes)
    assert "csa_hca_c_q" in names or "csa_indexer" in names or "hca_dense_mqa" in names
    assert "mhc_sinkhorn" in names


def test_v4_muon_optimizer_zeroes_state():
    """V4 muon_hybrid → 大部分 param 的 optim state = 0 bytes.

    V3 paper config 同等 dp 下 optim state 应明显大于 V4。
    """
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.models.memory_model import MemoryModel

    s = ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, sp=1,
        attn_tp=1, moe_tp=1, moe_ep=64, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
    )
    mm = MemoryModel(CLUSTER_REGISTRY["NV_H800_IB_2048"])
    bd_v3 = mm.estimate(MODEL_REGISTRY["DeepSeekV3-BF16"], s)
    bd_v4 = mm.estimate(MODEL_REGISTRY["DeepSeekV4-Pro-BF16"], s)
    # V3 AdamW: optim state ≈ 8 bytes × param (然后被 ZeRO shard)。
    # V4 Muon hybrid: optim state ≈ 0 (除 embed/lm_head/norm 的少量)。
    # 至少 V4 的 optim_bytes 应明显小于 V3
    assert bd_v4.optim_bytes < bd_v3.optim_bytes * 0.5, (
        f"V4 optim={bd_v4.optim_bytes/1e9:.2f}GB 应远小于 V3 optim={bd_v3.optim_bytes/1e9:.2f}GB "
        f"（Muon hybrid 把大头 param 的 optim state 干到 0）"
    )


def test_v4_fp4_expert_storage_savings():
    """V4 expert_qat_dtype=fp4 让 expert 参数 bytes = 0.5/param (vs V3 FP8/BF16)。

    同 EP 配置下 V4 expert bytes 应是 V3 expert bytes 的 ~1/2 或更少。
    """
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.models.memory_model import MemoryModel

    s = ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, sp=1,
        attn_tp=1, moe_tp=1, moe_ep=64, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
    )
    mm = MemoryModel(CLUSTER_REGISTRY["NV_H800_IB_2048"])
    # 比较 V3-BF16（baseline）vs V4-Pro-Paper（开 FP4 QAT）：
    # -Paper variant 才有 expert_qat_dtype="fp4"，能真正显示 FP4 显存优势。
    # -BF16 variant 显式关 QAT (跟 amp_dtype="bf16" 一致)，所以 expert 也 BF16，
    # 跟 V3 一样 → 没有 FP4 优势，测试就失去意义。
    bd_v3 = mm.estimate(MODEL_REGISTRY["DeepSeekV3-BF16"], s)
    bd_v4 = mm.estimate(MODEL_REGISTRY["DeepSeekV4-Pro-Paper"], s)
    # V4-Pro 实际 expert 数 (384) 比 V3 (256) 多，所以直接除不准；改成"per-param byte"角度：
    # V3 expert: count × 2 bytes (bf16). V4 expert: count × 0.5 bytes (fp4)。
    # V4 expert param_bytes / V4 expert count vs V3 expert param_bytes / V3 expert count.
    # 用 BREAKDOWN.param_moe_expert_bytes 作 sanity check
    v3_per_param = bd_v3.param_moe_expert_bytes
    v4_per_param = bd_v4.param_moe_expert_bytes
    # V4-Pro expert 数 (384) 比 V3 (256) 多 50%、moe_intermediate_size 也大
    # (3072 vs 2048)，但 FP4 storage 让每 param 0.5 byte 而非 BF16 的 2 bytes。
    # 综合：V4 应 < V3 × 0.7 左右（设 0.75 留 buffer）。
    assert v4_per_param < v3_per_param * 0.75, (
        f"V4 expert bytes={v4_per_param/1e9:.2f}GB 应明显小于 V3={v3_per_param/1e9:.2f}GB "
        f"（FP4 QAT 让每 param 占 0.5 bytes 而非 V3 BF16 的 2 bytes）"
    )
