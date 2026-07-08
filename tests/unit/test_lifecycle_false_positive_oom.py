"""JJJ 端到端 (2026-05-28): DSV3-Paper × 小 HBM cluster lifecycle=True 不 OOM 验证。

之前 (JJJ 修前): DSV3-Paper × Ascend_950DT_8192 (96 GB HBM) pp=8 z=1 ep=256 sublayer
配 lifecycle=True + hbm_contention=True 跑 outer_schedule.simulate_v2_pipelined 触发
RuntimeError("Memory OOM deadlock: 4 ops can't fit (GPU used 96.0 GB, host 0.0 GB)") —
false-positive 因为 memory_model 算稳态 56 GB << 96 GB, 实际是 grad_act_ 错分累 89 GB。

修后 (JJJ): grad_act_* 重分类 ACTIVATION, FFF-A bwd free hook 自动清, peak GPU 降到
~40 GB << 96 GB, 端到端正常跑出 iter_time。
"""
from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.outer_schedule import simulate_v2_pipelined
from llmperf.core.simulator_dag import V2RunOptions


def test_dsv3_paper_atlas_950dt_pp8_z1_lifecycle_no_oom() -> None:
    """用户截图同 strategy: DSV3-Paper × Ascend_950DT_8192 pp=8 z=1 ep=256 sublayer。

    lifecycle=True + hbm_contention=True (= dashboard 默认 EEE-6b + B 二修) 不 raise
    RuntimeError; iter_time > 0; 物理上 96 GB HBM 应能 fit (memory_model 算 56 GB)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, sp=1, ep=256, attn_tp=1,
        moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=4,
        pp_schedule="dualpipe", num_chunks=1,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
        offload_activations=False,
        domino_ep=False, domino_chunks=1,
        micro_batch=1, num_microbatches=32, seq_len=4096,
    )
    opts = V2RunOptions(
        confidence="medium",
        enable_memory_lifecycle=True,
        enable_hbm_contention=True,
    )
    # 之前会 raise RuntimeError("Memory OOM deadlock"), 现在应跑通
    result = simulate_v2_pipelined(model, cluster, strategy, opts=opts)
    assert result.iter_time_p50 > 0, "iter_time 应为正"


def test_dsv3_paper_h800_pp8_z3_lifecycle_no_oom() -> None:
    """跨 cluster 验证: DSV3-Paper × NV_H800_IB_8192 pp=8 z=3 也跑通。

    H800 80 GB HBM cap, z=3 让 param 完全 shard。 lifecycle=True + contention=True
    应正常跑出 iter_time, 不触发 false-positive OOM。
    """
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, sp=1, ep=256, attn_tp=1,
        moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=4,
        pp_schedule="dualpipe", num_chunks=1,
        zero_stage=3, recompute="sublayer", amp_dtype="bf16",
        offload_activations=False,
        domino_ep=False, domino_chunks=1,
        micro_batch=1, num_microbatches=32, seq_len=4096,
    )
    opts = V2RunOptions(
        confidence="medium",
        enable_memory_lifecycle=True,
        enable_hbm_contention=True,
    )
    result = simulate_v2_pipelined(model, cluster, strategy, opts=opts)
    assert result.iter_time_p50 > 0, "iter_time 应为正"
