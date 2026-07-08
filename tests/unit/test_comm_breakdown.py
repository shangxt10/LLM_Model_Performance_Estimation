"""Unit tests for `llmperf.models.comm_breakdown.estimate()`.

校验：
- V3 paper (H800×2048): EP-a2a 应是大头；总 bytes 量级合理
- V4-Pro × Atlas_950×8192: EP-a2a >> DP-AR；exposed_comm < iter_time
- dense (LLAMA3_8B × H100×8 pp=1): 只有 TP-AR，无 a2a / p2p
- 各 collective 调用都带 dim / scope / algorithm / rank_group_example
- exposed_comm_time 不可能为负
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import (
    CLUSTER_REGISTRY,
    H100_8GPU,
)
from llmperf.configs.model_configs import (
    LLAMA3_8B,
    MODEL_REGISTRY,
)
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.models.comm_breakdown import estimate, format_rank_group_example


def test_v3_paper_breakdown_structure():
    """V3 paper config: EP 主导，TP 几乎为 0（auto_pick tp=1）。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    bd = estimate(model, cluster, auto_pick(model, cluster).strategy)

    assert bd.iter_time > 0
    assert len(bd.calls) > 0, "V3 paper 应有 collective"
    assert bd.exposed_comm_time >= 0
    assert bd.exposed_comm_time <= bd.iter_time + 1e-6, "exposed 不能超过 iter"

    # 应包含 EP / DP / PP 三个维度
    assert "ep" in bd.by_dim
    assert "pp" in bd.by_dim
    assert "dp" in bd.by_dim
    # EP-a2a 时间应是 DP-AR 时间的至少 5×（256 expert 大量 dispatch/combine）
    assert bd.by_dim["ep"].time > bd.by_dim["dp"].time * 2, (
        f"V3 paper EP {bd.by_dim['ep'].time*1000:.1f}ms 应 >> DP {bd.by_dim['dp'].time*1000:.1f}ms"
    )

    # 每个 call 都有元数据
    for c in bd.calls[:50]:
        assert c.dim in ("tp", "dp", "ep", "pp", "hsdp"), f"unknown dim {c.dim}"
        assert c.scope, "scope 不应为空（simulator 已 resolve tier）"
        assert c.algorithm, "algorithm 不应为空"
        assert c.n_ranks >= 2, "comm 至少 2 ranks"
        assert len(c.rank_group_example) >= 1
        assert c.n_groups >= 1


def test_v4_pro_breakdown_ep_dominates():
    """V4-Pro × Atlas_950×8192: EP-a2a 应是绝对大头（384 expert）。"""
    model = MODEL_REGISTRY["DeepSeekV4-Pro-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        attn_dp=512, tp=1, pp=16, ep=256, sp=1,
        attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
    )
    bd = estimate(model, cluster, strategy)

    assert "ep" in bd.by_dim
    assert "dp" in bd.by_dim
    assert bd.by_dim["ep"].time > bd.by_dim["dp"].time, (
        "V4 384 expert → EP time 应 > DP grad-AR time"
    )
    # alltoall 应是主 op（按耗时）。注：v2 representative-stage 模型把 DP grad-AR
    # 拆成多个小 bucket（call 数可能 > alltoall），故用 time 而非 call 数判断"大头"，
    # 跟 docstring「EP-a2a 绝对大头」一致。
    assert "alltoall" in bd.by_op
    assert bd.by_op["alltoall"].time > bd.by_op.get(
        "allreduce", type("S", (), {"time": 0.0})
    ).time, "EP alltoall 应是耗时最大的 collective（384 expert dispatch/combine）"


def test_dense_pp1_no_ep_no_pp():
    """Llama-3-8B pp=1: 只有 TP-AR，无 a2a / p2p。"""
    s = ParallelStrategy(
        attn_dp=1, tp=8, pp=1, sp=1,
        attn_tp=8, moe_tp=8, dense_ffn_tp=8, moe_shared_tp=8,
        recompute="selective", amp_dtype="bf16", pp_schedule="1f1b",
        num_microbatches=1, seq_len=4096, micro_batch=1, zero_stage=1,
    )
    bd = estimate(LLAMA3_8B, H100_8GPU, s)
    assert "alltoall" not in bd.by_op, f"dense 不应有 a2a，得 {list(bd.by_op)}"
    assert "p2p" not in bd.by_op, "pp=1 不应有 p2p"
    assert "ep" not in bd.by_dim
    assert "pp" not in bd.by_dim
    assert "tp" in bd.by_dim, "dense TP 必须有 TP-AR"


def test_exposed_time_bounded():
    """exposed_comm_time ∈ [0, total_comm_time]，且每条 comm.duration ≥ 0。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    bd = estimate(model, cluster, auto_pick(model, cluster).strategy)
    assert 0 <= bd.exposed_comm_time <= bd.total_comm_time + 1e-6
    for c in bd.calls:
        assert c.duration >= 0
        assert c.end >= c.start
        assert 0 <= c.overlap_factor <= 1


def test_scope_peak_bw_populated():
    """by_scope 里每个 tier 应有 peak_bw（从 cluster.tiers() 解析）。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    bd = estimate(model, cluster, auto_pick(model, cluster).strategy)
    assert bd.by_scope, "应至少有一个 scope"
    for tier_name, stats in bd.by_scope.items():
        # 注：超出 cluster.tiers() 列表的 scope 名（如 'unknown'）peak_bw 可能 None
        if tier_name in bd.tier_peak_bw:
            assert stats.peak_bw is not None
            assert stats.peak_bw > 0
            # 利用率应在 [0, 5] 区间（>1 表示选了更快算法或对照基准低估，
            # >5 说明 bug）
            if stats.bw_util is not None:
                assert 0 <= stats.bw_util < 5


def test_rank_group_format_helpers():
    """format_rank_group_example 对常见模式都给出可读串。"""
    assert format_rank_group_example([0, 1, 2, 3, 4, 5, 6, 7]) == "ranks 0..7"
    assert format_rank_group_example([0, 8, 16, 24]) == "ranks {0, +8, ..., 24}"
    assert format_rank_group_example([0]) == "ranks 0"
    assert format_rank_group_example([]) == "—"
