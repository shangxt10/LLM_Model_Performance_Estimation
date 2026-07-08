"""集群信息页面「模型容量分析」section 的 pure-logic 单元测试 (公开 cluster only)。

避免依赖 Streamlit runtime；只验证算法部分（5 个 helper）。

**LL 修 (2026-05)**: 涉及保密 cluster (yaml 在 `secret/` 内, 不入 git) 的测试
已经移到 `tests/unit/secret/test_cluster_info_capacity_internal.py`, 公开版只
保留 base / NVIDIA / Atlas A3 等公开 cluster 测试。
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.dashboards.cluster_info import (
    _capacity_upper_bound,
    _count_total_params_b,
    _max_model_scale_binary_search,
    _scaled_dsv3_like,
    _status_text,
)


# ─── A. 集群容量 headline ──────────────────────────────────────


def test_capacity_upper_bound_950dt_8192() -> None:
    """Ascend_950DT_8192: 96GB × 8192 = 786 TB 总 HBM；dense 上限数量级合理。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    b = _capacity_upper_bound(cluster)
    assert b["total_dies"] == 8192
    assert b["per_die_capacity_bytes"] == 96e9
    assert abs(b["total_hbm_bytes"] - 96e9 * 8192) < 1e6
    # dense 上限 = 786 TB × 0.85 / 18 bytes/param ≈ 37 T
    assert 30_000 < b["dense_upper_b_params"] < 45_000
    # MoE 总 = dense × 8
    assert abs(b["moe_total_upper_b_params"] - b["dense_upper_b_params"] * 8) < 1


def test_capacity_upper_bound_h800_smaller() -> None:
    """NV_H800_IB_2048 集群规模最小，上限也最小。"""
    b_h800 = _capacity_upper_bound(CLUSTER_REGISTRY["NV_H800_IB_2048"])
    b_950 = _capacity_upper_bound(CLUSTER_REGISTRY["Ascend_950DT_8192"])
    assert b_h800["total_dies"] < b_950["total_dies"]
    assert b_h800["dense_upper_b_params"] < b_950["dense_upper_b_params"]


# ─── _status_text helper ───────────────────────────────────────


def test_status_text_thresholds() -> None:
    cap = 100e9
    assert _status_text(80e9, cap) == "safe"      # 80% < 85% → safe
    assert _status_text(85e9, cap) == "safe"      # 85% ≤ → safe (boundary)
    assert _status_text(90e9, cap) == "swap"      # 86-100% → swap
    assert _status_text(100e9, cap) == "swap"     # 100% ≤ → swap (boundary)
    assert _status_text(120e9, cap) == "oom"      # > 100% → oom


# ─── G. 最大模型上限二分搜 ────────────────────────────────────


def test_scaled_dsv3_like_at_scale_1_matches_dsv3() -> None:
    """G helper: scale=1.0 应该差不多回到 DSV3 base 参数（rounding 容许）。"""
    scaled = _scaled_dsv3_like(1.0)
    base = MODEL_REGISTRY["DeepSeekV3-BF16"]
    assert abs(scaled.num_layers - base.num_layers) <= 2
    # hidden_size rounded to 128 multiple，base 7168 % 128 == 0 → 应精确匹配
    assert scaled.hidden_size == base.hidden_size
    assert scaled.num_routed_experts == base.num_routed_experts


def test_scaled_dsv3_like_monotone_in_scale() -> None:
    """G helper: scale 增大，params 必须随之增大。"""
    p_smaller = _count_total_params_b(_scaled_dsv3_like(0.5))
    p_base = _count_total_params_b(_scaled_dsv3_like(1.0))
    p_bigger = _count_total_params_b(_scaled_dsv3_like(4.0))
    assert p_smaller < p_base < p_bigger


def test_count_total_params_b_dsv3_in_range() -> None:
    """G helper: DSV3 (s=1.0) 算出来 total params 应在 DSV3 paper 报告的 671B 数量级。"""
    p = _count_total_params_b(MODEL_REGISTRY["DeepSeekV3-BF16"])
    # 应该在 200B-1T 之间（paper 报告 671B）；count 公式是简化版，允许 30% 误差
    assert 200 < p < 1500, f"DSV3 total params ≈ {p:.1f} B，应在 200-1500 B 范围"


def test_max_model_scale_h800_2048() -> None:
    """G: NV_H800_IB_2048 上限应该有限（中小集群），不应该 saturate。"""
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    res = _max_model_scale_binary_search(cluster, seq_len=4096)
    assert res["fit"], "H800_2048 应该至少能 fit 0.25× DSV3"
    # 单卡 80GB × 2048 dies = 164 TB → 大致能跑 5T-100T 模型范围
    assert 5 < res["max_total_b"] / 1000 < 200, (
        f"max_total_b={res['max_total_b']/1000:.1f}T，应在 5T-200T 范围"
    )


def test_max_model_scale_950dt_larger_than_h800() -> None:
    """G: Ascend_950DT_8192 比 NV_H800_IB_2048 大很多，上限也应该更大或同样 saturate。"""
    res_h800 = _max_model_scale_binary_search(CLUSTER_REGISTRY["NV_H800_IB_2048"], 4096)
    res_950 = _max_model_scale_binary_search(CLUSTER_REGISTRY["Ascend_950DT_8192"], 4096)
    assert res_950["max_total_b"] >= res_h800["max_total_b"]


def test_max_model_scale_tiny_cluster_returns_no_fit() -> None:
    """G: 极小的 cluster（如 H100_8GPU）可能装不下 0.25x DSV3。"""
    # H100_8GPU 是 fixture cluster，8 卡 80GB —— 太小放不下 DSV3-scale 0.25x
    if "H100_8GPU" not in CLUSTER_REGISTRY:
        pytest.skip("H100_8GPU not in registry")
    cluster = CLUSTER_REGISTRY["H100_8GPU"]
    res = _max_model_scale_binary_search(cluster, 4096)
    # 要么 fit=False，要么 scale 非常小
    if res["fit"]:
        assert res["max_scale"] < 1.0, (
            f"H100_8GPU 集群极小，scale 应 < 1.0，实际 {res['max_scale']}"
        )
