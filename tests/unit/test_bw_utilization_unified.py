"""FF (2026-05) — 删除 comm_algo_efficiency + NVIDIA 显式 bw_utilization=0.85.

背景:
- 旧机制: simulator 用两层独立衰减算 comm dur:
  1. `bw_utilization` (per-tier): link 物理 overhead
  2. `comm_algo_efficiency` (cluster 顶层): NCCL/HCCL ring 算法 overhead
- 用户截图发现 single op bus 利用率 56% (= 0.7 × 0.8), 期望 70% (= bw_utilization)
- FF: 合并为单层 `bw_utilization` 一个参数

测试:
- ClusterConfig schema 不再含 comm_algo_efficiency 字段
- 4 个 NVIDIA cluster 有显式 topology_tiers 且 bw_utilization=0.85
- comm_model.estimate 不再 ÷ eff (= mock cluster 跑 dur 应 = β × bytes 不加额外 factor)
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, ClusterConfig


def test_cluster_schema_no_comm_algo_efficiency():
    """ClusterConfig 字段集合不包含 comm_algo_efficiency (FF 删除)."""
    field_names = set(ClusterConfig.model_fields.keys())
    assert "comm_algo_efficiency" not in field_names, (
        f"ClusterConfig 还有 comm_algo_efficiency 字段: {field_names}"
    )


def test_nvidia_clusters_have_explicit_tiers_with_085():
    """4 个 NVIDIA cluster 都有显式 topology_tiers + bw_utilization=0.85."""
    nvidia_clusters = [
        "NV_H800_IB_2048", "NV_H800_IB_8192", "NV_H200_IB_8192", "NV_B300_IB_8192",
    ]
    for name in nvidia_clusters:
        c = CLUSTER_REGISTRY[name]
        # 验证显式 tier (yaml 加了)
        assert c.topology_tiers is not None, (
            f"{name} 应有显式 topology_tiers (yaml FF 修)"
        )
        assert len(c.topology_tiers) >= 2, (
            f"{name} 应至少 2 tier (intra_node + inter_node)"
        )
        # 验证每个 tier bw_utilization=0.85
        for tier in c.topology_tiers:
            assert tier.bw_utilization == pytest.approx(0.85), (
                f"{name} tier {tier.name} bw_utilization={tier.bw_utilization} "
                f"应该 = 0.85 (FF 修)"
            )


def test_ascend_clusters_no_algo_efficiency_attribute():
    """Ascend cluster 不再有 comm_algo_efficiency 字段访问 (仅验公开 cluster)."""
    ascend_clusters = ["Ascend_950DT_8192", "Ascend_A3_8064"]
    for name in ascend_clusters:
        c = CLUSTER_REGISTRY[name]
        assert not hasattr(c, "comm_algo_efficiency") or not c.__pydantic_fields_set__.intersection({"comm_algo_efficiency"}), (
            f"{name} 不应再有 comm_algo_efficiency 字段"
        )


def test_comm_model_dur_no_eff_division():
    """comm_model.estimate 不再 / eff. 跑 mock cluster 让 dur 跟 nominal 一致.

    简化: 直接读 comm_model source, 确认没 'eff = getattr...' / 't = t / eff' 代码。
    """
    from llmperf.models import comm_model
    src = open(comm_model.__file__, encoding="utf-8").read()
    # FF 修后 t = t / eff 应该被删
    assert "t = t / eff" not in src, (
        "comm_model.py 还有 `t = t / eff` 应用点, FF 修应该删除"
    )
    # 不再 getattr comm_algo_efficiency
    assert 'getattr(self.cluster, "comm_algo_efficiency"' not in src, (
        "comm_model.py 还在读 comm_algo_efficiency, FF 修应该删"
    )


def test_inter_superpod_8192_bus_util_upper_bound_70pct():
    """Ascend_950DT_8192 inter_superpod_8192 tier single op bus 利用率上界
    现 = bw_utilization (=0.7), 不再 × 0.8 = 0.56 (FF 修去掉 algo_eff)."""
    c = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    tier = next(
        (t for t in c.tiers() if t.name == "inter_superpod_8192"),
        None,
    )
    assert tier is not None, "Ascend_950DT_8192 应有 inter_superpod_8192 tier"
    assert tier.bw_utilization == pytest.approx(0.7), (
        f"inter_superpod_8192 bw_utilization = {tier.bw_utilization}, 应 0.7"
    )
    # effective_bandwidth = nominal × bw_utilization (单一衰减层)
    assert tier.effective_bandwidth == pytest.approx(tier.bandwidth * 0.7)
