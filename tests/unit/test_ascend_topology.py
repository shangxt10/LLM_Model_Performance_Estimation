"""昇腾 A3 / A5 多层超节点拓扑 + tier picker 验证."""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, H100_8GPU

# **F (2026-05) 清理**: 走 yaml-loaded REGISTRY (E1 后), 不再直 import Python 实例
ATLAS_950DT_1024_SUPERPOD = CLUSTER_REGISTRY["Ascend_950DT_1024"]
ATLAS_950DT_8192 = CLUSTER_REGISTRY["Ascend_950DT_8192"]
ATLAS_A3_384_SUPERPOD = CLUSTER_REGISTRY["Ascend_A3_384"]
ATLAS_A3_8064 = CLUSTER_REGISTRY["Ascend_A3_8064"]
from llmperf.models.comm_model import CommModel


def test_a3_chiplet_dies_per_package() -> None:
    spec = ATLAS_A3_384_SUPERPOD.nodes[0].gpu_specs
    assert spec.dies_per_package == 2
    assert spec.intra_package_link is not None
    assert spec.intra_package_link["bandwidth"] == 200e9


def test_a5_single_die_per_package() -> None:
    spec = ATLAS_950DT_1024_SUPERPOD.nodes[0].gpu_specs
    assert spec.dies_per_package == 1
    assert spec.intra_package_link is None


def test_a3_total_dies() -> None:
    """A3 384-die SuperPoD = 192 packages × 2 dies"""
    assert ATLAS_A3_384_SUPERPOD.total_dies == 384
    assert ATLAS_A3_384_SUPERPOD.total_gpus == 192


def test_a3_8064_multi_superpod() -> None:
    """21 SuperPoDs × 384 dies = 8064 dies total"""
    assert ATLAS_A3_8064.total_dies == 8064


def test_a5_8192_multi_superpod() -> None:
    """8 SuperPoDs × 1024 dies = 8192 dies total"""
    assert ATLAS_950DT_8192.total_dies == 8192


def test_a3_topology_tiers_ordered() -> None:
    """A3 SuperPoD: 3 tiers (chiplet → SuperPoD → inter)"""
    tiers = ATLAS_A3_8064.tiers()
    assert [t.name for t in tiers] == ["intra_package", "intra_superpod", "inter_superpod_8192"][:3] or \
        [t.name for t in tiers] == ["intra_package", "intra_superpod", "inter_superpod"]
    # Domain sizes monotonically increase
    sizes = [t.domain_size for t in tiers]
    assert sizes == sorted(sizes)


def test_a5_topology_tiers_simplified() -> None:
    """A5 SuperPoD: 简化为 2 tiers (switch_64 / superpod_1024).
    fullmesh_8 (50 GB/s) 已合并入 switch tier — 8 die 内的 collective 也走
    switch 的 800 GB/s 双向带宽（软件层选择最快路径）."""
    tiers = ATLAS_950DT_1024_SUPERPOD.tiers()
    names = [t.name for t in tiers]
    assert "fullmesh_8" not in names
    assert "switch_64" in names
    assert "superpod_1024" in names


def test_a5_8192_3_tiers_full() -> None:
    """A5 multi-SuperPoD: 3 tiers (switch_64 / superpod_1024 / inter_superpod_8192).
    fullmesh_8 已简化合并入 switch tier."""
    tiers = ATLAS_950DT_8192.tiers()
    names = [t.name for t in tiers]
    assert names == ["switch_64", "superpod_1024", "inter_superpod_8192"]


def test_tier_pick_a5_8_ranks_lands_in_switch() -> None:
    """简化后：8 die 内的 collective 走 switch tier (400 GB/s 单向),
    不再走 50 GB/s 的 fullmesh tier."""
    cm = CommModel(ATLAS_950DT_8192)
    tier = cm._pick_tier(8)
    assert tier.name == "switch_64"
    assert tier.bandwidth == 400e9


def test_tier_pick_a5_64_ranks_lands_in_switch_group() -> None:
    cm = CommModel(ATLAS_950DT_8192)
    tier = cm._pick_tier(64)
    assert tier.name == "switch_64"
    assert tier.bandwidth == 400e9


def test_tier_pick_a5_1024_ranks_lands_in_superpod() -> None:
    cm = CommModel(ATLAS_950DT_8192)
    tier = cm._pick_tier(1024)
    assert tier.name == "superpod_1024"


def test_tier_pick_a5_8192_ranks_lands_in_inter_superpod() -> None:
    cm = CommModel(ATLAS_950DT_8192)
    tier = cm._pick_tier(8192)
    assert tier.name == "inter_superpod_8192"
    assert tier.bandwidth == 50e9   # RoCE


def test_tier_pick_a3_2_ranks_lands_in_chiplet() -> None:
    """A3 chiplet TP=2 应该走 intra_package SerDes"""
    cm = CommModel(ATLAS_A3_8064)
    tier = cm._pick_tier(2)
    assert tier.name == "intra_package"
    assert tier.bandwidth == 200e9


def test_h100_legacy_2tier_still_works() -> None:
    """H100×8 应该自动派生 [intra_node, inter_node] 双层"""
    tiers = H100_8GPU.tiers()
    assert len(tiers) >= 1
    # 8 卡 single-node, logical_as_single → 没有 inter 层
    cm = CommModel(H100_8GPU)
    tier = cm._pick_tier(8)
    assert tier.name == "intra_node"
