"""D16 (2026-05): `_compute_spanned_tiers` 单测 — hier/flat comm 跨多 tier 时
tier_bytes 多 key 填充逻辑。

修 timeline tier_link 内层 lane 全程 0% 的 bug (compute_graph_v2 只填 outermost
tier_bytes)。判定: rank_set 在 inner tier 上散布 ≥ 2 domain → 该 tier 填 bytes。
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.core.compute_graph_v2 import _compute_spanned_tiers
from llmperf.core.rank_placement import assign_placement, attach_resolver
from llmperf.configs.parallel_configs import ParallelStrategy


def _make_placement(cluster_name: str, **strategy_kwargs):
    """构造一个 RankPlacement (跟 simulator 用同 API)。"""
    cluster = CLUSTER_REGISTRY[cluster_name]
    # 简化: 跟 cluster.total_dies 一致的 attn_dp + tp=1 + pp=1
    strategy = ParallelStrategy(
        attn_dp=cluster.total_dies, tp=1, pp=1,
        moe_ep=1, moe_dp=cluster.total_dies,
        **strategy_kwargs,
    )
    placement = assign_placement(strategy, cluster)
    attach_resolver(placement, cluster)
    return placement, cluster


def test_flat_comm_intra_inner_tier_only_one_tier():
    """rank_set 全在一个 inner switch_64 domain 内 → 只返该 tier (无跨)。"""
    placement, cluster = _make_placement("Ascend_950DT_8192")
    # 8 个 rank, dies 0-7 全在 switch_64 domain 0 内
    rank_set = frozenset({0, 1, 2, 3, 4, 5, 6, 7})
    spanned = _compute_spanned_tiers(
        rank_set, placement, cluster,
        selected_tier_name="switch_64", disable_hier=False,
    )
    assert spanned == ["switch_64"]


def test_hier_comm_spans_inner_tier_when_rankset_scatter():
    """rank_set 散布多个 switch_64 domain → switch_64 tier 也填 bytes。

    场景: 1024 dies (整个 superpod), 散布 1024/64 = 16 个 switch_64 domain。
    spanned 应含 switch_64 (内层) + superpod_1024 (外层选定)。
    """
    placement, cluster = _make_placement("Ascend_950DT_8192")
    rank_set = frozenset(range(1024))  # 整个 superpod 1024 dies
    spanned = _compute_spanned_tiers(
        rank_set, placement, cluster,
        selected_tier_name="superpod_1024", disable_hier=False,
    )
    # 应含 switch_64 (1024 dies 散 16 个 switch_64 domain) + superpod_1024
    assert "switch_64" in spanned
    assert "superpod_1024" in spanned
    assert spanned == ["switch_64", "superpod_1024"]


def test_hier_comm_8192_spans_all_inner_tiers():
    """全集群 AR 8192 dies 跨 switch_64 / superpod_1024 / inter_superpod_8192。"""
    placement, cluster = _make_placement("Ascend_950DT_8192")
    rank_set = frozenset(range(8192))
    spanned = _compute_spanned_tiers(
        rank_set, placement, cluster,
        selected_tier_name="inter_superpod_8192", disable_hier=False,
    )
    assert spanned == ["switch_64", "superpod_1024", "inter_superpod_8192"]


def test_disable_hier_still_fills_spanned_inner_tiers():
    """**D16 关键**: disable_hier=True (flat ring algo) 也要填 spanned inner tier
    bytes。

    物理理由: ring 算法物理上仍经过 inner switch / rack 链路, inner tier 仍消耗
    带宽。 disable_hier 只是 algo 选择 (ring vs hier), 不是物理 link 使用判定。
    """
    placement, cluster = _make_placement("Ascend_950DT_8192")
    rank_set = frozenset(range(8192))
    spanned_hier = _compute_spanned_tiers(
        rank_set, placement, cluster,
        selected_tier_name="inter_superpod_8192", disable_hier=False,
    )
    spanned_flat = _compute_spanned_tiers(
        rank_set, placement, cluster,
        selected_tier_name="inter_superpod_8192", disable_hier=True,
    )
    # disable_hier=True 跟 False 结果应一致 (D16 修法: 始终填 spanned inner tier)
    assert spanned_flat == spanned_hier == [
        "switch_64", "superpod_1024", "inter_superpod_8192",
    ]


def test_empty_rank_set_returns_only_selected():
    """rank_set 空 → 只返 selected_tier (兜底)。"""
    placement, cluster = _make_placement("Ascend_950DT_8192")
    spanned = _compute_spanned_tiers(
        frozenset(), placement, cluster,
        selected_tier_name="inter_superpod_8192", disable_hier=False,
    )
    assert spanned == ["inter_superpod_8192"]


def test_n_comm_node_hbm_bytes_filled_2x_mem_bytes():
    """**N 修 (2026-05)**: `_infer_demand_and_primary` 对 comm 节点填
    `hbm_bytes = 2 × mem_bytes` (R+W 各 1×)。

    物理: NCCL/HCCL collective device buffer 在 HBM 上, send 读 + recv 写。
    修前 (bug): comm hbm_bytes = 0, simulator HBM fair share 完全跳过 comm
    抢 HBM, vector op 跟 comm 并发不抢 HBM, iter_time 偏乐观。
    """
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.compute_graph_v2 import build_v2_graph
    from llmperf.models.op_model import OpModel

    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    strategy = ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
        zero_stage=3, moe_ep=256,
        moe_dp=32, micro_batch=1, num_microbatches=1, seq_len=4096,
        attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1,
    )
    op = OpModel(
        cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type,
    )
    dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0)
    # 找一个 comm node (allreduce / alltoall / allgather), assert hbm_bytes
    # = 2 × mem_bytes
    comm_with_hbm = [
        n for nid, n in dag.nodes.items()
        if n.node_type == "comm" and n.mem_bytes > 0
    ]
    assert comm_with_hbm, "DSV3 × H800 应有非 0 mem_bytes 的 comm node"
    sample = comm_with_hbm[0]
    expected_hbm = 2.0 * sample.mem_bytes
    assert sample.work_demand.hbm_bytes == expected_hbm, (
        f"N regress: comm node {sample.node_id[-60:]} hbm_bytes "
        f"= {sample.work_demand.hbm_bytes:.3e}, 预期 2 × mem_bytes "
        f"= {expected_hbm:.3e}"
    )
