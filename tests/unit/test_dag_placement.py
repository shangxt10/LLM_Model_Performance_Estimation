"""Phase A 单元测试：DAG v2 rank placement 跟数据结构 schema。

涵盖：
1. `assign_placement` 跑通 DSV3 / Llama / 简单配置
2. `resolve_collective_tiers` 修掉 HSDP xgroup AR / PP P2P 跨 outer domain 的 bug
3. DagNode + Dag dataclass 完整性（entry/exit/validate）
4. invariant：`attn_dp = moe_dp × moe_ep`（doc/notice.md §1）

跟 v1 placement 行为对照：
- v1 HSDP xgroup AR 之前 scope=None → comm_model._pick_tier(n_ranks=128) 误选 superpod_1024
- v2 resolve_collective_tiers({die_0, die_64, die_128, ..., die_8064}) → 正确选 inter_superpod_8192 + disable_hier=True
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.dag_types import (
    Dag,
    DagNode,
    ResourceDemand,
    StreamId,
)
from llmperf.core.rank_placement import (
    assign_placement,
    attach_resolver,
    get_collective_rank_set,
    get_hsdp_leader_rank_set,
    get_pp_p2p_rank_set,
)


# ───────────────────────── Schema 健全性 ─────────────────────────


def test_dagnode_default_fields():
    """DagNode 必填字段 + 默认值合理。"""
    n = DagNode(
        node_id="mb0/L0/qkv_fwd",
        op_class="gemm",
        node_type="compute",
        phase="fwd",
        stream_kind="tensorcore",
        rank_set=frozenset({0}),
        mb_idx=0,
        layer_idx=0,
    )
    assert n.duration == 0.0
    assert n.deps == ()
    assert n.primary_resource == "cube"
    assert isinstance(n.work_demand, ResourceDemand)
    assert n.work_demand.cube_flops == 0.0
    assert n.work_demand.tier_bytes == {}


def test_resource_demand_partial():
    """ResourceDemand 任意子集字段可填。"""
    d = ResourceDemand(cube_flops=1e12, hbm_bytes=1e9)
    assert d.cube_flops == 1e12
    assert d.hbm_bytes == 1e9
    assert d.vector_flops == 0.0
    assert d.tier_bytes == {}


def test_stream_id_hashable():
    """StreamId 必须 hashable（作 dict key）。"""
    s1 = StreamId(rank=0, kind="tensorcore")
    s2 = StreamId(rank=0, kind="tensorcore")
    s3 = StreamId(rank=1, kind="tensorcore")
    assert s1 == s2
    assert hash(s1) == hash(s2)
    assert s1 != s3
    avail = {s1: 1.0, s3: 2.0}
    assert avail[s2] == 1.0


# ───────────────────────── Dag.validate ─────────────────────────


def _make_simple_dag() -> Dag:
    """3 节点线性 DAG：a → b → c。"""
    nodes = {
        "a": DagNode("a", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0),
        "b": DagNode("b", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0, deps=("a",)),
        "c": DagNode("c", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0, deps=("b",)),
    }
    return Dag(nodes=nodes, entry_ids=("a",), exit_ids=("c",))


def test_dag_validate_clean():
    dag = _make_simple_dag()
    errors = dag.validate()
    assert errors == [], f"unexpected errors: {errors}"


def test_dag_validate_unknown_dep():
    dag = _make_simple_dag()
    dag.nodes["b"] = DagNode(
        "b", "gemm", "compute", "fwd", "tensorcore",
        frozenset({0}), 0, deps=("nonexistent",),
    )
    errors = dag.validate()
    assert any("unknown dep" in e for e in errors)


def test_dag_validate_entry_mismatch():
    dag = _make_simple_dag()
    # 标错 entry_ids
    dag.entry_ids = ("b",)
    errors = dag.validate()
    assert any("entry_ids mismatch" in e for e in errors)


def test_dag_children_of():
    dag = _make_simple_dag()
    assert dag.children_of("a") == ["b"]
    assert dag.children_of("b") == ["c"]
    assert dag.children_of("c") == []


# ───────────────────────── assign_placement ─────────────────────────


def _dsv3_950dt_winner_strategy() -> ParallelStrategy:
    """DSV3-BF16 / 950DT_8192 autopick winner（前面已验证）。"""
    return ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
        zero_stage=3, recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1,
        hsdp_group_size=64,
    )


def _dsv3_paper_strategy() -> ParallelStrategy:
    """DSV3 paper H800×2048 配置（pp=16, attn_dp=128, ep=64, DualPipe）。"""
    return ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, sp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="fp8",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=64, moe_shared_tp=1, dense_ffn_tp=1,
    )


def test_assign_placement_dsv3_winner():
    """DSV3-BF16 / 950DT_8192 autopick winner placement 跑通。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    # 总 active rank = 8192 × 1 × 1 × 1 = 8192
    assert len(p.rank_to_die) == 8192
    assert len(p.rank_to_dims) == 8192
    # EP group 数 = attn_dp / moe_ep = 32
    ep_groups = sorted(set(d["ep_group"] for d in p.rank_to_dims.values()))
    assert ep_groups == list(range(32)), f"expected 32 EP groups, got {len(ep_groups)}"
    # 1 个 EP group 内有 moe_ep = 256 个 rank
    ep_group_0 = get_collective_rank_set(p, "ep_group", 0)
    assert len(ep_group_0) == 256
    # PP 只 1 个 stage
    assert len(get_collective_rank_set(p, "pp", 0)) == 8192


def test_assign_placement_dsv3_paper():
    """DSV3 paper config (pp=16 multi-superpod) placement 跑通。"""
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _dsv3_paper_strategy()
    p = assign_placement(strategy, cluster)
    assert len(p.rank_to_die) == 2048
    # 每 PP stage 持 attn_dp × tp × sp = 128 rank
    stage_0 = get_collective_rank_set(p, "pp", 0)
    assert len(stage_0) == 128
    # EP group 数 = attn_dp / moe_ep = 128/64 = 2，每 PP stage 内 2 个 EP group
    # 但 ep_group 是全局 dp_idx 算的，跨 pp 共享 → 仍 2 个 group


# ───────────────────────── resolve_collective_tiers ─────────────────────────


def test_resolve_tier_intra_switch():
    """rank_set 全在 1 个 switch_64 内 → tier=switch_64，无 hier 禁用。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    # rank 0..63 都在 switch_64 domain 0
    rank_set = frozenset(range(64))
    tier, disable_hier = p.resolve_collective_tiers(rank_set)
    assert tier == "switch_64"
    assert disable_hier is False


def test_resolve_tier_intra_superpod():
    """rank_set 跨 switch_64 但全在 1 个 SuperPoD → tier=superpod_1024。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    # rank 0..255（EP=256 group 0）跨 4 个 switch_64，但全在 SuperPoD 0
    rank_set = frozenset(range(256))
    tier, disable_hier = p.resolve_collective_tiers(rank_set)
    assert tier == "superpod_1024"
    assert disable_hier is False


def test_resolve_tier_hsdp_xgroup_cross_superpod():
    """HSDP xgroup AR 跨多 SuperPoD → tier=inter_superpod + disable_hier=True。

    这是 design `modeling_gaps_2026Q2.md` G3 + `comm_placement.md` G3 的核心修复。
    v1 之前 scope=None → comm_model._pick_tier(n_ranks=128) 误选 superpod_1024。
    v2 通过 rank_set 物理反推必须走 inter_superpod_8192。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()  # hsdp_group_size=64
    p = assign_placement(strategy, cluster)
    # HSDP leader rank_set：128 个 leader 散在 8 个 SuperPoD
    leader_set = get_hsdp_leader_rank_set(p, hsdp_group_size=64, attn_dp=8192)
    assert len(leader_set) == 128  # = 8192 / 64
    # 第 1 个 leader = 0；第 16 个 leader = 16 × 64 = 1024（已跨 SuperPoD 边界）
    assert min(leader_set) == 0
    assert max(leader_set) == 127 * 64  # = 8128

    tier, disable_hier = p.resolve_collective_tiers(leader_set)
    assert tier == "inter_superpod_8192", (
        f"HSDP xgroup AR 应该走 outermost tier，得到 {tier}（v1 bug 是 superpod_1024）"
    )
    assert disable_hier is True, (
        "HSDP leader 跨多 SuperPoD 物理不连续，必须 disable hier 候选"
    )


def test_resolve_tier_pp_p2p_cross_superpod():
    """PP P2P pp=8 on 950DT_8192 相邻 stage 跨 SuperPoD → tier=inter_superpod。

    v1 当前 scope=None + n_ranks=2 → 自动选 fastest tier (switch_64)，物理不对。
    v2 通过 rank_set 反推 stage 间距 = 1024 dies → 必走 inter_superpod。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    # pp=8, attn_dp=1024（每 stage 1024 rank = 1 个 SuperPoD）
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, ep=128, sp=1,
        zero_stage=2, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=128, moe_shared_tp=1, dense_ffn_tp=1,
    )
    p = assign_placement(strategy, cluster)
    # 取 stage_0 跟 stage_1 的 (dp=0, tp=0, sp=0) 那对 rank
    pp_pair = get_pp_p2p_rank_set(p, stage_a=0, stage_b=1)
    assert len(pp_pair) == 2
    # rank 0 (stage 0) 跟 rank 1024 (stage 1) —— 跨 SuperPoD 边界
    assert 0 in pp_pair
    assert 1024 in pp_pair

    tier, disable_hier = p.resolve_collective_tiers(pp_pair)
    # die_min=0, die_max=1024。1024 跨过 superpod_1024 domain 边界
    # → 必走 inter_superpod_8192
    assert tier == "inter_superpod_8192", (
        f"PP P2P 跨 SuperPoD 应走 inter_superpod，得到 {tier}（v1 bug 是 switch_64）"
    )


def test_resolve_tier_empty_rank_set():
    """空 rank_set fallback 到 outermost tier。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    tier, disable_hier = p.resolve_collective_tiers(frozenset())
    # 空集合 → outermost tier, no need to disable hier (反正没参与方)
    assert tier == "inter_superpod_8192"


def test_attach_resolver_idempotent():
    """attach_resolver 多次调可以 —— 同 cluster 再 attach 行为不变。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    tier1, _ = p.resolve_collective_tiers(frozenset(range(64)))
    attach_resolver(p, cluster)   # 再 attach 一次
    tier2, _ = p.resolve_collective_tiers(frozenset(range(64)))
    assert tier1 == tier2


# ───────────────────────── moe_dp × moe_ep == attn_dp invariant ─────────────────


def test_invariant_moe_dp_x_moe_ep():
    """ParallelStrategy 强制 moe_dp × moe_ep == attn_dp (doc/notice.md §1)。"""
    s = _dsv3_950dt_winner_strategy()
    assert s.moe_dp * s.moe_ep == s.attn_dp


# ───────────────────────── Misc ─────────────────────────


def test_collective_rank_set_keys_match():
    """dim_to_ranks 的所有 (dim, group_idx) 在 rank_to_dims 里都能反查到。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _dsv3_950dt_winner_strategy()
    p = assign_placement(strategy, cluster)
    for (dim, group_idx), ranks in p.dim_to_ranks.items():
        for r in ranks:
            assert p.rank_to_dims[r].get(dim) == group_idx, (
                f"rank {r} dim {dim} expected group {group_idx}, "
                f"got {p.rank_to_dims[r].get(dim)}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
