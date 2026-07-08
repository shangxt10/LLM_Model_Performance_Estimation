"""锁死 HSDP cross-group AR 不能被 comm_model 选成 hier_* 算法。

物理推导：HSDP cross-group AR 的 num_replicas 个 group leader 跨多个最外层
domain 分布（例如 950DT_8192 拓扑下 8 个 SuperPoD 各持 num_replicas/8 个
leader），任何 `hier_inner` 候选要求 `inner_size` 个连续 rank 在同一 inner tier
domain 内，这在 HSDP cross-group AR 的 rank set 上**物理不可达**。

详见 doc/modeling/comm_placement.md §2.2 + §3 (Phase 1).
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best
from llmperf.models.comm_model import CommModel


def test_hsdp_xgroup_ar_uses_ring_not_hier():
    """autopick DSV3-BF16 / 950DT_8192 下 HSDP cross-group AR 不能选 hier_*."""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    res = auto_pick_best(model, cluster)

    # winner 应该是 ZeRO-3 + HSDP
    assert res.strategy.zero_stage == 3
    assert res.strategy.hsdp_group_size is not None

    # 找 HSDP xgroup AR event
    xgroup_evts = [
        e for e in res.sim_result.timeline
        if e.extras and e.extras.get("hsdp_xgroup")
    ]
    assert len(xgroup_evts) >= 1, "expected at least one HSDP xgroup AR event"

    for e in xgroup_evts:
        # **Phase 1 (2026-05) v2 DAG**：v2 不在 per-event extras 暴露 `algorithm`
        # (=None)；它改用 `v2_disable_hier` 布尔直接禁掉 hier 候选来保证物理可达
        # （compute_graph_v2 经 placement.resolve_collective_tiers 反推 leaders 跨
        # 最外层 domain → needs_disable_hier=True）。所以 v2 下断言 v2_disable_hier=True
        # 即等价于"没走 hier"；v1 路径（algorithm 存在）仍校验算法名不是 hier_*。
        algo = e.extras.get("algorithm")
        if algo:
            assert not algo.startswith("hier_"), (
                f"HSDP xgroup AR uses hier algorithm {algo!r}, but its leaders "
                f"span multiple outermost domains — hier inner subgroup is "
                f"physically unreachable. Must use ring (or rhd/dbt/nvls) on "
                f"the outermost tier link instead."
            )
        else:
            assert e.extras.get("v2_disable_hier") is True, (
                f"HSDP xgroup AR (v2) must set v2_disable_hier=True — leaders span "
                f"multiple outermost domains, hier inner subgroup physically "
                f"unreachable. got v2_disable_hier={e.extras.get('v2_disable_hier')!r}"
            )
        # scope 必须是最外层 tier
        non_pkg = [t for t in cluster.tiers() if t.name != "intra_package"]
        outermost = non_pkg[-1].name
        resolved = e.extras.get("v2_resolved_scope") or e.extras.get("resolved_scope")
        assert resolved == outermost, (
            f"HSDP xgroup AR resolved_scope={resolved!r} "
            f"expected outermost tier {outermost!r}"
        )


def test_comm_model_disable_hier_skips_hier_candidates():
    """comm_model.estimate(disable_hier=True) 必须跳过所有 hier_* 候选。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cm = CommModel(cluster)

    # n_ranks=128, 21 GB AR — without disable_hier should pick hier_*
    est_with_hier = cm.estimate(
        "allreduce", n_ranks=128, bytes_per_rank=21e9,
        scope="inter_superpod_8192",
    )
    # With disable_hier=True should NOT use hier
    est_no_hier = cm.estimate(
        "allreduce", n_ranks=128, bytes_per_rank=21e9,
        scope="inter_superpod_8192", disable_hier=True,
    )
    assert not est_no_hier.algorithm.startswith("hier_"), (
        f"disable_hier=True should skip hier candidates, got {est_no_hier.algorithm!r}"
    )
    # And the no-hier duration should be >= the with-hier duration
    # (ring on outer is the fallback baseline; hier only enabled if faster)
    assert est_no_hier.duration >= est_with_hier.duration - 1e-9, (
        f"disable_hier should not be faster than with hier ({est_no_hier.duration*1000:.2f}ms "
        f"vs {est_with_hier.duration*1000:.2f}ms)"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
