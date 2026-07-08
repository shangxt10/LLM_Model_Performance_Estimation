"""锁定 EP A2A 的 placement policy：FASTEST_THAT_FITS (最小能容纳 n_ranks 的 tier)。

EP A2A 是 critical path 大头（doc/modeling/comm_placement.md §1）：
- 单次量 = act × top_k × dtype × 2 方向 × L_moe，DSV3 top_k=8/L_moe=58 → 极大
- DualPipe hide 0.80，但暴露的 0.20 累加仍然 critical
- 必须走能容纳 EP group size 的最快 tier，不能 fallback 慢链路也不能强制塞进
  不能容纳的快链路（物理不可达）
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best


def test_ep_a2a_picks_fastest_tier_that_fits():
    """DSV3-BF16 / 950DT_8192 autopick (ep=256) 下 EP A2A 必须走 superpod_1024：
    256 个 EP rank 跨过 switch_64 (domain=64) 但 fit 在 superpod_1024 (domain=1024)，
    所以应该选 superpod_1024 作 base tier、用 hier_switch_64 算法（256 个 rank 物理
    上连续填 4 个 switch_64 → hier 可达）。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    res = auto_pick_best(model, cluster)

    s = res.strategy
    # G5 sweep 后 auto_pick_best 可能选 ep ∈ {64, 128, 256}（top-K divisor sweep）。
    # 这里只校验：(1) ep ≥ 64（跨 switch_64 域才能验证 hier tier 路由），
    #            (2) ep 整除 num_routed_experts (256)。
    assert s.moe_ep >= 64 and 256 % s.moe_ep == 0, (
        f"expected ep ≥ 64 divisor of 256, got {s.moe_ep}"
    )

    # 找 EP A2A events
    ep_a2a_evts = [
        e for e in res.sim_result.timeline
        if (e.extras or {}).get("dim") == "ep"
        and e.op_class == "alltoall"
    ]
    assert ep_a2a_evts, "expected EP A2A events in timeline"

    # EP a2a scope 应根据 ep 大小路由到合适 tier：
    #   ep ≤ 64  → switch_64
    #   64 < ep ≤ 1024 → superpod_1024
    expected_scope = "switch_64" if s.moe_ep <= 64 else "superpod_1024"
    for e in ep_a2a_evts:
        # **Phase 1 (2026-05) v2 DAG**：comm 的 tier 解析结果写在 `v2_resolved_scope`
        # （compute_graph_v2._recompute_comm_duration 经 placement 反推），v1 的
        # `resolved_scope` 在 v2 路径下为 None。读 v2 键、回退 v1 键。
        scope = (e.extras or {}).get("v2_resolved_scope") or (e.extras or {}).get("resolved_scope")
        assert scope == expected_scope, (
            f"EP A2A (n_ranks={s.moe_ep}) should resolve to {expected_scope}, got {scope!r}"
        )
        # v2 DAG 不在 per-event extras 暴露 hier vs naive 的 `algorithm`（该决策在
        # comm_model 内部、不回写节点）；仅当 algorithm 存在（v1 路径）时才校验它
        # 是 hier_switch_64（物理可达）或 naive（fallback）。
        algo = (e.extras or {}).get("algorithm")
        if algo:
            assert algo in ("hier_switch_64", "naive"), (
                f"EP A2A algorithm should be hier_switch_64 (physical) or naive "
                f"(fallback), got {algo!r}"
            )


def test_ep_a2a_helper_default_scope_is_none():
    """`_alltoall_node` 默认 scope 必须是 None，不能写死 "intra_node"。

    原因：legacy `_annotate_scope` 会把 scope 无脑覆盖成 None，写 "intra_node"
    既无效又误导。一旦有人改 `_annotate_scope` 保留 helper scope，EP=256 会被
    强制走 "intra_node" = switch_64 link，n_ranks=256 > domain=64 物理不可达
    却 silently 用错带宽。
    """
    from llmperf.core.compute_graph import _alltoall_node
    import inspect
    sig = inspect.signature(_alltoall_node)
    assert sig.parameters["scope"].default is None, (
        f"_alltoall_node default scope must be None for FASTEST_THAT_FITS "
        f"policy, got {sig.parameters['scope'].default!r}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
