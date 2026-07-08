"""Phase F 单元测试：HBM contention fair share 物理正确性。

plan §8 Phase F 交付：vector + cube 同时 fire（都用 HBM）→ 各自 BW 减半 →
vector duration 从 nominal stretch 到 ~2× nominal。这是 v1 hide-ratio 模型完全
看不到的物理 gap。

测试分 3 组：
1. **ResourcePool / ResourceManager API** 健全性
2. **HBM contention** 实际 stretch 行为：单 user 不变 / N users stretch ≈ N×
3. **opts.enable_hbm_contention** 端到端路由（默认 off 保 Phase B 行为）
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.core.dag_types import (
    Dag,
    DagNode,
    ResourceDemand,
)
from llmperf.core.resource_pool import (
    FairShareMode,
    ResourceManager,
    ResourcePool,
)
from llmperf.core.simulator_dag import (
    V2RunOptions,
    run_dag,
    run_dag_with_contention,
    simulate_dag,
)


# ─────────────────────── ResourcePool / ResourceManager 健全性 ───


def test_pool_max_min_share_equal_distribution():
    """3 users 共享 1 个 pool，每人拿 1/3 cap。"""
    pool = ResourcePool(name="hbm", capacity=3000.0, level="per_rank")
    share = pool.fair_share({"a": 100, "b": 200, "c": 300}, mode=FairShareMode.MAX_MIN)
    assert share == {"a": 1000.0, "b": 1000.0, "c": 1000.0}


def test_pool_demand_proportional():
    """demand-proportional：3 users demand 1:2:3 → 分 1/6, 2/6, 3/6 cap。"""
    pool = ResourcePool(name="hbm", capacity=600.0, level="per_rank")
    share = pool.fair_share(
        {"a": 100, "b": 200, "c": 300},
        mode=FairShareMode.DEMAND_PROPORTIONAL,
    )
    assert share["a"] == pytest.approx(100.0)
    assert share["b"] == pytest.approx(200.0)
    assert share["c"] == pytest.approx(300.0)


def test_pool_zero_demand_skipped():
    """demand=0 的 user 不分 BW。"""
    pool = ResourcePool(name="hbm", capacity=1000.0, level="per_rank")
    share = pool.fair_share({"a": 100, "b": 0}, mode=FairShareMode.MAX_MIN)
    assert share == {"a": 1000.0}


def test_manager_from_cluster_includes_hbm_pcie_tier():
    """ResourceManager.from_cluster 自动建 HBM/PCIe/tier_link pools。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)
    assert "hbm" in rm.pools
    assert "pcie" in rm.pools
    assert rm.pools["hbm"].capacity == cluster.nodes[0].gpu_specs.memory_bandwidth
    # tier_link 至少 1 个外层 tier
    tier_keys = [k for k in rm.pools if k.startswith("tier_link:")]
    assert len(tier_keys) >= 1


def test_manager_activate_consume_deactivate():
    """ResourceManager 状态机正常 activate/consume/deactivate。"""
    rm = ResourceManager(pools={"hbm": ResourcePool("hbm", 1000, "per_rank")})
    rm.activate("a", {"hbm": 500})
    assert not rm.is_done("a")
    shares = rm.compute_shares()
    assert shares["a"]["hbm"] == 1000  # 单 user 拿全部
    rm.consume("a", "hbm", 500)
    assert rm.is_done("a")
    rm.deactivate("a")
    assert "a" not in rm.active


# ─────────────────────── 端到端 HBM contention ───────────────────────


def _node_hbm(
    nid: str,
    *,
    duration: float = 1.0,
    stream_kind: str = "vector",
    hbm_bytes: float = 1e9,
    deps: tuple = (),
    rank_set=None,
) -> DagNode:
    """工厂：带 HBM demand 的 vector node（同 rank=0 默认）。"""
    return DagNode(
        node_id=nid,
        op_class="swiglu",
        node_type="compute",
        phase="fwd",
        stream_kind=stream_kind,  # type: ignore[arg-type]
        rank_set=frozenset(rank_set) if rank_set else frozenset({0}),
        mb_idx=0,
        duration=duration,
        deps=deps,
        work_demand=ResourceDemand(hbm_bytes=hbm_bytes),
        primary_resource="hbm",
    )


def _build_dag(nodes: list[DagNode]) -> Dag:
    node_dict = {n.node_id: n for n in nodes}
    in_deg = {nid: 0 for nid in node_dict}
    out_deg = {nid: 0 for nid in node_dict}
    for nid, n in node_dict.items():
        for dep in n.deps:
            if dep in in_deg:
                in_deg[nid] += 1
                out_deg[dep] += 1
    entries = tuple(sorted(nid for nid, d in in_deg.items() if d == 0))
    exits = tuple(sorted(nid for nid, d in out_deg.items() if d == 0))
    return Dag(nodes=node_dict, entry_ids=entries, exit_ids=exits)


def test_single_hbm_user_no_stretch():
    """单 HBM user → duration = nominal（无 contention）。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([_node_hbm("a", duration=1.0, hbm_bytes=1e9)])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    assert result.iter_time == pytest.approx(1.0)
    entry = result.timeline[0]
    assert entry.extras["v2_hbm_stretch"] == pytest.approx(1.0)


def test_two_hbm_users_concurrent_stretch_2x():
    """2 个 user 同 deps 不同 stream(vector + tensorcore,rank 都用 HBM)→
    Phase F+ 时间步进精化:**两个 node 都 stretch=2.0**(不再依赖处理顺序)。

    旧 MVP「启动时算 stretch」给:第一个 stretch=1(启动时无并发),第二个 stretch=2
    (启动时含第一个) → iter=3.0(物理错,顺序依赖)。
    Phase F+ 时间步进:两 node 同时 activate,各拿 cap/2 → drain 2×nominal → 同时结束,
    iter=2.0,各 stretch=2.0(物理对)。

    **P 修 (2026-05)**: HBM 走 cap_by_demand=True 真 max-min, demand 必须达到
    cap (heavy demand) 才会触发 stretch — low-rate user 不抢资源 (修 "2 个
    200 GB/s comm + 4 TB/s HBM 不该 stretch" bug)。 mock 用 hbm_bytes = cap
    × dur 让 demand_rate = cap, 触发 cap/2 share = stretch 2.
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cap = cluster.nodes[0].gpu_specs.memory_bandwidth   # bytes/s, e.g. 1.6 TB/s
    # P 修: hbm_bytes = cap × dur 让 demand_rate = cap, heavy enough to trigger stretch
    heavy_bytes = cap * 1.0     # demand_rate = cap
    # vector 跟 tensorcore 在不同 stream,无 deps → 并发;都用 HBM
    dag = _build_dag([
        _node_hbm("vec", duration=1.0, stream_kind="vector",   hbm_bytes=heavy_bytes),
        _node_hbm("cube", duration=1.0, stream_kind="tensorcore", hbm_bytes=heavy_bytes),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 时间步进:两 node 真同时结束,各 stretch=2.0
    assert result.iter_time == pytest.approx(2.0, rel=1e-6)
    assert all(
        s == pytest.approx(2.0, rel=1e-6) for s in stretch.values()
    ), f"expected all stretch == 2.0, got {stretch}"


def test_three_hbm_users_stretch_3x():
    """3 个 vector node（同 rank 同 stream） sequence → 3 用户串行，无 contention
    （每个启动时其他都 done）→ 各自 stretch=1。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([
        _node_hbm("a", duration=1.0, hbm_bytes=1e9),
        _node_hbm("b", duration=1.0, hbm_bytes=1e9, deps=("a",)),
        _node_hbm("c", duration=1.0, hbm_bytes=1e9, deps=("b",)),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    # 串行 → iter ≈ 3.0，所有 stretch=1
    assert result.iter_time == pytest.approx(3.0)
    for e in result.timeline:
        assert e.extras["v2_hbm_stretch"] == pytest.approx(1.0)


def test_non_hbm_node_no_stretch():
    """没 HBM demand 的 node（comm only）→ stretch=1 即使别人在用 HBM。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([
        _node_hbm("vec", duration=2.0, hbm_bytes=1e9),
        # comm node 无 HBM demand
        DagNode(
            node_id="comm",
            op_class="allreduce", node_type="comm", phase="fwd",
            stream_kind="comm", rank_set=frozenset({0, 1}),
            mb_idx=0, duration=1.0,
            work_demand=ResourceDemand(),  # nic_bytes=0, hbm_bytes=0
        ),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    assert stretch["comm"] == pytest.approx(1.0)
    # vec 单独用 HBM → stretch=1
    assert stretch["vec"] == pytest.approx(1.0)


# ─────────────────────── opts 路由 + 默认行为 ───────────────────────


def test_simulate_dag_default_runs_phase_b_path():
    """opts 默认 enable_hbm_contention=False → 走 Phase B run_dag，无 stretch。"""
    dag = _build_dag([_node_hbm("a", duration=1.0)])
    result = simulate_dag(dag)
    # Phase B path → 没 v2_hbm_stretch extras
    assert "v2_hbm_stretch" not in result.timeline[0].extras


def test_simulate_dag_with_contention_requires_cluster():
    """enable_hbm_contention=True 但没传 cluster → ValueError。"""
    dag = _build_dag([_node_hbm("a", duration=1.0)])
    opts = V2RunOptions(enable_hbm_contention=True)
    with pytest.raises(ValueError, match="需要 cluster"):
        simulate_dag(dag, opts=opts)


def test_simulate_dag_with_contention_runs_phase_f_path():
    """传 cluster → 走 run_dag_with_contention，extras 含 v2_hbm_stretch。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([_node_hbm("a", duration=1.0)])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = simulate_dag(dag, opts=opts, cluster=cluster)
    assert "v2_hbm_stretch" in result.timeline[0].extras


def test_contention_breakdown_marker_present():
    """Phase F path 在 breakdown 写 v2_hbm_contention_enabled=1 让前端识别。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([_node_hbm("a", duration=1.0)])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    assert result.breakdown.get("v2_hbm_contention_enabled") == 1.0


def test_demand_proportional_mode():
    """opts.fair_share_mode='demand_prop' 走 demand-proportional 路径。

    **P 修 (2026-05)**: 单 user demand_prop: cap × demand / sum(demand) = cap × 1
    = cap (rate). drain = bytes_rem / share = bytes / cap = nominal_dur ✓。
    单 user case 不论 demand 大小都 satisfy own demand。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cap = cluster.nodes[0].gpu_specs.memory_bandwidth
    # P 修: hbm_bytes = cap × dur 让 (bytes, dur, cap) 三者一致, drain=dur 不论模式
    dag = _build_dag([_node_hbm("a", duration=1.0, hbm_bytes=cap * 1.0)])
    opts = V2RunOptions(enable_hbm_contention=True, fair_share_mode="demand_prop")
    result = run_dag_with_contention(dag, cluster, opts=opts)
    # 单 user 跟 max-min 同结果
    assert result.iter_time == pytest.approx(1.0)


# ─────────────────────── Stage 2:tier-link contention ───────────────


def _outer_tier_name(cluster) -> str:
    """取 cluster 最外层(非 intra_package)tier 名,用于构造 tier_bytes demand。"""
    tiers = [t for t in cluster.tiers() if t.name != "intra_package"]
    return tiers[-1].name


def _node_tier(
    nid: str,
    *,
    duration: float = 1.0,
    tier_name: str,
    tier_bytes: float = 1e9,
    rank_set=None,
    deps: tuple = (),
) -> DagNode:
    """工厂:带 tier_link demand 的 comm node(给 Stage 2 tier-link contention 测试用)。

    primary_resource 设 "tier",`_build_shared_demand` 看 tier_bytes 字段(非 hbm
    路径),让 node 进 tier_link pool fair share。
    """
    return DagNode(
        node_id=nid,
        op_class="allreduce",
        node_type="comm",
        phase="fwd",
        stream_kind="comm",
        rank_set=frozenset(rank_set) if rank_set else frozenset({0, 1}),
        mb_idx=0,
        duration=duration,
        deps=deps,
        work_demand=ResourceDemand(tier_bytes={tier_name: tier_bytes}),
        primary_resource="tier",
        # **D21 (2026-05)**: _build_shared_demand 现在只把 scope_tier 进 demand
        # (其它 spanned tier 改 util_extra), 测试 mock 必须显式 set scope 让
        # tier_bytes 进 demand path 跑 contention drain。
        extras={"v2_resolved_scope": tier_name},
    )


def test_manager_from_cluster_tier_pool_capacity_effective():
    """**D17 (2026-05)** outer tier_link pool capacity = per-link
    `effective_bandwidth` (不再 × domain_size / 2)。

    理由: 跟 op_utilization tooltip 的 `bus 利用率 = algo_bw / tier.effective_bandwidth`
    同口径。 aggregate (× domain_size / 2) 让 timeline util ≈ 0.04% 跟 tooltip
    77% 相差 1000×, 视觉无法看到任何带宽使用。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)
    tier_keys = [k for k in rm.pools if k.startswith("tier_link:")]
    assert len(tier_keys) >= 1
    # 取 outer tier 对账 capacity 口径
    outer_name = _outer_tier_name(cluster)
    pool_key = f"tier_link:{outer_name}"
    assert pool_key in rm.pools, (
        f"expected outer tier_link pool {pool_key!r} in pools "
        f"{sorted(rm.pools.keys())}"
    )
    outer_tier = next(t for t in cluster.tiers() if t.name == outer_name)
    # D17: per-link, 不再乘 domain_size / 2
    expected_cap = outer_tier.effective_bandwidth
    assert rm.pools[pool_key].capacity == pytest.approx(expected_cap, rel=1e-9)


def test_tier_link_contention_2_users_stretch_2x():
    """2 个 comm node 同占 outer tier_link pool 并发 → 各 stretch=2.0,iter=2×nominal
    (Stage 2 tier-link fair share 生效验证)。

    两 node 用**不同 rank_set**避开 simulator_dag comm stream per-rank mutex —
    它们在物理上同时跑(不同 NIC 端口?),只在 tier_link pool 上 fair share。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    outer_name = _outer_tier_name(cluster)
    dag = _build_dag([
        _node_tier("c1", duration=1.0, tier_name=outer_name,
                   tier_bytes=1e9, rank_set={0, 1}),
        _node_tier("c2", duration=1.0, tier_name=outer_name,
                   tier_bytes=1e9, rank_set={2, 3}),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    assert result.iter_time == pytest.approx(2.0, rel=1e-6)
    assert all(
        s == pytest.approx(2.0, rel=1e-6) for s in stretch.values()
    ), f"expected all stretch == 2.0 (tier-link fair share), got {stretch}"


def test_hbm_and_tier_link_independent():
    """HBM-bound node + tier_link-bound node 并发 → 各自独立 drain,不互相 stretch
    (不同 pool,fair share 各自分配 cap)。

    iter = max(nominal_a, nominal_b)。两者都 stretch=1.0(单 pool 单 user)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    outer_name = _outer_tier_name(cluster)
    dag = _build_dag([
        _node_hbm("a_hbm", duration=1.0, stream_kind="vector",
                  hbm_bytes=1e9, rank_set={0}),
        _node_tier("b_comm", duration=1.0, tier_name=outer_name,
                   tier_bytes=1e9, rank_set={1, 2}),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 不同 pool,各自单 user → 各 stretch=1.0
    assert all(
        s == pytest.approx(1.0, rel=1e-6) for s in stretch.values()
    ), f"expected all stretch == 1.0 (different pools), got {stretch}"
    # iter = max(nominal_a, nominal_b) = 1.0(并发完成)
    assert result.iter_time == pytest.approx(1.0, rel=1e-6)


# ─────────────────────── B 三修(2026-05): 多池 + cube/vector/fa + 全 tier_link ─


def test_manager_from_cluster_includes_compute_pools():
    """B 三修 A1: ResourceManager.from_cluster 加 cube/vector/fa 算力逻辑池。
    capacity = peak FLOPS/s (cube=fp16_tflops, vector=bf16_vector_tflops_effective,
    fa = cube × 0.5 warpgroup 近似)。仅供 record_utilization, 不参与 drain。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)
    spec = cluster.nodes[0].gpu_specs
    for k in ("cube", "vector", "fa"):
        assert k in rm.pools, (
            f"expected compute pool {k!r} in pools {sorted(rm.pools)}"
        )
    assert rm.pools["cube"].capacity == pytest.approx(spec.fp16_tflops * 1e12)
    assert rm.pools["vector"].capacity == pytest.approx(
        spec.bf16_vector_tflops_effective * 1e12,
    )
    assert rm.pools["fa"].capacity == pytest.approx(spec.fp16_tflops * 1e12 * 0.5)


def test_manager_from_cluster_includes_all_tier_links():
    """B 三修 A1: from_cluster 遍历全 tier(除 intra_package), 不止 outermost。
    Ascend_950DT_8192 应有 switch_64 / superpod_1024 / inter_superpod_8192 三个。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)
    tier_keys = sorted(k for k in rm.pools if k.startswith("tier_link:"))
    expected_tiers = [
        f"tier_link:{t.name}" for t in cluster.tiers()
        if t.name != "intra_package"
    ]
    assert sorted(tier_keys) == sorted(expected_tiers), (
        f"expected all non-intra-package tiers, got tier_keys={tier_keys} "
        f"expected={expected_tiers}"
    )
    # H800: 应有 intra_node + inter_node
    cluster_h800 = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    rm_h800 = ResourceManager.from_cluster(cluster_h800)
    h800_tier_keys = sorted(k for k in rm_h800.pools if k.startswith("tier_link:"))
    assert "tier_link:intra_node" in h800_tier_keys
    assert "tier_link:inter_node" in h800_tier_keys


def test_record_utilization_demand_proportional_cube_half_peak():
    """B 三修 A2: 单 user cube demand = peak × 0.5 → util_history 该 slice
    `util["cube"] == 0.5` (demand-proportional, 不是 binary 1.0)。

    HBM/PCIe 现有测试 binary 等同 (demand=nominal×cap 时 util 仍恒 1.0)。
    """
    cube_peak = 1000.0
    rm = ResourceManager(pools={
        "cube": ResourcePool("cube", capacity=cube_peak, level="per_rank"),
    })
    # 单 user demand = 500 = peak × 0.5
    rm.activate("op_a", {"cube": 500.0})
    rm.record_utilization(0.0, 1.0)
    assert len(rm.history) == 1
    _t0, _t1, util = rm.history[0]
    assert util["cube"] == pytest.approx(0.5), (
        f"expected cube util=0.5 (demand-proportional), got {util}"
    )


def test_record_utilization_clamps_to_one_over_demand():
    """B 三修 A2: 过载 (Σ demand > capacity) → util capped 1.0(不是 1.5)。"""
    rm = ResourceManager(pools={
        "hbm": ResourcePool("hbm", capacity=100.0, level="per_rank"),
    })
    rm.activate("a", {"hbm": 80.0})
    rm.activate("b", {"hbm": 80.0})
    rm.record_utilization(0.0, 1.0)
    _, _, util = rm.history[0]
    assert util["hbm"] == pytest.approx(1.0), (
        f"expected util capped at 1.0 (over-demand), got {util}"
    )


def _node_compute(
    nid: str,
    *,
    duration: float = 1.0,
    cube_flops: float = 0.0,
    vector_flops: float = 0.0,
    fa_flops: float = 0.0,
    stream_kind: str = "tensorcore",
    primary_resource: str = "cube",
    deps: tuple = (),
    rank_set=None,
) -> DagNode:
    """工厂: 带 cube/vector/fa 算力 demand 的 compute node(无 HBM)。

    primary 默认 "cube" → _build_shared_demand 不进 HBM/PCIe pool, 只进算力 pool。
    `_time_to_drain` skip 算力 key → drain 即时 done, 完成时间只受 t_excl_done。
    """
    return DagNode(
        node_id=nid,
        op_class="gemm",
        node_type="compute",
        phase="fwd",
        stream_kind=stream_kind,
        rank_set=frozenset(rank_set) if rank_set else frozenset({0}),
        mb_idx=0,
        duration=duration,
        deps=deps,
        work_demand=ResourceDemand(
            cube_flops=cube_flops,
            vector_flops=vector_flops,
            fa_flops=fa_flops,
        ),
        primary_resource=primary_resource,
    )


def test_cube_only_node_not_drained_by_compute_pool():
    """B 三修 A3: cube node 有 cube_flops>0 但 hbm_bytes=0 → 算力 pool 不参与
    `_time_to_drain` → 完成只受 t_excl_done 控制, iter = nominal duration。

    若不 skip cube key, drain 时间会被 demand=flops/dur ÷ share=cap 错误地 cap。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cube_peak = cluster.nodes[0].gpu_specs.fp16_tflops * 1e12
    # cube node: cube_flops=peak×nominal_dur → demand=peak (满 util) 但不参与 drain
    dag = _build_dag([
        _node_compute("g1", duration=1.0, cube_flops=cube_peak * 1.0,
                      stream_kind="tensorcore", primary_resource="cube"),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    # iter = nominal duration = 1.0 (drain skip 后只受 t_excl_done 制约)
    assert result.iter_time == pytest.approx(1.0), (
        f"cube node should complete at nominal dur, got {result.iter_time}"
    )
    stretch = result.timeline[0].extras["v2_hbm_stretch"]
    assert stretch == pytest.approx(1.0)


def test_cube_node_util_recorded_in_history():
    """B 三修 A3: cube node active 期间 util_history 应记 cube util > 0
    (demand=cube_flops/dur, util = demand/peak)。"""
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cube_peak = cluster.nodes[0].gpu_specs.fp16_tflops * 1e12
    # demand=cube_peak × 0.6 → util=0.6
    dag = _build_dag([
        _node_compute("g1", duration=1.0, cube_flops=cube_peak * 0.6),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    # util_history 至少一个 slice 含 cube util ≈ 0.6
    cube_utils = [
        u.get("cube", 0.0) for _, _, u in result.utilization_history
        if u.get("cube", 0.0) > 0.0
    ]
    assert cube_utils, (
        f"expected at least 1 slice with cube util>0, got "
        f"util_history={result.utilization_history}"
    )
    assert max(cube_utils) == pytest.approx(0.6, rel=1e-6), (
        f"expected cube util ≈ 0.6, got max={max(cube_utils)}"
    )


# ─────────────────────── B 三修微调: FA 拆分 + util_extra 旁路 ───────────


def test_fa_flops_split_to_cube_and_vector():
    """B 三修微调: FA op 的 fa_flops 按 87:13 拆给 cube + vector demand,
    fa pool 不再单独注入 → FA 算力 lane 自动消失。
    """
    from llmperf.core.simulator_dag import (
        _FA_CUBE_FRAC, _FA_VECTOR_FRAC, _build_shared_demand,
    )

    # 物理常数: FA tensor core (gemm) 87%, vector core (softmax) 13%
    assert _FA_CUBE_FRAC == pytest.approx(0.87)
    assert _FA_VECTOR_FRAC == pytest.approx(0.13)
    assert _FA_CUBE_FRAC + _FA_VECTOR_FRAC == pytest.approx(1.0)

    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)
    # mock FA node: 100 GFLOPS over 1ms
    fa_flops_total = 100e9
    fa_node = DagNode(
        node_id="fa1",
        op_class="flash_attn", node_type="compute", phase="fwd",
        stream_kind="flash_attn", rank_set=frozenset({0}),
        mb_idx=0, duration=1e-3,
        work_demand=ResourceDemand(fa_flops=fa_flops_total),
        primary_resource="fa",
    )
    demand, util_extra, _bytes_remaining = _build_shared_demand(fa_node, rm)
    # cube + vector demand 按 87:13 拆
    expected_cube = fa_flops_total * 0.87 / 1e-3
    expected_vector = fa_flops_total * 0.13 / 1e-3
    assert demand.get("cube", 0.0) == pytest.approx(expected_cube, rel=1e-6)
    assert demand.get("vector", 0.0) == pytest.approx(expected_vector, rel=1e-6)
    # fa pool 不再被注入
    assert "fa" not in demand


def test_util_extra_hbm_covers_compute_bound_op():
    """B 三修微调: compute-bound op(primary=cube/fa)的 hbm_bytes 通过 util_extra
    旁路计入 HBM utilization, 让 dashboard HBM lane 反映 cube/FA 的 HBM 读写
    (而不是永远 0%)。
    """
    from llmperf.core.simulator_dag import _build_shared_demand

    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)

    # cube-bound op: hbm_bytes 真实读 100 MB / 1ms = 100 GB/s
    cube_op = DagNode(
        node_id="g1",
        op_class="gemm", node_type="compute", phase="fwd",
        stream_kind="tensorcore", rank_set=frozenset({0}),
        mb_idx=0, duration=1e-3,
        work_demand=ResourceDemand(cube_flops=1e12, hbm_bytes=100e6),
        primary_resource="cube",
    )
    demand, util_extra, _bytes_remaining = _build_shared_demand(cube_op, rm)
    # cube demand 进 主 demand(util-only pool, 不参与 drain)
    assert "cube" in demand
    # hbm 进 util_extra (旁路), 不进主 demand
    assert "hbm" not in demand
    # **D14**: util_extra hbm = max(R,W)/dur, fallback hbm_bytes/2 当 R/W 没拆分
    # → 100e6 / 2 / 1e-3 = 5e10 bytes/sec (= 50 GB/s, MBU 口径)
    assert util_extra.get("hbm", 0.0) == pytest.approx(100e6 / 2.0 / 1e-3, rel=1e-6)


def test_util_extra_hbm_populated_for_memory_bound_too():
    """**D14 修(2026-05)**: memory-bound op (primary=hbm/vector) 也要走 util_extra,
    让 record_utilization 拿到 rate-units throughput 算正确 util。

    旧设计(B 三修): 只非 memory-bound op 进 util_extra, memory-bound 走 demand
    路径 — 但 demand[hbm]=`dur×cap` 是 bytes-volume 单位, record_utilization 当
    rate 求和导致 util = `dur ≈ 0` (vector op MBU 50% 但 timeline HBM lane 0% bug)。

    现在: util_extra 始终注入 rate-units(`max(R,W) / dur`), record_utilization 对
    drain-volume pool 改为只 sum util_extra 不 sum demand。 物理对应: drain demand
    管 fair share 时长, util_extra 管 dashboard 显示, 两条路径单位正确不互相干扰。
    """
    from llmperf.core.simulator_dag import _build_shared_demand

    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    rm = ResourceManager.from_cluster(cluster)

    mem_op = DagNode(
        node_id="m1",
        op_class="rmsnorm", node_type="compute", phase="fwd",
        stream_kind="vector", rank_set=frozenset({0}),
        mb_idx=0, duration=1e-3,
        work_demand=ResourceDemand(vector_flops=1e9, hbm_bytes=100e6),
        primary_resource="hbm",
    )
    demand, util_extra, _bytes_remaining = _build_shared_demand(mem_op, rm)
    # memory-bound: hbm 进 主 demand(走 fair share + drain), 不变
    assert "hbm" in demand
    # **D14**: util_extra 也含 hbm = max(R,W)/dur, 用于 record_utilization
    # 这里 work_demand 无 mem_read/write 拆分 → fallback hbm_bytes/2 = 50e6
    # util_extra = 50e6 / 1e-3 = 5e10 bytes/sec
    assert util_extra.get("hbm", 0.0) == pytest.approx(100e6 / 2.0 / 1e-3, rel=1e-6)


def test_record_utilization_with_util_extra_bypass():
    """B 三修微调: ResourceManager.record_utilization 综合 active demand +
    util_extra demand 算 hbm utilization。

    场景: 1 个 cube-bound op active(无 main demand on hbm) +
          util_extra["hbm"] = peak × 0.4 → util_history 该 slice hbm = 0.40
    """
    hbm_peak = 1000.0
    rm = ResourceManager(
        pools={"hbm": ResourcePool("hbm", capacity=hbm_peak, level="per_rank")},
    )
    rm.activate("op_a", {})  # 无主 demand
    rm.set_util_extra("op_a", {"hbm": 400.0})  # 40% peak bypass
    rm.record_utilization(0.0, 1.0)
    _, _, util = rm.history[0]
    assert util["hbm"] == pytest.approx(0.4, rel=1e-6)
    # deactivate 应同时清 active 和 util_extra
    rm.deactivate("op_a")
    assert "op_a" not in rm.active
    assert "op_a" not in rm.util_extra


def test_d21_different_scope_tiers_no_cross_interference():
    """**D21 (2026-05)** 不同 scope tier 的 comm ops 互不干扰。

    场景: op A 跑在 inter_superpod_8192 (scope=outermost), op B 跑在
    switch_64 (scope=innermost), 同时 fire 不同 rank_set。 D21 修法:
    只 scope tier 进 demand, 所以 A 占 inter_superpod pool, B 占 switch_64
    pool, **不互相 stretch** — 物理上独立硬件。

    旧 (D16) 行为: 两个 op 都是 hier 会填多个 tier_bytes → 共享
    inter_superpod 或 switch_64 pool → 拖累对方。 D21 后断开。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([
        _node_tier("a_outer", duration=1.0, tier_name="inter_superpod_8192",
                   tier_bytes=1e9, rank_set={0, 1024}),
        _node_tier("b_inner", duration=1.0, tier_name="switch_64",
                   tier_bytes=1e9, rank_set={4096, 4097}),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras.get("v2_hbm_stretch", 1.0) for e in result.timeline}
    # 两 ops 不同 scope tier → 各自占自己的 pool, 不互相 stretch
    assert stretch["a_outer"] == pytest.approx(1.0, rel=1e-6), (
        f"D21: outer scope op 不该被 inner contention 拖累, got {stretch['a_outer']}"
    )
    assert stretch["b_inner"] == pytest.approx(1.0, rel=1e-6), (
        f"D21: inner scope op 不该被 outer contention 拖累, got {stretch['b_inner']}"
    )
    # iter 应 == 1.0 (两 op 同时跑各自 1.0s)
    assert result.iter_time == pytest.approx(1.0, rel=1e-6)


def test_d21_same_scope_tier_still_contends():
    """**D21 (2026-05)** 同 scope tier 的 comm ops 仍然 contention drain — D21
    只是断开跨 tier 干扰, 同 tier 内 fair share 不变。

    跟 test_tier_link_contention_2_users_stretch_2x 同语义, D21 后仍要 pass。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    dag = _build_dag([
        _node_tier("c1", duration=1.0, tier_name="inter_superpod_8192",
                   tier_bytes=1e9, rank_set={0, 1024}),
        _node_tier("c2", duration=1.0, tier_name="inter_superpod_8192",
                   tier_bytes=1e9, rank_set={2048, 3072}),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 同 scope inter_superpod_8192 pool 上 2 user → 各 stretch=2.0
    assert all(s == pytest.approx(2.0, rel=1e-6) for s in stretch.values())


def test_record_utilization_main_plus_extra_summed():
    """active demand + util_extra 加起来一起算 utilization(N memory-bound +
    M compute-bound 时也对)。"""
    hbm_peak = 1000.0
    rm = ResourceManager(
        pools={"hbm": ResourcePool("hbm", capacity=hbm_peak, level="per_rank")},
    )
    # memory-bound op: 主 demand 占 600
    rm.activate("mem", {"hbm": 600.0})
    # compute-bound op: util_extra 旁路占 300
    rm.activate("compute", {})
    rm.set_util_extra("compute", {"hbm": 300.0})
    rm.record_utilization(0.0, 1.0)
    _, _, util = rm.history[0]
    # 总 demand = 600 + 300 = 900, util = 0.9
    assert util["hbm"] == pytest.approx(0.9, rel=1e-6)


# ─────────────────────── N (2026-05): comm 对 HBM 带宽抢占 ───────────────


def _node_comm_with_hbm(
    nid: str,
    *,
    duration: float = 1.0,
    tier_name: str,
    tier_bytes: float = 1e9,
    hbm_bytes: float = 2e9,
    rank_set=None,
    deps: tuple = (),
) -> DagNode:
    """**N 修 (2026-05)**: comm node 同时填 tier_bytes + hbm_bytes,
    模拟 NCCL/HCCL collective device buffer 在 HBM 上 (send 读 + recv 写)。
    primary='tier' (跟现有 comm node 一致), N 修后 _build_shared_demand
    放宽 primary check 让此类 node 进 HBM fair share。
    """
    return DagNode(
        node_id=nid,
        op_class="allreduce",
        node_type="comm",
        phase="fwd",
        stream_kind="comm",
        rank_set=frozenset(rank_set) if rank_set else frozenset({0, 1}),
        mb_idx=0,
        duration=duration,
        deps=deps,
        work_demand=ResourceDemand(
            tier_bytes={tier_name: tier_bytes},
            hbm_bytes=hbm_bytes,
        ),
        primary_resource="tier",
        extras={"v2_resolved_scope": tier_name},
    )


def test_comm_hbm_drain_single_user():
    """**N regression**: 单 comm node (hbm_bytes>0, primary='tier') →
    HBM fair share 单 user 不 stretch, iter=nominal_dur。

    修前 (bug): comm primary='tier' 被 `_build_shared_demand` line 504
    `primary in ("hbm", "vector")` 筛选, comm 不进 HBM drain → stretch=1
    (但仅因为 comm HBM 完全未建模, 不是 fair share 算法对)。
    修后: comm 进 HBM drain, 单 user 无抢资源, 仍 stretch=1 (但路径走通)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    outer_name = _outer_tier_name(cluster)
    dag = _build_dag([
        _node_comm_with_hbm(
            "c1", duration=1.0, tier_name=outer_name,
            tier_bytes=1e9, hbm_bytes=2e9,
        ),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    assert result.iter_time == pytest.approx(1.0)
    stretch = result.timeline[0].extras["v2_hbm_stretch"]
    assert stretch == pytest.approx(1.0)


def test_comm_vector_hbm_contention():
    """**N regression**: 1 vector node (hbm_bytes) + 1 comm node (hbm_bytes,
    tier 不同避免 stream mutex) → HBM fair share 各 stretch≈2, iter≈2×nominal.

    修前 (bug): comm 不进 HBM, vector 独占 HBM 不 stretch, iter=nominal。
    修后: comm + vector 都进 HBM fair share, 各拿 cap/2, drain 时长 2×nominal。

    **P 修 (2026-05)**: HBM 走 cap_by_demand=True 真 max-min, demand_rate 必须
    达到 cap 才会触发 stretch — low-rate user 不抢资源 (修 Check 2 bug)。
    mock 用 heavy hbm_bytes = cap × dur 让 demand_rate = cap, 触发 stretch。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    outer_name = _outer_tier_name(cluster)
    cap = cluster.nodes[0].gpu_specs.memory_bandwidth
    # P 修: heavy demand 让 demand_rate = cap, 2 user 强 stretch
    heavy_bytes = cap * 1.0
    # vector 用 rank 0, comm 用 rank 1+2 (避开 vector 的 cube/vector stream mutex
    # 跟 comm 的 comm stream mutex 各占自己 rank stream)
    dag = _build_dag([
        _node_hbm("v0", duration=1.0, stream_kind="vector",
                  hbm_bytes=heavy_bytes, rank_set={0}),
        _node_comm_with_hbm(
            "c0", duration=1.0, tier_name=outer_name,
            tier_bytes=1e6,    # 小 tier_bytes 让 tier_link 不成 bottleneck
            hbm_bytes=heavy_bytes, rank_set={1, 2},
        ),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 两 node 同时 activate, 各拿 HBM cap/2 → drain 2× nominal
    assert result.iter_time == pytest.approx(2.0, rel=1e-6)
    assert stretch["v0"] == pytest.approx(2.0, rel=1e-6), (
        f"vector HBM stretch 应 = 2.0 (跟 comm 抢 HBM), got {stretch['v0']}"
    )
    assert stretch["c0"] == pytest.approx(2.0, rel=1e-6), (
        f"comm HBM stretch 应 = 2.0 (跟 vector 抢 HBM), got {stretch['c0']}"
    )


def test_comm_hbm_drain_skips_cube_neighbor():
    """**N regression**: cube node (primary='cube', hbm_bytes>0) + comm node
    (primary='tier', hbm_bytes>0) → cube 仍 skip HBM drain (B 三修保留),
    comm 单 user 不 stretch, iter = max(cube_nominal, comm_nominal)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    outer_name = _outer_tier_name(cluster)
    # cube node: primary='cube', hbm_bytes>0 但不进 drain (B 三修)
    cube_node = DagNode(
        node_id="cube0",
        op_class="gemm",
        node_type="compute",
        phase="fwd",
        stream_kind="tensorcore",
        rank_set=frozenset({0}),
        mb_idx=0,
        duration=1.0,
        work_demand=ResourceDemand(
            cube_flops=1e12, hbm_bytes=1e9,
        ),
        primary_resource="cube",
    )
    comm_node = _node_comm_with_hbm(
        "c0", duration=1.0, tier_name=outer_name,
        tier_bytes=1e6, hbm_bytes=2e9, rank_set={1, 2},
    )
    dag = _build_dag([cube_node, comm_node])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # cube 不进 HBM drain → 单 HBM user (comm), 不抢, 各 stretch=1
    # iter = max(cube=1, comm=1) = 1
    assert result.iter_time == pytest.approx(1.0, rel=1e-6)
    assert stretch["c0"] == pytest.approx(1.0, rel=1e-6), (
        f"comm 单独占 HBM (cube 不抢, B 三修保留) 应 stretch=1, got {stretch['c0']}"
    )
    assert stretch["cube0"] == pytest.approx(1.0, rel=1e-6), (
        f"cube primary='cube' drain 由 t_excl_done 管, stretch 应 = 1.0, "
        f"got {stretch['cube0']}"
    )


# ─────────────────────── P (2026-05): 真 max-min + Check 1+2 sanity ───────


def test_p_low_rate_hbm_users_do_not_stretch():
    """**P regression — Check 2 (用户问题)**: 2 个 low-rate HBM user (各 demand
    ~cap/8) 在 cap 上 fair share **不 stretch**。

    用户原问题: "2 个 200 GB/s 集合通信对 4 TB/s HBM 抢占, 各 demand 200 GB/s
    远小于 cap, 即使抢也不该让 op 变慢"。

    旧 cap/N 算法 bug: 不论 demand 大小, 2 user 强分 cap/2, drain = bytes/(cap/2),
    跟 demand 不匹配导致 stretch != 1。
    修后 (cap_by_demand=True 真 max-min): demand << fair_per, 都 satisfy own
    demand 不抢, stretch = 1.0 ✓ (跟用户物理直觉一致)。

    用 2 个 vector node (纯 HBM, 不涉及 tier_link) 测纯 HBM fair share 行为:
      - hbm_bytes = cap/8 × dur, demand_rate = cap/8
      - fair_per = cap/2 = 800 GB/s for 2 users
      - demand=200 GB/s << 800 GB/s → satisfy
      - drain = bytes/own_demand = dur, stretch=1.0 ✓
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    cap = cluster.nodes[0].gpu_specs.memory_bandwidth
    # 2 vector op 各 demand_rate ≈ cap/8 (low-rate vs cap)
    low_rate_bytes = cap / 8.0 * 1.0    # demand_rate = cap/8
    # 不同 rank_set + stream 让 stream mutex 不阻塞, 都进 HBM fair share
    dag = _build_dag([
        _node_hbm("v1", duration=1.0, stream_kind="vector",
                  hbm_bytes=low_rate_bytes, rank_set={0}),
        _node_hbm("v2", duration=1.0, stream_kind="tensorcore",
                  hbm_bytes=low_rate_bytes, rank_set={1}),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 2 user 同时跑 → HBM cap_by_demand 各 satisfy → 各 stretch 1.0, iter = nominal
    assert result.iter_time == pytest.approx(1.0, rel=1e-6), (
        f"P regress (Check 2): 2 个 low-rate HBM user (demand=cap/8 each) 应不 "
        f"stretch (HBM cap 充足), got iter={result.iter_time:.4f}"
    )
    for nid, s in stretch.items():
        assert s == pytest.approx(1.0, rel=1e-6), (
            f"P regress (Check 2): low-rate HBM user {nid} stretch={s} != 1.0 "
            f"(物理: demand << cap fair share 不该 stretch, 用户原 bug 报告)"
        )


def test_p_cross_tier_comms_do_not_contend():
    """**P regression — Check 1 (用户问题)**: 不同 tier 的 comm 不抢通信带宽。

    intra_node tier 上的 comm + inter_node tier 上的 comm 并发 → 各 tier 独立
    pool, 物理上不互相干扰, 各 stretch=1.0。 D17/D21/D23 已建模 per-tier pool,
    本测试 sanity verify。

    避开 HBM 抢占: 各 op tier_bytes 大 (drain by tier_link), hbm_bytes 小
    (low-rate, P 修后不 stretch)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    tiers = [t for t in cluster.tiers() if t.name != "intra_package"]
    # 找两个不同 tier (e.g. 'switch_64' + 'inter_superpod_8192')
    if len(tiers) < 2:
        pytest.skip(f"cluster {cluster.name} 只有 1 个 tier, 不能测 cross-tier")
    tier_a = tiers[0]
    tier_b = tiers[-1]
    # 各 op 在自己 tier_bytes ≈ tier 物理 bandwidth × dur (heavy 触发 drain)
    bytes_a = tier_a.effective_bandwidth * 1.0
    bytes_b = tier_b.effective_bandwidth * 1.0
    dag = _build_dag([
        _node_comm_with_hbm(
            "ca", duration=1.0, tier_name=tier_a.name,
            tier_bytes=bytes_a, hbm_bytes=1e6, rank_set={0, 1},
        ),
        _node_comm_with_hbm(
            "cb", duration=1.0, tier_name=tier_b.name,
            tier_bytes=bytes_b, hbm_bytes=1e6, rank_set={2, 3},
        ),
    ])
    opts = V2RunOptions(enable_hbm_contention=True)
    result = run_dag_with_contention(dag, cluster, opts=opts)
    stretch = {e.name: e.extras["v2_hbm_stretch"] for e in result.timeline}
    # 不同 tier pool 独立, 各 single-user 各 stretch=1.0, iter = nominal
    assert result.iter_time == pytest.approx(1.0, rel=1e-6), (
        f"P regress (Check 1): cross-tier comm 应不互相干扰 (各 tier 独立 pool), "
        f"got iter={result.iter_time:.4f}"
    )
    for nid, s in stretch.items():
        assert s == pytest.approx(1.0, rel=1e-6), (
            f"P regress (Check 1): cross-tier comm {nid} stretch={s} != 1.0 "
            f"(物理: 不同 tier pool 互相独立, 物理 link 不共享)"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
