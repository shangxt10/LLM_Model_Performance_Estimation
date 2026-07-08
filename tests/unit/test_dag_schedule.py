"""Phase B 单元测试：simulator_dag.run_dag event-driven 调度正确性。

人造 minimal DAG 验证调度算法的物理语义：
1. 串行链：dep chain 的 t_end 严格递增
2. 并行：deps 相同但 stream 不冲突的 node 应该并发（max(durs) 不是 sum）
3. FA mutex：FA 占 cube + vector 后，后续 cube/vector 必须等
4. comm 跟 compute 跨 stream 自然并发
5. ZeRO-3 prefetch：AG node `deps=()` 早 fire 跟前一层 compute 并发
6. Bucket pipelining 模拟：N 个串行 bucket node 跟 bwd compute 并发，last
   bucket 暴露 critical path

Phase C 才有 v1↔v2 parity；本文件只验证 scheduler 行为正确，不对账 v1。
"""
from __future__ import annotations

import pytest

from llmperf.core.dag_types import (
    Dag,
    DagNode,
    ResourceDemand,
)
from llmperf.core.simulator_dag import run_dag


# ─────────────────────── helpers ───────────────────────


def _node(
    nid: str,
    *,
    duration: float = 1.0,
    stream_kind: str = "tensorcore",
    deps: tuple = (),
    rank_set=None,
    node_type: str = "compute",
    op_class: str = "gemm",
    phase: str = "fwd",
    flops_useful: float = 0.0,
    mem_bytes: float = 0.0,
    extras: dict | None = None,
) -> DagNode:
    """简化 DagNode 工厂。"""
    return DagNode(
        node_id=nid,
        op_class=op_class,
        node_type=node_type,
        phase=phase,
        stream_kind=stream_kind,  # type: ignore[arg-type]
        rank_set=frozenset(rank_set) if rank_set else frozenset({0}),
        mb_idx=0,
        duration=duration,
        flops_useful=flops_useful,
        mem_bytes=mem_bytes,
        deps=deps,
        work_demand=ResourceDemand(),
        extras=dict(extras) if extras else {},
    )


def _build_dag(nodes: list[DagNode]) -> Dag:
    """从节点列表 build Dag，自动算 entry/exit。"""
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


# ─────────────────────── 测试 ───────────────────────


def test_serial_chain():
    """3 节点串行：dur=1 each，iter_time = 3。"""
    dag = _build_dag([
        _node("a", duration=1.0),
        _node("b", duration=1.0, deps=("a",)),
        _node("c", duration=1.0, deps=("b",)),
    ])
    r = run_dag(dag)
    assert r.iter_time == pytest.approx(3.0)
    # 顺序：a [0,1], b [1,2], c [2,3]
    tl = {e.name: (e.start, e.end) for e in r.timeline}
    assert tl["a"] == (0.0, 1.0)
    assert tl["b"] == (1.0, 2.0)
    assert tl["c"] == (2.0, 3.0)


def test_parallel_different_streams():
    """两个 node 同 deps 不同 stream → 并发，iter_time = max(durs)。"""
    dag = _build_dag([
        _node("a", duration=0.5),  # tensorcore
        _node("b", duration=2.0, stream_kind="vector", deps=("a",)),
        _node("c", duration=1.5, stream_kind="comm", deps=("a",),
              node_type="comm", op_class="allreduce", rank_set={0, 1, 2}),
    ])
    r = run_dag(dag)
    # a 在 [0, 0.5]；b 跟 c 同 [0.5, ...]；max(2.0, 1.5) = 2.0
    assert r.iter_time == pytest.approx(2.5)
    tl = {e.name: (e.start, e.end) for e in r.timeline}
    assert tl["b"][0] == pytest.approx(0.5)
    assert tl["c"][0] == pytest.approx(0.5)
    assert tl["b"][1] == pytest.approx(2.5)


def test_fa_mutex_blocks_cube_and_vector():
    """FA 节点占用 cube + vector，后续 cube / vector 必须等。"""
    dag = _build_dag([
        _node("cube1", duration=1.0, stream_kind="tensorcore"),
        _node("fa", duration=2.0, stream_kind="flash_attn",
              op_class="flash_attn", deps=("cube1",)),
        _node("vec", duration=0.5, stream_kind="vector", deps=("fa",)),
    ])
    r = run_dag(dag)
    # cube1 [0,1]; fa [1,3]; vec [3, 3.5]
    tl = {e.name: (e.start, e.end) for e in r.timeline}
    assert tl["cube1"] == (0.0, 1.0)
    assert tl["fa"] == (1.0, 3.0)
    assert tl["vec"][0] == pytest.approx(3.0)
    assert r.iter_time == pytest.approx(3.5)


def test_fa_mutex_no_deps_still_serialized_on_same_rank():
    """同 rank 上 FA 跟 cube **没显式 dep** 也应该串行（FA mutex 物理强制）。"""
    dag = _build_dag([
        _node("fa", duration=2.0, stream_kind="flash_attn",
              op_class="flash_attn"),
        _node("cube", duration=1.0, stream_kind="tensorcore"),
    ])
    r = run_dag(dag)
    # 两个都是 entry node，但同 rank 0；FA 跟 cube mutex → 串行
    assert r.iter_time == pytest.approx(3.0)


def test_zero3_prefetch_overlaps_with_prev_compute():
    """ZeRO-3 AG node 无 deps → 跟 prev-layer compute 并发（comm stream 独立）。"""
    dag = _build_dag([
        _node("layer0_compute", duration=10.0, stream_kind="tensorcore"),
        # AG 早 fire（无 dep），跟 layer0 并发；duration 5.0 < 10.0 → 完全 hide
        _node("layer1_ag", duration=5.0, stream_kind="comm",
              op_class="allgather", node_type="comm", rank_set={0, 1, 2, 3}),
        # 下一层 compute 等 AG done
        _node("layer1_compute", duration=10.0, stream_kind="tensorcore",
              deps=("layer0_compute", "layer1_ag")),
    ])
    r = run_dag(dag)
    # AG[0..5], layer0_compute[0..10] 并发；layer1_compute 等两者 → [10, 20]
    assert r.iter_time == pytest.approx(20.0)


def test_zero3_prefetch_long_ag_partially_exposed():
    """AG dur > prev compute dur → AG 暴露部分（下一层 compute 推迟）。"""
    dag = _build_dag([
        _node("layer0_compute", duration=5.0, stream_kind="tensorcore"),
        _node("layer1_ag", duration=10.0, stream_kind="comm",
              op_class="allgather", node_type="comm", rank_set={0, 1, 2}),
        _node("layer1_compute", duration=5.0, stream_kind="tensorcore",
              deps=("layer0_compute", "layer1_ag")),
    ])
    r = run_dag(dag)
    # AG[0..10], layer0[0..5] 并发；layer1 等 max(5, 10) → [10, 15]
    assert r.iter_time == pytest.approx(15.0)


def test_bucket_pipelining_last_bucket_exposed():
    """DP grad AR 拆 5 个 bucket 串行；前 4 个跟 bwd compute 并发；第 5 个暴露。

    plan §4 "bucket pipelining" 物理模型。
    """
    nodes = [
        _node("bwd_compute", duration=20.0, stream_kind="tensorcore",
              phase="bwd"),
    ]
    # 5 个 bucket 串行（bucket_i deps bucket_{i-1}），bucket_0 跟 bwd 并发
    prev = "bwd_compute"  # bucket_0 deps bwd 末（简化：deps bwd_compute）
    for i in range(5):
        deps = (prev,) if i == 0 else (f"bucket_{i-1}",)
        nodes.append(_node(
            f"bucket_{i}", duration=3.0, stream_kind="comm",
            node_type="comm", op_class="allreduce",
            rank_set={0, 1, 2, 3}, deps=deps,
        ))
        prev = f"bucket_{i}"
    dag = _build_dag(nodes)
    r = run_dag(dag)
    # bwd_compute [0, 20]; bucket_0 deps bwd_compute → [20, 23]
    # bucket_1 [23, 26], ..., bucket_4 [32, 35]
    # iter = 35
    # 注：bucket_0 deps bwd_compute 意味着 bucket pipelining 在 bwd 完成后才开始
    # 真实场景里 bucket_0 deps first-grad-ready 节点（早于 bwd_compute end），
    # 这里简化模拟 last bucket 暴露 critical path
    assert r.iter_time == pytest.approx(35.0)


def test_comm_no_overlap_with_compute_if_data_dep():
    """有 deps 的 comm 必须等 compute；纯顺序无 overlap。"""
    dag = _build_dag([
        _node("compute_out", duration=5.0, stream_kind="tensorcore"),
        _node("ar", duration=3.0, stream_kind="comm", op_class="allreduce",
              node_type="comm", rank_set={0, 1}, deps=("compute_out",)),
        _node("downstream", duration=2.0, stream_kind="tensorcore",
              deps=("ar",)),
    ])
    r = run_dag(dag)
    # 5 + 3 + 2 = 10
    assert r.iter_time == pytest.approx(10.0)


def test_multi_rank_comm_per_rank_mutex():
    """**B2 修正 (Phase F++)**: 同 rank 上 inline comm (allreduce/a2a/RS) 走
    per-rank mutex (NIC 物理 1 根线), 串行执行。

    Prefetch comm (ZeRO-3 AG, p2p) 走独立 'comm_prefetch' 逻辑 channel, 不阻塞
    inline comm — 见 `test_prefetch_comm_separate_channel` 验证。
    """
    dag = _build_dag([
        _node("comm1", duration=2.0, stream_kind="comm", op_class="allreduce",
              node_type="comm", rank_set={0, 1}),
        _node("comm2", duration=3.0, stream_kind="comm", op_class="allreduce",
              node_type="comm", rank_set={0, 1}),
    ])
    r = run_dag(dag)
    # B2 修正: 同 rank inline comm mutex → 串行 → iter = 2 + 3 = 5.0
    # (旧测试 Phase F+ P0 期望 max(2,3)=3.0 = 无 mutex 全并发, 但 NIC 物理是
    # 1 根线, 同 rank 多 collective 不可能 t=0 同时 fire — 这是 B2 修复目的)
    assert r.iter_time == pytest.approx(5.0)


def test_prefetch_comm_separate_channel():
    """**B2 修正 (Phase F++)**: prefetch comm (`extras={prefetch: True}`) 走独立
    `comm_prefetch` 逻辑 channel, 不跟 inline comm 互相阻塞。

    物理: NCCL/HCCL 有 multiple streams 可并行不同 collective family;
    ZeRO-3 AG (prefetch) 跟 a2a (inline) 实际可并发。
    """
    dag = _build_dag([
        _node("ag_prefetch", duration=4.0, stream_kind="comm",
              op_class="allgather", node_type="comm", rank_set={0, 1},
              extras={"prefetch": True}),
        _node("a2a_inline", duration=2.0, stream_kind="comm",
              op_class="alltoall", node_type="comm", rank_set={0, 1}),
    ])
    r = run_dag(dag)
    # prefetch 走 comm_prefetch channel, inline 走 comm channel, 并发 → max(4, 2) = 4
    assert r.iter_time == pytest.approx(4.0)


def test_breakdown_includes_phase():
    """breakdown dict 含 phase 累加（兼容 v1 metrics）。"""
    dag = _build_dag([
        _node("e", duration=1.0, phase="embed"),
        _node("f", duration=2.0, phase="fwd", deps=("e",)),
        _node("b", duration=3.0, phase="bwd", deps=("f",)),
    ])
    r = run_dag(dag)
    assert r.breakdown["embed"] == pytest.approx(1.0)
    assert r.breakdown["fwd"] == pytest.approx(2.0)
    assert r.breakdown["bwd"] == pytest.approx(3.0)


def test_bottleneck_classifies_cube_heavy():
    """大部分时间在 tensorcore stream → bottleneck = compute_tc。"""
    dag = _build_dag([
        _node("c1", duration=10.0, stream_kind="tensorcore"),
        _node("v1", duration=1.0, stream_kind="vector", deps=("c1",)),
    ])
    r = run_dag(dag)
    assert r.bottleneck_class == "compute_tc"


def test_bottleneck_classifies_vector_heavy():
    dag = _build_dag([
        _node("c1", duration=1.0, stream_kind="tensorcore"),
        _node("v1", duration=10.0, stream_kind="vector", deps=("c1",)),
    ])
    r = run_dag(dag)
    assert r.bottleneck_class == "compute_vec"


def test_timeline_entries_compatible_with_v1_metrics():
    """v2 TimelineEntry 字段跟 v1 同 → metrics/mfu.py 不用改可消费。"""
    dag = _build_dag([
        _node("gemm0", duration=1.0, op_class="gemm",
              flops_useful=1e12, mem_bytes=1e9),
    ])
    r = run_dag(dag)
    e = r.timeline[0]
    # v1 SimulationResult / TimelineEntry schema
    assert hasattr(e, "name")
    assert hasattr(e, "phase")
    assert hasattr(e, "op_class")
    assert hasattr(e, "stream")
    assert hasattr(e, "start")
    assert hasattr(e, "end")
    assert hasattr(e, "flops_useful")
    assert hasattr(e, "flops_hw")
    assert hasattr(e, "mem_bytes")
    assert hasattr(e, "extras")
    # SimulationResult
    assert hasattr(r, "iter_time")
    assert hasattr(r, "iter_time_p50")
    assert hasattr(r, "iter_time_p95")
    assert hasattr(r, "timeline")
    assert hasattr(r, "breakdown")
    assert hasattr(r, "bottleneck_class")
    assert hasattr(r, "total_useful_flops")
    assert hasattr(r, "total_mem_bytes")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
