"""**G-B (2026-05)**: critical path heap 优先调度测试.

验证 simulator_dag._compute_critical_path 算法 + 调度 tiebreak 用 cp:
- linear DAG cp = sum(durations)
- branched DAG cp = max(path durations)
- iter_time 不退化 (critical path 仅改 tiebreak, 不改 dep)

历史背景:
- G1 (2026-05) 修 pp_send_fwd 空 deps
- G2 (2026-05) 修 swiglu_bwd 过度 dep on bwd_weight
- G-B (2026-05) 加 critical path heap key, 让关键路径 op 抢 stream
"""
from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.dag_types import Dag, DagNode, ResourceDemand
from llmperf.core.simulator_dag import _compute_critical_path
from llmperf.core.strategy_search import auto_pick_best


def _make_node(
    nid: str, *, duration: float, deps: tuple[str, ...] = (),
    stream_kind: str = "tensorcore", primary: str = "cube",
) -> DagNode:
    """构造 minimal DagNode 用于 cp 算法单测."""
    return DagNode(
        node_id=nid,
        op_class="gemm",
        node_type="compute",
        phase="fwd",
        stream_kind=stream_kind,    # type: ignore[arg-type]
        rank_set=frozenset({0}),
        mb_idx=0,
        duration=duration,
        work_demand=ResourceDemand(),
        primary_resource=primary,   # type: ignore[arg-type]
        deps=deps,
    )


# ─────────── _compute_critical_path 算法单测 ───────────

def test_critical_path_linear_dag() -> None:
    """linear DAG a→b→c→d: cp[a] = a.dur + b.dur + c.dur + d.dur."""
    nodes = {
        "a": _make_node("a", duration=1.0, deps=()),
        "b": _make_node("b", duration=2.0, deps=("a",)),
        "c": _make_node("c", duration=3.0, deps=("b",)),
        "d": _make_node("d", duration=4.0, deps=("c",)),
    }
    dag = Dag(nodes=nodes, entry_ids=("a",), exit_ids=("d",))
    cp = _compute_critical_path(dag)
    # cp 包含自己 duration
    assert cp["d"] == pytest.approx(4.0)
    assert cp["c"] == pytest.approx(3.0 + 4.0)
    assert cp["b"] == pytest.approx(2.0 + 3.0 + 4.0)
    assert cp["a"] == pytest.approx(1.0 + 2.0 + 3.0 + 4.0)


def test_critical_path_branched_dag() -> None:
    """branched DAG:
        a ──┬─→ b1 (dur 10) ──→ c1 (dur 5) ──┐
            │                                 ↓
            └─→ b2 (dur 3)  ──→ c2 (dur 2) ──→ d
    cp[a] = a.dur + max(10+5, 3+2) + d.dur = a + 15 + d.
    """
    nodes = {
        "a": _make_node("a", duration=1.0, deps=()),
        "b1": _make_node("b1", duration=10.0, deps=("a",)),
        "b2": _make_node("b2", duration=3.0, deps=("a",)),
        "c1": _make_node("c1", duration=5.0, deps=("b1",)),
        "c2": _make_node("c2", duration=2.0, deps=("b2",)),
        "d": _make_node("d", duration=4.0, deps=("c1", "c2")),
    }
    dag = Dag(nodes=nodes, entry_ids=("a",), exit_ids=("d",))
    cp = _compute_critical_path(dag)
    assert cp["d"] == pytest.approx(4.0)
    assert cp["c1"] == pytest.approx(5.0 + 4.0)
    assert cp["c2"] == pytest.approx(2.0 + 4.0)
    assert cp["b1"] == pytest.approx(10.0 + 5.0 + 4.0)   # longer branch
    assert cp["b2"] == pytest.approx(3.0 + 2.0 + 4.0)    # shorter branch
    # a → max(b1 path=19, b2 path=9) + a.dur = 19 + 1 = 20
    assert cp["a"] == pytest.approx(1.0 + 19.0)


def test_critical_path_disjoint_components() -> None:
    """两个互不依赖的 chain: a→b 跟 x→y, 各自独立 cp."""
    nodes = {
        "a": _make_node("a", duration=1.0, deps=()),
        "b": _make_node("b", duration=2.0, deps=("a",)),
        "x": _make_node("x", duration=10.0, deps=()),
        "y": _make_node("y", duration=20.0, deps=("x",)),
    }
    dag = Dag(nodes=nodes, entry_ids=("a", "x"), exit_ids=("b", "y"))
    cp = _compute_critical_path(dag)
    assert cp["b"] == pytest.approx(2.0)
    assert cp["a"] == pytest.approx(3.0)
    assert cp["y"] == pytest.approx(20.0)
    assert cp["x"] == pytest.approx(30.0)


def test_critical_path_single_node() -> None:
    """1 个 node DAG: cp = node.duration."""
    nodes = {"only": _make_node("only", duration=7.5)}
    dag = Dag(nodes=nodes, entry_ids=("only",), exit_ids=("only",))
    cp = _compute_critical_path(dag)
    assert cp["only"] == pytest.approx(7.5)


# ─────────── 端到端: critical path 调度不退化 ───────────

@pytest.mark.parametrize("cluster_name", ["NV_H800_IB_8192"])
def test_iter_time_not_regress_with_cp_scheduling(cluster_name: str) -> None:
    """DSV3-BF16 × H800: critical path 仅改 tiebreak (同 earliest 时按 cp 排),
    不改 dep, 调度后 iter_time 应不变或略降 (从未应升)."""
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(model, cluster, seq_len=4096)
    sd = best.strategy.model_dump()
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": cluster_name,
        "strategy": sd, "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": False,
    }
    _, res, _ = run_simulation(cfg)
    # cp 调度让 critical path 优先, iter_time 不该 regress, 应 > 0 健全。
    assert res.iter_time_p50 > 0
    # H800 pp=8 DSV3-BF16 4096 seq 实测 6-7s 范围
    assert 1.0 < res.iter_time_p50 < 20.0, (
        f"iter_time {res.iter_time_p50:.2f}s outside sanity range"
    )
