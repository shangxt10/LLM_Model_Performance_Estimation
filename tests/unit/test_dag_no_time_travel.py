"""**G-A1 (2026-05)**: end-to-end no-time-travel sanity test.

跑真实 simulator 验证 timeline 所有 event 满足 `start >= max(deps end) - 1ns`。
DAG 调度数学上保证 (heap pop earliest + t_data = max(deps.end) + t_stream),
但加 sanity 防 regression — 任何对 simulator_dag scheduling 的改动都先过这关。

历史背景:
- G1 (2026-05) 修了 pp_send_fwd 在 t=0 fire bug
- G2 (2026-05) 修了 swiglu_bwd 过度 dep on bwd_weight
- 本测试保 dep chain + 时序正确性长期不破。
"""
from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.core.strategy_search import auto_pick_best
from llmperf.models.op_model import OpModel


@pytest.mark.parametrize("cluster_name", [
    "NV_H800_IB_8192",
    "Ascend_950DT_8192",
])
def test_no_time_travel_dsv3(cluster_name: str) -> None:
    """DSV3-BF16 × cluster: timeline event start ≥ max(deps end) - 1ns。

    扫整个 timeline, 任何 child 在 dep parent 还没结束时 fire 都报错。
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(model, cluster, seq_len=4096)
    sd = best.strategy.model_dump()
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": cluster_name,
        "strategy": sd, "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)

    # Build representative stage DAG (跟 simulator 用同一个 build path)
    strategy = ParallelStrategy(**sd)
    op = OpModel(
        cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type,
    )
    representative_stage = max(0, strategy.pp // 2)
    dag = build_v2_graph(
        model, cluster, strategy, op,
        stage_idx=representative_stage, mb_idx=0,
    )

    # 抓 timeline 里跟 DAG 有 1:1 关系的 event (排除 outer-schedule 后处理事件)
    done = {e.name: e.end for e in res.timeline}
    tolerance = 1e-9   # 1 ns
    violations = []
    for e in res.timeline:
        if e.name not in dag.nodes:
            continue
        node = dag.nodes[e.name]
        for dep_id in node.deps:
            if dep_id not in done:
                continue   # dep 在不同 stage / mb, 跳过
            dep_end = done[dep_id]
            if e.start < dep_end - tolerance:
                violations.append(
                    f"{e.name[:60]}: start={e.start*1e3:.4f}ms < "
                    f"{dep_id[:60]}.end={dep_end*1e3:.4f}ms "
                    f"(gap {(dep_end - e.start)*1e3:.4f}ms)"
                )
    assert not violations, (
        f"{cluster_name}: {len(violations)} time-travel violations:\n  "
        + "\n  ".join(violations[:10])
    )
