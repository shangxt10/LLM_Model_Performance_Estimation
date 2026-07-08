"""**J (2026-05)**: bucket pipelining 拆分的 bucket events 必须有非 0 duration.

历史背景:
- Phase F+ P0 把 HSDP / DP / ZeRO grad AR 拆 N buckets serial 在 comm stream,
  让 last bucket 暴露 critical path (其它跟 bwd compute overlap)。
- 旧实现 (`_maybe_split_into_buckets` line 1156) 给 bucket 设
  `work_demand=ResourceDemand()` **空 demand**, simulator activate 后立即
  deactivate (空 demand drain 0) → bucket t_end = t_start, dur = 0。
- 用户报告 (DSV3 × H200, zero=3 hsdp_g=8): dashboard timeline Comm lane 红框
  时段看不到任何 algo 但 cube/HBM lane 有显示, 实际 6710 个 bucket events
  全部 dur=0 不可见 (plotly Bar width=0 画不出)。
- J 修法: 给 bucket 继承 per-bucket work_demand (tier_bytes / bucket_count),
  让 simulator 真实 drain bucket, t_end = t_start + nominal_dur。

本测试保 bucket 非 0 dur + work_demand 不空, 防长期 regression (任何对
_maybe_split_into_buckets 的改动都先过这关)。
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.models.op_model import OpModel


@pytest.fixture(scope="module")
def dsv3_h200_dag_with_buckets():
    """DSV3-BF16 × H200 pp=1 zero=3 hsdp_g=8 — 触发 bucket pipelining 拆分."""
    cluster = CLUSTER_REGISTRY["NV_H200_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    strategy = ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
        zero_stage=3, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_chunks=1,
        micro_batch=1, num_microbatches=1, seq_len=4096,
        offload_activations=False, hsdp_group_size=8,
        domino_ep=True, domino_chunks=4,
        moe_ep=256,
        attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1,
    )
    op = OpModel(
        cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type,
    )
    return build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0)


def test_bucket_events_have_nonzero_duration(dsv3_h200_dag_with_buckets) -> None:
    """**J regression**: bucket events 必须有非 0 duration.

    修前: 6710 hsdp bucket events 全部 dur = 0 (`work_demand=ResourceDemand()` 空 →
    simulator activate 后立即 deactivate)。
    修后: 每 bucket dur = per_bucket_dur (total_dur / bucket_count) 非 0。
    """
    dag = dsv3_h200_dag_with_buckets
    bucket_nodes = [
        n for nid, n in dag.nodes.items()
        if n.extras.get("v2_bucket_split")
    ]
    assert bucket_nodes, "DSV3 × H200 zero=3 hsdp_g=8 应有 bucket pipelining 节点"
    zero_dur = [n for n in bucket_nodes if n.duration <= 0]
    assert not zero_dur, (
        f"J regress: {len(zero_dur)}/{len(bucket_nodes)} bucket nodes 时长 = 0, "
        f"simulator 内 activate 后立即 deactivate, dashboard 画不出 visible bar"
    )


def test_bucket_work_demand_has_tier_bytes(dsv3_h200_dag_with_buckets) -> None:
    """**J regression**: bucket events.work_demand.tier_bytes 不能空.

    修前: bucket 用 `ResourceDemand()` (全空) → simulator _build_shared_demand
    不注入 tier_link demand → fair-share drain 立即完成。
    修后: bucket 继承 per-bucket tier_bytes (= total / bucket_count) →
    simulator 真实 drain, t_end = t_start + drain_time。
    """
    dag = dsv3_h200_dag_with_buckets
    bucket_nodes = [
        n for nid, n in dag.nodes.items()
        if n.extras.get("v2_bucket_split")
    ]
    assert bucket_nodes
    # 找有 tier_bytes 的 bucket (hsdp/DP grad AR; ZeRO-2 grad/param)
    buckets_with_tier_bytes = [
        n for n in bucket_nodes if n.work_demand.tier_bytes
    ]
    # 大多 bucket 应该有 tier_bytes (除非原 dag_node 也没有 tier_bytes,
    # e.g. intra-node tier 反推失败的情况)
    assert len(buckets_with_tier_bytes) > 0, (
        f"J regress: 0/{len(bucket_nodes)} bucket nodes 有 tier_bytes — "
        f"simulator drain 时间为 0, dashboard 画不出 visible bar"
    )


def test_bucket_events_render_visible_timeline(dsv3_h200_dag_with_buckets) -> None:
    """**J 端到端**: 跑 simulator + check timeline bucket events 时长 > 0."""
    from llmperf.cli.run import run_simulation
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": "NV_H200_IB_8192",
        "strategy": {
            "attn_dp": 8192, "tp": 1, "pp": 1, "ep": 256, "sp": 1,
            "zero_stage": 3, "recompute": "sublayer", "amp_dtype": "bf16",
            "pp_schedule": "dualpipe", "num_chunks": 1,
            "micro_batch": 1, "num_microbatches": 1, "seq_len": 4096,
            "offload_activations": False, "hsdp_group_size": 8,
            "domino_ep": True, "domino_chunks": 4, "moe_ep": 256,
            "attn_tp": 1, "moe_tp": 1, "moe_shared_tp": 1, "dense_ffn_tp": 1,
        },
        "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)
    bucket_events = [
        e for e in res.timeline if e.extras.get("v2_bucket_split")
    ]
    assert bucket_events, "应有 v2_bucket_split=True events"
    zero_dur = [e for e in bucket_events if (e.end - e.start) <= 0]
    assert not zero_dur, (
        f"J regress: {len(zero_dur)}/{len(bucket_events)} bucket timeline events "
        f"dur <= 0, dashboard Comm lane 画不出 visible bar 用户看到 'lane 空白'"
    )
