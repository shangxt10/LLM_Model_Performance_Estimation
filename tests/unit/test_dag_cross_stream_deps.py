"""**G-A2 + G1/G2 regression (2026-05)**: DAG 跨流 dep 链拓扑断言.

验证 compute_graph_v2 生成的 dep 关系符合物理预期:
- vector op 跟前后 cube 在跨 stream 时仍 dep 上 (P2 per-rank-serial)
- MoE chain: router → dispatch → a2a → routed_expert (P3 pattern + per-rank-serial)
- shared_expert 跟 a2a 并发 (DSV3 §3.4, shared deps 不含 a2a)
- domino_ep chunk 间正确 dep (chunk i+1 dep on chunk i for NIC mutex)
- **G1 fix**: pp_send_fwd 必须 dep on last compute (不是空 deps)
- **G2 fix**: swiglu_bwd / gate_bwd_input 应 dep on bwd_input (不是 bwd_weight)
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.core.strategy_search import auto_pick_best
from llmperf.models.op_model import OpModel


@pytest.fixture(scope="module")
def dsv3_h800_dag():
    """DSV3-BF16 × NV_H800_IB_8192 pp=8 stage 4 single-mb DAG."""
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    sd = auto_pick_best(model, cluster, seq_len=4096).strategy.model_dump()
    strategy = ParallelStrategy(**sd)
    op = OpModel(
        cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type,
    )
    return build_v2_graph(model, cluster, strategy, op, stage_idx=4, mb_idx=0)


def _short(nid: str) -> str:
    """Trim mb/stage/seq prefix for readable deps."""
    return nid.split("/")[-1]


# ─────────── G1 regression: pp_send_fwd must dep on compute ───────────

def test_g1_pp_send_fwd_deps_on_last_cube(dsv3_h800_dag) -> None:
    """**G1 (2026-05)**: pp_send_fwd 必须有非空 deps (不能 t=0 fire)。"""
    dag = dsv3_h800_dag
    pp_sends = [n for nid, n in dag.nodes.items() if "pp_send" in nid]
    assert pp_sends, "pp=8 应有 pp_send 节点"
    for send in pp_sends:
        assert len(send.deps) > 0, (
            f"G1 bug regress: {send.node_id} 应 dep on last compute, 现为空 deps. "
            f"前: deps=() 让 t=0 fire 偷掉 fwd critical path"
        )


def test_g1_pp_recv_remains_prefetch(dsv3_h800_dag) -> None:
    """pp_recv_grad 仍是 prefetch (允许空 deps, NIC 可异步 post recv buffer)。"""
    dag = dsv3_h800_dag
    pp_recvs = [n for nid, n in dag.nodes.items() if "pp_recv" in nid]
    # recv 是 prefetch, deps 可空 (chain on prev prefetch p2p only)
    assert pp_recvs, "pp=8 应有 pp_recv 节点"


# ─────────── G2 regression: bwd weight grad doesn't serialize next op ───

def test_g2_swiglu_bwd_deps_on_input_grad(dsv3_h800_dag) -> None:
    """**G2 (2026-05)**: shared_expert swiglu_bwd 应 dep on down_bwd_input
    (activation grad), 不是 down_bwd_weight。"""
    dag = dsv3_h800_dag
    swiglu_bwds = [
        n for nid, n in dag.nodes.items()
        if "moe_shared_swiglu_bwd" in nid and "/L31/" in nid
    ]
    assert len(swiglu_bwds) >= 1
    sw = swiglu_bwds[0]
    dep_short = [_short(d) for d in sw.deps]
    assert "moe_shared_down_bwd_input" in dep_short, (
        f"G2 bug regress: swiglu_bwd 应 dep on down_bwd_input (activation grad), "
        f"got {dep_short}"
    )
    assert "moe_shared_down_bwd_weight" not in dep_short, (
        f"G2 bug regress: swiglu_bwd 不该 dep on down_bwd_weight "
        f"(weight grad 跟 swiglu_bwd 物理可并发), got {dep_short}"
    )


def test_g2_mla_fa_bwd_deps_on_input_not_weight(dsv3_h800_dag) -> None:
    """**G2 (2026-05)**: mla_fa_core_bwd 应 dep on out_proj_bwd_input,
    跟 out_proj_bwd_weight 物理并发 (cube vs FA engine 独立)。"""
    dag = dsv3_h800_dag
    fa_bwds = [
        n for nid, n in dag.nodes.items()
        if "mla_fa_core_bwd" in nid and "/L31/" in nid
    ]
    assert fa_bwds
    fa = fa_bwds[0]
    dep_short = [_short(d) for d in fa.deps]
    assert "mla_out_proj_bwd_input" in dep_short, (
        f"G2 regress: mla_fa_core_bwd should dep on out_proj_bwd_input, "
        f"got {dep_short}"
    )
    assert "mla_out_proj_bwd_weight" not in dep_short


def test_g2_gate_bwd_input_deps_on_up_input(dsv3_h800_dag) -> None:
    """**G2 (2026-05)**: gate_bwd_input 应 dep on up_bwd_input, 不是 up_bwd_weight."""
    dag = dsv3_h800_dag
    gate_bwd_inputs = [
        n for nid, n in dag.nodes.items()
        if "moe_shared_gate_bwd_input" in nid and "/L31/" in nid
    ]
    assert gate_bwd_inputs
    g = gate_bwd_inputs[0]
    dep_short = [_short(d) for d in g.deps]
    assert "moe_shared_up_bwd_input" in dep_short, dep_short
    assert "moe_shared_up_bwd_weight" not in dep_short


# ─────────── Existing dep correctness ───────────

def test_vector_op_after_cube_in_fwd_chain(dsv3_h800_dag) -> None:
    """rmsnorm2_fwd (vector) 应 dep on residual_attn_fwd (vector) 或更前 cube
    (mla_out_proj_fwd), 实现跨流 per-rank-serial."""
    dag = dsv3_h800_dag
    rms = next(
        (n for nid, n in dag.nodes.items() if "/L31/rmsnorm2_fwd" in nid),
        None,
    )
    assert rms is not None
    dep_short = [_short(d) for d in rms.deps]
    # rmsnorm2 在 residual_attn 之后, 应 dep 上 residual_attn (vector chain)
    assert any("residual_attn" in d for d in dep_short), dep_short


def test_moe_dispatch_deps_on_router(dsv3_h800_dag) -> None:
    """moe_dispatch_fwd 应 dep on moe_router_fwd (或 weight_scale, 经 P2 链)."""
    dag = dsv3_h800_dag
    dispatch = next(
        (n for nid, n in dag.nodes.items() if "/L31/moe_dispatch_fwd" in nid),
        None,
    )
    assert dispatch is not None
    dep_short = [_short(d) for d in dispatch.deps]
    # dispatch 经 P2 chain: router → weight_scale → dispatch
    assert any(
        "moe_router" in d or "weight_scale" in d for d in dep_short
    ), dep_short


def test_moe_a2a_chunk_deps_on_dispatch(dsv3_h800_dag) -> None:
    """moe_a2a_fwd/chunk0 应 dep on moe_dispatch (token routing 算完)。"""
    dag = dsv3_h800_dag
    chunk0 = next(
        (n for nid, n in dag.nodes.items()
         if "/L31/moe_a2a_fwd/chunk0" in nid),
        None,
    )
    assert chunk0 is not None
    dep_short = [_short(d) for d in chunk0.deps]
    assert "moe_dispatch_fwd" in dep_short, dep_short


def test_shared_expert_parallel_with_a2a(dsv3_h800_dag) -> None:
    """**DSV3 §3.4**: shared_expert 跟 moe_a2a 并发, deps 不含 a2a。"""
    dag = dsv3_h800_dag
    shared_gate = next(
        (n for nid, n in dag.nodes.items()
         if "/L31/moe_shared_gate_fwd" in nid),
        None,
    )
    assert shared_gate is not None
    dep_short = [_short(d) for d in shared_gate.deps]
    # shared_gate 经 P2 chain (跟 dispatch 同源), 不直接 dep on a2a chunk
    assert not any("moe_a2a" in d for d in dep_short), (
        f"DSV3 §3.4 violation: shared_expert 应跟 a2a 并发, deps 含 a2a: {dep_short}"
    )


def test_domino_chunk_pipeline_dep_chain(dsv3_h800_dag) -> None:
    """domino_ep chunk i+1 应 dep on chunk i (NIC mutex)。"""
    dag = dsv3_h800_dag
    # 抓 L31 fwd dispatch chunks (4 个)
    chunks = sorted([
        (nid, n) for nid, n in dag.nodes.items()
        if "/L31/moe_a2a_fwd/chunk" in nid
    ])
    assert len(chunks) >= 2, f"应至少 2 个 chunks, got {len(chunks)}"
    # chunk1 deps 应含 chunk0
    chunk1 = next(n for nid, n in chunks if "chunk1" in nid)
    dep_short = [_short(d) for d in chunk1.deps]
    assert "chunk0" in dep_short, f"chunk1 should dep on chunk0 (NIC mutex), got {dep_short}"
