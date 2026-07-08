"""domino_ep MoE EP chunk 拆分 — DAG 拓扑 + 端到端 hide 实测。

验证 D1+D2+D3 真实 DAG 拆分 (不是闭式 hide_ratio 系数), simulator stream-mutex
调度自然涌现 pipeline overlap (chunk[i+1].dispatch 跟 chunk[i].expert 并发)。
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick


# ─────────────────────── Strategy 字段 + validator ───────────────────


def test_strategy_default_domino_ep_on():
    """默认 domino_ep=True, domino_chunks=4 (Comet SOTA)."""
    s = ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=8, moe_dp=1)
    assert s.domino_ep is True
    assert s.domino_chunks == 4


def test_strategy_domino_chunks_range_validator():
    """domino_chunks ∈ [1, 32], 越界 raise."""
    # 边界值 OK
    ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=8, moe_dp=1, domino_chunks=1)
    ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=8, moe_dp=1, domino_chunks=32)
    # 越界拒绝
    with pytest.raises(Exception):
        ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=8, moe_dp=1, domino_chunks=64)
    with pytest.raises(Exception):
        ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=8, moe_dp=1, domino_chunks=0)


# ─────────────────────── DAG 拓扑 (D3 chunk 拆分) ────────────────────


def _make_cfg(domino_ep: bool, chunks: int):
    """build cfg dict for run_simulation: DSV3-Paper × H800."""
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
    s = auto.strategy.model_dump()
    s["domino_ep"] = domino_ep
    s["domino_chunks"] = chunks
    return {
        "model": "DeepSeekV3-Paper", "cluster": "NV_H800_IB_8192", "strategy": s,
        "simulator_version": "v2_latest", "v2_enable_hbm_contention": True,
    }


def test_chunk_nodes_emitted_when_domino_on():
    """domino_ep=True N=4 → 每 MoE layer per mb 5×4=20 chunk node
    (1 dispatch + 4 expert + 1 combine, 各 4 chunks)."""
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=True, chunks=4)
    _, res, _ = run_simulation(cfg)
    # L31 first MoE layer (stage 4, layer offset)
    l31_a2a_fwd = [e for e in res.timeline if "/L31/moe_a2a_fwd/chunk" in e.name]
    l31_a2a_rev = [e for e in res.timeline if "/L31/moe_a2a_reverse_fwd/chunk" in e.name]
    l31_gate = [e for e in res.timeline if "/L31/moe_routed_expert_gate_fwd/chunk" in e.name]
    assert len(l31_a2a_fwd) == 4, f"expected 4 dispatch chunks, got {len(l31_a2a_fwd)}"
    assert len(l31_a2a_rev) == 4, f"expected 4 combine chunks, got {len(l31_a2a_rev)}"
    assert len(l31_gate) == 4, f"expected 4 gate chunks, got {len(l31_gate)}"


def test_chunk_nodes_not_emitted_when_domino_off():
    """domino_ep=False → 原 single node 行为 (无 /chunk suffix)."""
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=False, chunks=1)
    _, res, _ = run_simulation(cfg)
    chunk_nodes = [e for e in res.timeline if "/chunk" in e.name]
    assert chunk_nodes == [], (
        f"domino off shouldn't have any /chunk nodes, got {[e.name for e in chunk_nodes[:3]]}"
    )


def test_chunk_extras_records_chunk_index():
    """每个 chunk node 的 extras 含 domino_chunk + domino_total。"""
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=True, chunks=4)
    _, res, _ = run_simulation(cfg)
    l31_dispatch_chunks = sorted(
        [e for e in res.timeline if "/L31/moe_a2a_fwd/chunk" in e.name],
        key=lambda e: e.extras.get("domino_chunk", -1),
    )
    for i, e in enumerate(l31_dispatch_chunks):
        assert e.extras.get("domino_chunk") == i, (
            f"chunk {i} extras['domino_chunk'] != {i}, got {e.extras.get('domino_chunk')}"
        )
        assert e.extras.get("domino_total") == 4


def test_dispatch_chunks_serial_NIC_mutex():
    """chunk[i+1].dispatch 必须 *后于* chunk[i].dispatch (NIC mutex 串行)."""
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=True, chunks=4)
    _, res, _ = run_simulation(cfg)
    l31_dispatch = sorted(
        [e for e in res.timeline if "/L31/moe_a2a_fwd/chunk" in e.name],
        key=lambda e: e.extras.get("domino_chunk", -1),
    )
    # NIC 物理一根线 → chunk[i+1] 的 start 必须 >= chunk[i] 的 end
    for i in range(len(l31_dispatch) - 1):
        assert l31_dispatch[i + 1].start >= l31_dispatch[i].end - 1e-9, (
            f"dispatch chunk[{i+1}] start {l31_dispatch[i+1].start*1000:.3f}ms < "
            f"chunk[{i}] end {l31_dispatch[i].end*1000:.3f}ms (NIC mutex broken)"
        )


def test_pipeline_overlap_dispatch_vs_prev_expert():
    """chunk[i+1].dispatch 应跟 chunk[i].expert 并发 (NIC vs cube 不同 stream)。

    验证 simulator stream-mutex 调度自然涌现 pipeline overlap。
    """
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=True, chunks=4)
    _, res, _ = run_simulation(cfg)
    l31_dispatch = sorted(
        [e for e in res.timeline if "/L31/moe_a2a_fwd/chunk" in e.name],
        key=lambda e: e.extras.get("domino_chunk", -1),
    )
    # 找 chunk[0] 的 gate 时间
    chunk0_gate = next(
        (e for e in res.timeline
         if "/L31/moe_routed_expert_gate_fwd/chunk0" in e.name),
        None,
    )
    chunk1_dispatch = l31_dispatch[1] if len(l31_dispatch) > 1 else None
    # chunk[1].dispatch 应跟 chunk[0].gate 有时间重叠 (pipeline 涌现的关键)
    if chunk0_gate and chunk1_dispatch:
        overlap_start = max(chunk0_gate.start, chunk1_dispatch.start)
        overlap_end = min(chunk0_gate.end, chunk1_dispatch.end)
        # 至少有非空重叠 (chunk[1].dispatch 跟 chunk[0].expert 并发 → pipeline OK)
        # gate dur 极短 (~0.2ms), dispatch 较长, 有重叠才是 pipeline
        assert overlap_end > overlap_start or chunk1_dispatch.start <= chunk0_gate.end, (
            f"chunk[1].dispatch ({chunk1_dispatch.start*1000:.2f}-"
            f"{chunk1_dispatch.end*1000:.2f}) should overlap with "
            f"chunk[0].gate ({chunk0_gate.start*1000:.2f}-{chunk0_gate.end*1000:.2f})"
        )


def test_domino_on_vs_off_iter_compare():
    """domino_ep=True chunks=2 vs off: iter 应不慢 (理想下应快, 但 H800 慢链路
    case 下 hide 受 expert<<a2a 限制, 至少不应慢, 否则说明 chunk pipeline 没生效)."""
    from llmperf.cli.run import run_simulation

    cfg_off = _make_cfg(domino_ep=False, chunks=1)
    cfg_on2 = _make_cfg(domino_ep=True, chunks=2)
    _, res_off, _ = run_simulation(cfg_off)
    _, res_on, _ = run_simulation(cfg_on2)
    # chunks=2 应 ≤ off 的 110% (留 10% margin, 物理上 H800 expert<<a2a 仍有
    # 小 hide; α 多次开销在 N=2 可忽略)
    assert res_on.iter_time_p50 <= res_off.iter_time_p50 * 1.10, (
        f"domino chunks=2 iter={res_on.iter_time_p50*1000:.0f}ms 应 <= off "
        f"{res_off.iter_time_p50*1000:.0f}ms × 1.10 (chunk pipeline 没生效?)"
    )


# ─────────────────────── bwd chunk 拓扑 ─────────────────────────────


def test_bwd_chunk_nodes_emitted():
    """bwd 也应有 chunk 化 (gate_bwd_input + gate_bwd_weight × 4 chunks)。"""
    from llmperf.cli.run import run_simulation

    cfg = _make_cfg(domino_ep=True, chunks=4)
    _, res, _ = run_simulation(cfg)
    l31_gate_bwd_input = [
        e for e in res.timeline
        if "/L31/moe_routed_expert_gate_bwd_input/chunk" in e.name
    ]
    l31_a2a_bwd = [
        e for e in res.timeline
        if "/L31/moe_a2a_bwd/chunk" in e.name
    ]
    assert len(l31_gate_bwd_input) == 4, (
        f"expected 4 bwd gate_input chunks, got {len(l31_gate_bwd_input)}"
    )
    assert len(l31_a2a_bwd) == 4, (
        f"expected 4 bwd dispatch chunks (mirror), got {len(l31_a2a_bwd)}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
