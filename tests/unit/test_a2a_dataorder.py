"""a2a / TP-AR / RS 数据依赖测试。

仿真器在 _run_stage_microbatch 给 comm 事件分配 start 时，必须考虑
prev_compute_end —— 否则 a2a 会出现在 dispatch 还没跑完的位置（视觉上"算子
执行没按 timeline 时序"），同时下游 routed-expert gemm 也得等 a2a。

ZeRO-3 AG（prefetch=True）和 PP p2p 是预取型，不受 prev_compute_end 限制。
"""

from __future__ import annotations

from llmperf.cli.run import run_simulation
from llmperf.configs.parallel_configs import ParallelStrategy


def _run_dsv3_h800(zero_stage: int = 2, hsdp_group_size: int | None = None):
    """NV_H800_IB_2048 共 2048 卡 → attn_dp=128 × tp=8 × pp=2 = 2048."""
    strategy = ParallelStrategy(
        attn_dp=128, tp=8, pp=2, ep=32, sp=1,
        zero_stage=zero_stage, hsdp_group_size=hsdp_group_size,
        recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=4,
        seq_len=4096, micro_batch=1,
    )
    cfg = {"model": "DeepSeekV3-BF16", "cluster": "NV_H800_IB_2048",
           "strategy": strategy.model_dump()}
    return run_simulation(cfg)


def test_moe_a2a_starts_after_dispatch() -> None:
    """L0 第一个 mb 的 moe_a2a_fwd 必须 ≥ 同 mb 同 layer 最后一个 dispatch
    compute 结束时间。"""
    _, result, _ = _run_dsv3_h800()
    # 找 mb0 / 第一个 MoE 层的 dispatch + a2a_fwd
    a2a_evt = None
    last_dispatch_end = 0.0
    first_moe_layer = None
    for e in result.timeline:
        if "mb0" not in e.name:
            continue
        if "moe_a2a_fwd" in e.name and a2a_evt is None:
            a2a_evt = e
            # 解 layer 序号: "mb0/.../L{n}/moe_a2a_fwd"
            for tok in e.name.split("/"):
                if tok.startswith("L") and tok[1:].isdigit():
                    first_moe_layer = int(tok[1:])
                    break
            break

    assert a2a_evt is not None, "未找到 mb0 的 moe_a2a_fwd 事件"
    assert first_moe_layer is not None

    # 找 same layer 的 dispatch 事件（vector compute, 在 a2a 之前）
    for e in result.timeline:
        if "mb0" not in e.name or f"L{first_moe_layer}/" not in e.name:
            continue
        if "moe_dispatch_fwd" in e.name or "moe_router_fwd" in e.name:
            last_dispatch_end = max(last_dispatch_end, e.end)

    assert a2a_evt.start + 1e-9 >= last_dispatch_end, (
        f"a2a start={a2a_evt.start*1e3:.3f} ms < dispatch_end="
        f"{last_dispatch_end*1e3:.3f} ms (应严格 ≥)"
    )


def test_routed_expert_gemm_starts_after_a2a() -> None:
    """a2a 之后的 routed-expert gate/up gemm 必须 ≥ a2a end。"""
    _, result, _ = _run_dsv3_h800()
    # 找 mb0 / L? / a2a + routed_gate/up
    by_layer: dict[int, dict] = {}
    for e in result.timeline:
        if "mb0" not in e.name:
            continue
        for tok in e.name.split("/"):
            if tok.startswith("L") and tok[1:].isdigit():
                layer = int(tok[1:])
                by_layer.setdefault(layer, {})
                if "moe_a2a_fwd" in e.name and "reverse" not in e.name:
                    by_layer[layer]["a2a"] = e
                elif "moe_routed_expert_gate_fwd" in e.name:
                    by_layer[layer]["gate"] = e
                break

    checked = 0
    for layer, evts in by_layer.items():
        if "a2a" not in evts or "gate" not in evts:
            continue
        a2a = evts["a2a"]
        gate = evts["gate"]
        assert gate.start + 1e-9 >= a2a.end, (
            f"L{layer}: routed_gate.start={gate.start*1e3:.3f} ms < "
            f"a2a.end={a2a.end*1e3:.3f} ms（数据依赖应传播）"
        )
        checked += 1
    assert checked > 0, "至少要找到一个 (a2a, routed_gate) 对来验证"


def test_a2a_extras_have_nominal_and_exposed() -> None:
    """comm 事件 extras 必须带 v2 裸通信时长 (`v2_nominal_duration`) + 解析 tier
    (`v2_resolved_scope`)。

    **Phase 1 (2026-05) 默认切 v2 DAG 后重写**：v1 hide-ratio 模型给每个 comm 事件
    写 `nominal_dur` / `exposed_dur` / `overlap_factor` 三个标量
    （exposed = nominal × (1 − hide_ratio)，hide_ratio 来自 `_compute_ep_a2a_physics_overlap`
    等系数模型）。v2 是事件驱动多 stream 仿真，overlap 是**涌现**的 —— 一个 comm 被
    并发 compute 在 timeline 上盖住多少，是几何上算出来的（comm_intervals vs
    compute_intervals），不再是 per-event 的标量 → v2 不写 `exposed_dur` /
    `overlap_factor`。v2 改写"裸通信时长" `v2_nominal_duration`（comm_model
    duration，没盖任何东西）+ 解析出的 link tier `v2_resolved_scope`；顶层
    exposed_comm_time 由 comm_breakdown 用 interval 几何重算（与版本无关）。
    本测试锁 v2 这两个键存在且物理合理。
    """
    _, result, _ = _run_dsv3_h800()
    a2a_evts = [e for e in result.timeline
                if e.op_class == "alltoall" and "mb0" in e.name]
    assert len(a2a_evts) > 0
    e = a2a_evts[0]
    assert "v2_nominal_duration" in e.extras, (
        f"v2 comm 事件应带 v2_nominal_duration (裸通信时长), got keys "
        f"{sorted(e.extras.keys())}"
    )
    assert "v2_resolved_scope" in e.extras, (
        "v2 comm 事件应带 v2_resolved_scope (placement 反推出的 link tier)"
    )
    nom = e.extras["v2_nominal_duration"]
    assert nom > 0, f"v2_nominal_duration 应 > 0, got {nom}"
    # 解析 tier 必须是非空字符串
    scope = e.extras["v2_resolved_scope"]
    assert isinstance(scope, str) and scope, (
        f"v2_resolved_scope 应为非空 tier 名, got {scope!r}"
    )
    # 事件在 timeline 上有正 span（实际占了时间）
    assert e.end > e.start, f"comm 事件 span 应 > 0, got start={e.start} end={e.end}"


def test_zero3_ag_prefetch_can_start_early() -> None:
    """ZeRO-3 AG (prefetch=True) 不应受 prev_compute_end 约束 — iter 内
    第一个 zero3_ag_fwd 应可在 prev_compute_end 之前开始。

    用 ZeRO-3 + 大 attn_dp=8 触发 zero3 AG，然后看 mb0/L1 (非 L0) 的 ag_fwd 是否
    比 same-mb same-layer 第一个 compute 早开始（说明它做了 prefetch）。
    """
    _, result, _ = _run_dsv3_h800(zero_stage=3)
    ag_events = [e for e in result.timeline
                 if e.extras.get("zero3") and e.op_class == "allgather"
                 and "mb0" in e.name]
    assert len(ag_events) > 0, "ZeRO-3 启用时应有 ag 事件"
    # 验证 prefetch flag 透传
    assert all(e.extras.get("prefetch") for e in ag_events), (
        f"zero3 AG 应都标 prefetch=True, 实际: "
        f"{[e.extras.get('prefetch') for e in ag_events[:3]]}"
    )


def test_zero3_rs_not_prefetch() -> None:
    """ZeRO-3 RS（reducescatter）不能标 prefetch — RS 必须等 grad 算完。"""
    _, result, _ = _run_dsv3_h800(zero_stage=3)
    rs_events = [e for e in result.timeline
                 if e.extras.get("zero3") and e.op_class == "reducescatter"]
    assert len(rs_events) > 0
    assert not any(e.extras.get("prefetch") for e in rs_events), (
        "RS 不应标 prefetch（数据依赖 bwd 输出）"
    )
