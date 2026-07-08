"""ModelConfig.moe_imbalance 单元测试。

不变式（物理守恒）：
1. moe_imbalance > 0 → routed expert gemm duration ∝ (1+imbalance)，a2a bytes 同样
2. cluster MFU 因 iter_time 变长而下降，但 total useful flops 保持不变（总工作量守恒）
3. per-op realized MFU = configured_util / (1+imbalance)，反映 slowest rank 让其他 ranks 空等
"""

from __future__ import annotations

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY

DEEPSEEK_V3 = MODEL_REGISTRY["DeepSeekV3-BF16"]   # legacy alias (F 清理)


def _run(imb: float):
    """跑 DSV3 × Ascend_950DT_8192 pp=1，返回 (sim, m, model)。"""
    patched = DEEPSEEK_V3.model_copy(update={"moe_imbalance": imb})
    orig = MODEL_REGISTRY["DeepSeekV3-BF16"]
    MODEL_REGISTRY["DeepSeekV3-BF16"] = patched
    try:
        cfg = dict(
            model="DeepSeekV3-BF16", cluster="Ascend_950DT_8192",
            strategy=dict(
                attn_dp=8192, tp=1, pp=1, sp=1, ep=256,
                attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
                zero_stage=2, recompute="sublayer", amp_dtype="bf16",
                pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
            ),
        )
        return run_simulation(cfg)
    finally:
        MODEL_REGISTRY["DeepSeekV3-BF16"] = orig


def _routed_gate_dur(sim) -> float:
    for e in sim.timeline:
        if "L3/moe_routed_expert_gate_fwd" in e.name:
            return e.end - e.start
    raise AssertionError("L3/moe_routed_expert_gate_fwd not found")


def _a2a_dur(sim) -> float:
    for e in sim.timeline:
        if "L3/moe_a2a_fwd" in e.name:
            return e.end - e.start
    raise AssertionError("L3/moe_a2a_fwd not found")


def _total_useful_flops(sim, strategy_attn_dp: int) -> float:
    """所有 matmul events 的 cluster useful flops 总和。"""
    matmul = {"gemm", "lm_head", "flash_attn", "mla_attn"}
    s = 0.0
    rank_mult = strategy_attn_dp  # tp=1, sp=1 in our test config
    for e in sim.timeline:
        if e.node_type != "compute" or e.op_class not in matmul:
            continue
        if e.phase == "recompute":
            continue
        rep = max(1, int(e.extras.get("replication", 1)))
        s += e.flops_useful * rank_mult / rep
    return s


def test_default_imbalance_zero_preserves_behavior() -> None:
    """moe_imbalance=0.0（默认）== 旧行为，向后兼容。"""
    _, sim0, m0 = _run(0.0)
    # Just sanity: simulation runs, MFU 合理范围
    assert 0.4 < m0.mfu < 0.95
    assert sim0.iter_time > 0


def test_imbalance_grows_routed_gemm_duration() -> None:
    """imbalance=0.20 → routed gemm 慢 20%。"""
    _, sim0, _ = _run(0.0)
    _, sim20, _ = _run(0.20)
    d0 = _routed_gate_dur(sim0)
    d20 = _routed_gate_dur(sim20)
    ratio = d20 / d0
    assert abs(ratio - 1.20) < 1e-3, f"imbalance=0.20 应让 routed gemm 慢 1.2×，实测 {ratio:.4f}"


def test_imbalance_grows_a2a_duration() -> None:
    """imbalance=0.30 → a2a 变慢。

    精确比例不会恰好是 1.30：两个效应叠加：
    1. comm_model latency 项 (`α + bytes/BW`) → 让 ratio < 1.30（稀释）
    2. 新物理 overlap (dispatch_hide = shared / dispatch)：imbalance 让 dispatch
       变大，hide ratio 下降 → exposed time 放大 > 1.30（dispatch_hide 下降的
       次级效应）

    所以 ratio 范围 [1.10, 1.70]，主要由这两个反向效应平衡：
    - 短消息 (latency 主导) → ratio 偏小
    - 大消息 + 小 shared_expert/dispatch 比 → ratio 偏大
    """
    _, sim0, _ = _run(0.0)
    _, sim30, _ = _run(0.30)
    a0 = _a2a_dur(sim0)
    a30 = _a2a_dur(sim30)
    ratio = a30 / a0
    assert 1.10 < ratio < 1.70, (
        f"imbalance=0.30 应让 a2a 变慢，实测 ratio={ratio:.4f}（合理区间 1.10-1.70）"
    )


def test_cluster_total_useful_flops_conserved() -> None:
    """imbalance 只是 token 在 expert 间重新分布，总 cluster matmul flops 不变。"""
    _, sim0, _ = _run(0.0)
    _, sim20, _ = _run(0.20)
    _, sim50, _ = _run(0.50)
    f0 = _total_useful_flops(sim0, 8192)
    f20 = _total_useful_flops(sim20, 8192)
    f50 = _total_useful_flops(sim50, 8192)
    # 总工作量守恒（误差 < 0.5%，浮点累积）
    assert abs(f20 - f0) / f0 < 5e-3, (
        f"imbalance=0.20 总 flops 不应变化大于 0.5%，实测 {(f20-f0)/f0*100:.3f}%"
    )
    assert abs(f50 - f0) / f0 < 5e-3, (
        f"imbalance=0.50 总 flops 不应变化大于 0.5%，实测 {(f50-f0)/f0*100:.3f}%"
    )


def test_mfu_drops_with_imbalance() -> None:
    """因 iter_time 变长 + total flops 守恒 → MFU 必须随 imbalance 单调下降。"""
    mfus = []
    for imb in [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]:
        _, _, m = _run(imb)
        mfus.append(m.mfu)
    for i in range(len(mfus) - 1):
        assert mfus[i] >= mfus[i + 1], (
            f"imb={i} MFU={mfus[i]*100:.2f}% 应 ≥ "
            f"imb={i+1} MFU={mfus[i+1]*100:.2f}%（MFU 应单调下降）"
        )


def test_mfu_matches_work_conservation_law() -> None:
    """精确公式：MFU(imb) = MFU(0) × iter_time(0) / iter_time(imb)。

    总工作守恒下，MFU 分子不变，分母 = peak × iter_time。
    """
    _, sim0, m0 = _run(0.0)
    for imb in [0.10, 0.20, 0.50]:
        _, sim, m = _run(imb)
        expected = m0.mfu * sim0.iter_time / sim.iter_time
        diff_pp = abs(m.mfu - expected) * 100
        assert diff_pp < 0.05, (
            f"imb={imb}: MFU={m.mfu*100:.4f}%, expected={expected*100:.4f}%, "
            f"diff={diff_pp:.4f}pp（应 < 0.05pp）"
        )


def test_capacity_factor_overrides_smaller_imbalance() -> None:
    """capacity_factor > 1 + moe_imbalance → cap 是上限，imbalance 无效。

    例：cap=1.25, imbalance=0.10 → eff_cap = max(1.25, 1.10) = 1.25
    """
    patched = DEEPSEEK_V3.model_copy(update={
        "capacity_factor": 1.25,
        "moe_imbalance": 0.10,
    })
    orig = MODEL_REGISTRY["DeepSeekV3-BF16"]
    MODEL_REGISTRY["DeepSeekV3-BF16"] = patched
    try:
        cfg = dict(
            model="DeepSeekV3-BF16", cluster="Ascend_950DT_8192",
            strategy=dict(
                attn_dp=8192, tp=1, pp=1, sp=1, ep=256,
                attn_tp=1, moe_tp=1, moe_ep=256, dense_ffn_tp=1, moe_shared_tp=1,
                zero_stage=2, recompute="sublayer", amp_dtype="bf16",
                pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
            ),
        )
        _, sim_cap125, _ = run_simulation(cfg)

        # 对比 cap=1.0, imbalance=0.25 (eff_cap 同为 1.25)
        patched2 = DEEPSEEK_V3.model_copy(update={
            "capacity_factor": 1.0,
            "moe_imbalance": 0.25,
        })
        MODEL_REGISTRY["DeepSeekV3-BF16"] = patched2
        _, sim_imb25, _ = run_simulation(cfg)

        # routed gemm duration 应一致（两种配置 eff_cap 都是 1.25）
        d1 = _routed_gate_dur(sim_cap125)
        d2 = _routed_gate_dur(sim_imb25)
        assert abs(d1 - d2) / d1 < 1e-3, (
            f"cap=1.25 imb=0.10 vs cap=1.0 imb=0.25 routed gemm 应同时长（eff=1.25），"
            f"实测 {d1*1000:.3f} vs {d2*1000:.3f}"
        )
    finally:
        MODEL_REGISTRY["DeepSeekV3-BF16"] = orig
