"""ZeRO-3 应该比 ZeRO-2 通信量大很多（每层 AG×2 + RS）。

实测对 DSV3 / H800x2048 同等策略下 ZeRO-3 的 iter 比 ZeRO-2 慢
1.3-3×（具体倍数取决于带宽 / overlap），通信总耗时 > 1.5× ZeRO-2。
"""

from __future__ import annotations

from llmperf.cli.run import run_simulation


def _run_with_zero(zero_stage: int):
    cfg = {
        "model": "DeepSeekV3-BF16",
        "cluster": "NV_H800_IB_2048",
        "strategy": {
            "attn_dp": 128, "tp": 1, "pp": 16, "ep": 64, "sp": 1,
            "zero_stage": zero_stage, "recompute": "sublayer",
            "amp_dtype": "bf16", "pp_schedule": "dualpipe",
            "micro_batch": 1, "num_microbatches": 32, "seq_len": 4096,
        },
    }
    return run_simulation(cfg)


def test_zero3_has_layer_ag_rs_events() -> None:
    """ZeRO-3 应该产生大量 zero3_ag / zero3_rs 事件；ZeRO-2 不产生。"""
    _, r2, _ = _run_with_zero(2)
    _, r3, _ = _run_with_zero(3)

    z3_events_2 = sum(1 for e in r2.timeline if e.extras.get("zero3"))
    z3_events_3 = sum(1 for e in r3.timeline if e.extras.get("zero3"))

    assert z3_events_2 == 0, "ZeRO-2 不应有 zero3 标记的事件"
    assert z3_events_3 > 0, "ZeRO-3 应注入 layer-by-layer AG/RS 事件"


def test_zero3_iter_slower_than_zero2() -> None:
    """ZeRO-3 iter 应比 ZeRO-2 慢（per-layer AG/RS 的开销）。

    注意：commit 2 修复 _zero3_layer_bytes 用 per-component (moe_ep/moe_tp)
    分片后，DSV3 routed expert 单层 AG bytes 少 ~5×（之前错误地只按 tp 切，
    现在按 moe_ep × moe_tp 切才正确）。所以 ZeRO-3 在 DSV3 + DualPipe 下
    几乎不慢于 ZeRO-2 (1.01×)，阈值改 ≥ 1.0（仍要验证 ZeRO-3 不会变快）。
    """
    _, _, m2 = _run_with_zero(2)
    _, _, m3 = _run_with_zero(3)
    ratio = m3.iter_time / m2.iter_time
    assert ratio >= 1.0, (
        f"ZeRO-3/ZeRO-2 iter 比 = {ratio:.2f}（应 ≥ 1.0；ZeRO-3 不能比 ZeRO-2 快）"
    )


def test_zero3_memory_smaller_than_zero2() -> None:
    """ZeRO-3 把 params 也 shard 了，显存应小于 ZeRO-2。

    PP=16 的 DSV3 单 stage params 仅 ~4 GB（修了 PP 分摊 bug 之后），激活占
    ~24 GB 反而是大头，所以 ZeRO-3 与 ZeRO-2 的显存比≈ 0.87 (省的是 ~4 GB
    params 部分)。阈值定到 < 0.95 验证 ZeRO-3 确实降了显存。
    """
    v2, _, _ = _run_with_zero(2)
    v3, _, _ = _run_with_zero(3)
    assert v3.memory.total < v2.memory.total * 0.95, (
        f"ZeRO-3 显存 {v3.memory.total/1e9:.1f}GB 应 < 95% × ZeRO-2 "
        f"{v2.memory.total/1e9:.1f}GB（PP=16 下激活占大头，ZeRO-3 省的是 params）"
    )
    # 也直接验证 params 真的 shard 了 (~ /dp)
    assert v3.memory.param_bytes < v2.memory.param_bytes / 50, (
        f"ZeRO-3 应 attn_dp={128}× shard params，实测 v3 param={v3.memory.param_bytes/1e6:.1f}MB"
        f" v2 param={v2.memory.param_bytes/1e9:.2f}GB"
    )
