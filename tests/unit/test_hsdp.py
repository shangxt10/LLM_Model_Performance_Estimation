"""HSDP (Hybrid Sharded Data Parallel) — FSDP intra-group + DDP cross-group。

验证：
- HSDP 仅在 ZeRO-3 启用（validator）
- HSDP group 必须整除 dp（validator）
- HSDP layer AG/RS 用 group_size 而非 dp（comm 减小）
- HSDP iter 末新增 cross-group AR
- 1F1B 调度下 HSDP g=8 比纯 FSDP iter 显著更短（≥ 20%）
"""

from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.parallel_configs import ParallelStrategy


def _strategy_with_hsdp(hsdp_group_size: int | None) -> ParallelStrategy:
    return ParallelStrategy(
        attn_dp=128, tp=8, pp=2, ep=64, sp=1,
        zero_stage=3, hsdp_group_size=hsdp_group_size,
        recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=16,
        seq_len=4096, micro_batch=1,
    )


def _run(strategy: ParallelStrategy):
    cfg = {"model": "DeepSeekV3-BF16", "cluster": "NV_H800_IB_2048",
           "strategy": strategy.model_dump()}
    return run_simulation(cfg)


def test_hsdp_validator_requires_zero3() -> None:
    with pytest.raises(Exception, match="HSDP only meaningful with ZeRO-3"):
        ParallelStrategy(
            attn_dp=128, tp=8, pp=2, ep=64, sp=1,
            zero_stage=2, hsdp_group_size=8,
            amp_dtype="bf16", pp_schedule="1f1b",
            num_microbatches=16, seq_len=4096, micro_batch=1,
        )


def test_hsdp_validator_requires_divides_dp() -> None:
    with pytest.raises(Exception, match="must be divisible"):
        ParallelStrategy(
            attn_dp=10, tp=1, pp=1, ep=None, sp=1,
            zero_stage=3, hsdp_group_size=3,  # 10 % 3 != 0
            amp_dtype="bf16", pp_schedule="1f1b",
            num_microbatches=2, seq_len=4096, micro_batch=1,
        )


def test_hsdp_layer_ag_uses_group_size() -> None:
    """HSDP 模式下 layer AG/RS 的 n_ranks = hsdp_group_size。"""
    _, result, _ = _run(_strategy_with_hsdp(8))
    ag_events = [e for e in result.timeline
                 if e.extras.get("zero3") and e.op_class == "allgather"]
    # 所有 ZeRO-3 AG 应都用 group_size=8
    assert len(ag_events) > 0
    assert all(e.extras.get("n_ranks") == 8 for e in ag_events), (
        f"HSDP AG 事件 n_ranks 应该全是 8，实际: "
        f"{[e.extras.get('n_ranks') for e in ag_events[:5]]}"
    )


def test_hsdp_xgroup_ar_emitted() -> None:
    """HSDP 启用时，iter 末追加 hsdp_xgroup_grad_allreduce。"""
    _, result, _ = _run(_strategy_with_hsdp(8))
    xgroup = [e for e in result.timeline if e.extras.get("hsdp_xgroup")]
    assert len(xgroup) > 0, "HSDP 应该有 xgroup AR 事件"


def test_hsdp_g8_within_10pct_of_pure_fsdp() -> None:
    """1F1B 下 HSDP group=8 跟 pure FSDP iter 时间在 ±10% 以内。

    历史阈值 ≥ 1.03×（HSDP 至少快 3%）来自 simulator AG/RS 只走 ring 没 hier
    的旧建模——那时 pure FSDP 对 layer AG/RS 跨 IB 全 bytes 传，HSDP intra-node
    AG 快 5-20×，HSDP 总耗时显著低。

    Hierarchical AG/RS（fix simulator-accuracy）后 pure FSDP 也走 hier 算法
    (intra-AG within node + inter-AG across nodes)，IB 上只传 M/inner，速度
    跟 HSDP 接近。HSDP 多出的 cross-group AR 在大模型上可能反而拖慢一些。

    新建模下 HSDP / pure FSDP 速度更多取决于模型 size + 网络速度，不能一刀
    切说 HSDP 一定快。这里改成：两者 iter_time 在 ±10% 以内即认为建模合理。
    HSDP 的主要价值现在是 memory 副本（每 rank 持 1/g param，dp/g 副本），不是速度。
    """
    _, _, m_pure = _run(_strategy_with_hsdp(None))
    _, _, m_hsdp = _run(_strategy_with_hsdp(8))
    speedup = m_pure.iter_time / m_hsdp.iter_time
    assert 0.90 <= speedup <= 1.10, (
        f"HSDP g=8 跟 pure FSDP iter 应在 ±10% 以内，实测 ratio = {speedup:.2f}× "
        f"(pure={m_pure.iter_time*1e3:.0f}ms, hsdp={m_hsdp.iter_time*1e3:.0f}ms)"
    )


def test_no_hsdp_no_xgroup_event() -> None:
    """非 HSDP 模式（hsdp_group_size=None）不应有 xgroup AR 事件。"""
    _, result, _ = _run(_strategy_with_hsdp(None))
    xgroup = [e for e in result.timeline if e.extras.get("hsdp_xgroup")]
    assert len(xgroup) == 0
