"""DSV3 paper preset 一致性 smoke test。

`deepseekv3_h800x2048_paper.yaml` 用 DeepSeekV3-Paper + amp_dtype=fp8（跟 DSV3
paper §3.3 实际混合精度一致），而 `deepseekv3_h800x2048.yaml` 用 DeepSeekV3-BF16
+ amp_dtype=bf16（对照组）。两者**架构相同但精度不同**，FP8 应比 BF16 端到端快
~1.4-1.6×（DSV3 paper / TorchTitan blog / NVIDIA TE 实测一致）。

且 mfu_bf16 应跟 mfu_6N_bf16 接近（commit 3 修了 over-count；同质场景
replication=1 所以本来就接近，主要差距是 attention/lm_head 这些 6N 没算的部分）。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from llmperf.cli.run import run_simulation

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_paper_yaml_validates_and_runs() -> None:
    cfg = yaml.safe_load((EXAMPLES / "deepseekv3_h800x2048_paper.yaml").read_text(encoding="utf-8"))
    val, result, metrics = run_simulation(cfg)
    print(
        f"\nDSV3-Paper (FP8) on H800×2048:"
        f"\n  iter_time   P50={metrics.iter_time*1000:.1f} ms"
        f"\n  MFU BF16    explicit={metrics.mfu_bf16*100:.2f}%"
        f"  6N={metrics.mfu_6N_bf16*100:.2f}%"
        f"\n  memory      {val.memory.total/1e9:.1f} GB ({val.memory_status})"
    )
    assert val.legal, val.reasons
    # paper 配置 + DualPipe + B/W stuffing + FP8 → mfu_bf16 高（理想化调度）。
    # **VVVV 修 (2026-05-29)**：v2 outer-loop 改用「隔离单方向 span」(fwd-only /
    # bwd-only 子图各自单独仿真) 算 ramp / cooldown / t_pair_window，去掉 single-mb
    # inner DAG 里 per-iteration grad-sync 对 fwd phase 的跨 phase 污染（之前 contended
    # span 把 grad-sync 抢带宽算进 fwd → 高估互相拖慢 → 系统性低估 DualPipe 效率）。
    # DualPipe 的双向 overlap 因此被充分计入，理想化 FP8 mfu_bf16 升到 ~71%。区间从
    # v1 时代 [25%, 65%] 按 v2 实测重标到 [30%, 80%]（plan W5 golden 重校准）。
    assert 0.30 <= metrics.mfu_bf16 <= 0.80, (
        f"FP8 paper preset 的 mfu_bf16 {metrics.mfu_bf16*100:.2f}% 漂出 [30%, 80%] 区间"
    )
    # 同质 (component_tp == tp): replication=1, 无 over-count.
    # mfu_bf16 (cube/FA) vs mfu_6N (active param × tokens): 后者只算 gemm，
    # 前者也包括 FA quadratic + lm_head 等。预期接近 ±25pp。
    diff_pp = abs(metrics.mfu_6N_bf16 - metrics.mfu_bf16) * 100
    assert diff_pp <= 25, (
        f"mfu_bf16 ({metrics.mfu_bf16*100:.1f}%) vs mfu_6N "
        f"({metrics.mfu_6N_bf16*100:.1f}%) 差 {diff_pp:.1f}pp 超阈值 25pp"
    )


def test_paper_yaml_fp8_faster_than_bf16() -> None:
    """Paper YAML 用 FP8 mixed-precision；legacy YAML 用 BF16。FP8 应当端到端
    比 BF16 快 ~1.3-1.7× (DSV3 paper §3.3 + TorchTitan blog "+41%" 实测)。
    这是新 paper_amp_dtype 分裂后两个 variant 的核心物理对比 invariant。"""
    cfg_bf16 = yaml.safe_load((EXAMPLES / "deepseekv3_h800x2048.yaml").read_text(encoding="utf-8"))
    cfg_fp8 = yaml.safe_load((EXAMPLES / "deepseekv3_h800x2048_paper.yaml").read_text(encoding="utf-8"))
    _, _, m_bf16 = run_simulation(cfg_bf16)
    _, _, m_fp8 = run_simulation(cfg_fp8)
    speedup = m_bf16.iter_time / m_fp8.iter_time
    print(
        f"\nDSV3 BF16 vs FP8 (paper) on H800×2048:"
        f"\n  BF16 iter={m_bf16.iter_time*1e3:.0f}ms  MFU_bf16={m_bf16.mfu_bf16*100:.2f}%"
        f"\n  FP8  iter={m_fp8.iter_time*1e3:.0f}ms  MFU_bf16={m_fp8.mfu_bf16*100:.2f}%"
        f"\n  speedup = {speedup:.2f}×"
    )
    assert 1.25 <= speedup <= 1.75, (
        f"FP8 加速 {speedup:.2f}x 漂出 [1.25, 1.75] 物理区间。"
        "DSV3 paper §3.3 / TorchTitan blog 实测 1.4-1.6×，模型应当一致。"
    )
