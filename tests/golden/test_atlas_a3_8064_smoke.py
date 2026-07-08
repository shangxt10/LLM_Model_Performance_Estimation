"""昇腾 A3 8064 die 集群 smoke 验证 (DeepSeek V3 BF16，无 FP8)."""

from __future__ import annotations

from pathlib import Path

import yaml

from llmperf.cli.run import run_simulation

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "deepseekv3_atlas_a3_8064.yaml"


def test_atlas_a3_8064_smoke() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    val, result, metrics = run_simulation(cfg)
    print(
        f"\nDeepSeek V3 / Atlas A3 8064:"
        f"\n  iter_time   P50={metrics.iter_time*1000:.1f} ms"
        f"\n  MFU BF16    explicit={metrics.mfu_bf16*100:.1f}%   6N={metrics.mfu_6N_bf16*100:.1f}%"
        f"\n  tokens/gpu/s {metrics.tokens_per_sec_per_gpu:,.0f}"
        f"\n  memory      {val.memory.total/1e9:.1f} GB ({val.memory_status})"
        f"\n  amp_dtype   {cfg['strategy']['amp_dtype']}"
    )
    assert val.legal, val.reasons
    assert metrics.iter_time > 0
    # **Phase 1 (2026-05) 默认切 v2 DAG 后重校准**：此 config 故意激进切分
    # (pp=14 × tp=8 × ep=8, recompute=full) 来塞进 A3 die 64 GB。v2 涌现式 overlap
    # 发现 inner stage 是 **comm-bound** —— MoE alltoall (top_k≈ep → 近 dense
    # all-to-all, 跨 SuperPod RoCE 慢链) ≈636ms 远大于 stage compute ≈93ms, 没有
    # 足够并发 compute 去 hide → comm 暴露 → iter ~45s, MFU ~2%。
    # (v1 hide-ratio 旧模型乐观地把 comm 藏在 compute 后, 给 15-40%; v2 不再假设
    # 可隐藏 → 这正是 v2 vs v1 的核心差异。) 区间放成 comm-bound sanity 带。
    assert 0.01 <= metrics.mfu_bf16 <= 0.08
    assert val.memory_status in ("safe", "swap")
    # 必须 fall back to BF16
    assert cfg['strategy']['amp_dtype'] == "bf16"
