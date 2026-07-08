"""`llmperf run` — single-strategy simulation entry point.

Usage:
    uv run llmperf run --config examples/llama3_8b_h100x8.yaml
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import yaml

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.simulator_versions import (
    DEFAULT_VERSION,
    is_v2,
    list_visible_choices,
    resolve_version,
)
from llmperf.core.strategy_validator import validate_strategy
from llmperf.metrics.mfu import compute_metrics


def _compute_memory_tracking_params(model, cluster, strategy) -> tuple[float, int]:
    """**WW + YY + DDD 修 (2026-05-27)**: 算 simulator HBM 容量累加用的 per-layer
    activation。 返回 (per_layer_act, max_concurrent_layers) — 后者 DDD 后基本
    不再用 (取消人为 cap, 让 h2d/d2h 真实模拟 swap), 保留接口兼容。

    数学来源 (跟 `MemoryModel.estimate()` 同口径, memory_model.py:744-802):
    - per_layer_per_mb = bsd × (5 + 10/attn_tp) + bsd × (5 + 14/ffn_tp)
                        ≈ bsd × 34 (tp=1) — Megatron Selective Activation §4
    - × recompute_factor: none/selective=1.0, sublayer=0.6, full=0.15
    - / sp: SP 切 seq dim
    - **YY 修**: × inflight_microbatches (PP 阶梯) —— 把多 mb in-flight 累加
      直接压进 per_layer 系数, 让 single mb simulator 反映 PP 阶梯峰值。
    """
    try:
        from llmperf.models.memory_model import MemoryModel
        bd = MemoryModel(cluster).estimate(model, strategy)
        per_layer = float(bd.activation_per_layer_per_mb_bytes)
        recompute_factor = float(bd.recompute_factor_used)
        sp = max(int(strategy.sp or 1), 1)
        inflight = max(int(bd.inflight_microbatches or 1), 1)
        per_layer_act = per_layer * recompute_factor / sp * inflight
        # DDD: max_concurrent_layers 接口保留, 但已不再用 (cap 取消, h2d/d2h
        # swap 真实模拟自然反映 GPU/host 流动)。 设大值保兼容旧 fallback。
        return per_layer_act, 999_999
    except Exception:   # noqa: BLE001
        return 0.0, 999_999


def run_simulation(cfg: dict[str, Any]):
    """主入口：跑 single-strategy 仿真，返回 (val, result, metrics)。

    cfg["simulator_version"] (可选)，详见 `llmperf.core.simulator_versions`：
      - `"v2_latest"` (**默认且唯一活跃路径**)：当前最准的 DAG-based simulator
      - `"v2"`：alias → `"v2_latest"` (向后兼容旧 YAML/CLI/tests)
      - `"v2_r1_xxxx"` / `"v2_r2_xxxx"`：历史 revision (暂未注册任何 snapshot)
      - `"v1"` (hide-ratio 模型)：**已移除** —— 显式指定会被 `resolve_version`
        拒绝并抛 ValueError。

    cfg["v2_enable_hbm_contention"] (可选)：v2 path 启用 HBM contention fair share
      (plan Phase F MVP)。默认 False 保 Phase B/D 行为。
    """
    model = MODEL_REGISTRY[cfg["model"]]
    # 可选 model 字段覆写（dashboard sidebar 用，例如交互调整 moe_imbalance）
    model_overrides = cfg.get("model_overrides") or {}
    if model_overrides:
        model = model.model_copy(update=model_overrides)
    cluster = CLUSTER_REGISTRY[cfg["cluster"]]
    strategy = ParallelStrategy(**cfg["strategy"])

    val = validate_strategy(model, cluster, strategy)
    if not val.legal:
        raise SystemExit("Strategy invalid:\n  " + "\n  ".join(val.reasons))

    # simulator_version 路由：resolve_version 对 "v1"（已移除）/ 未知版本抛
    # ValueError；返回的 canonical 名当前必为 v2 版本（见下方 if 分支）。
    sim_version_raw = cfg.get("simulator_version", DEFAULT_VERSION)
    sim_version = resolve_version(sim_version_raw)
    if is_v2(sim_version):
        # 当前只有 v2_latest 一份实现; 历史 revision (v2_r1_*/v2_r2_*) 未来
        # 在这里按 sim_version 分支 import 对应的 simulator_dag_rN_xxxx 模块。
        from llmperf.core.outer_schedule import simulate_v2_pipelined
        from llmperf.core.simulator_dag import V2RunOptions

        # **WW 修 (2026-05-27)**: 算 per_layer_activation + max_concurrent_layers
        # 传给 simulator 让 HBM 容量累加用 layer-level (memory_model 物理一致),
        # 而非 op.mem_bytes/3 (528+ fwd op × 各 +200 GB 会累出 2.4 TB 非物理)。
        _per_layer_act, _max_layers = _compute_memory_tracking_params(
            model, cluster, strategy,
        )
        opts = V2RunOptions(
            confidence=val.confidence,
            enable_hbm_contention=bool(cfg.get("v2_enable_hbm_contention", False)),
            fair_share_mode=cfg.get("v2_fair_share_mode", "max_min"),
            per_layer_activation_bytes=_per_layer_act,
            max_concurrent_layers=_max_layers,
            # **EEE-5 修 (2026-05-28)**: per-tensor MemoryObject lifecycle 实验
            # toggle (dashboard sidebar / v2 yaml 设)。 默认 False 走 aggregate
            # bytes 路径; True 走 MemoryPool (跟 PyTorch profiler 粒度一致)。
            enable_memory_lifecycle=bool(cfg.get("v2_enable_memory_lifecycle", False)),
            # **Phase 4/7 (2026-05)**: 真实多 stage pipeline 仿真 (opt-in)。 timeline
            # "PP 流水总览" 视图 (pp>1) 触发 → build_v2_pipeline_dag 真跑跨 stage 流水
            # + per-die 显存。 默认 False 走闭式 bubble 公式 (Phase 8 校准后翻默认)。
            enable_pp_multistage=bool(cfg.get("v2_enable_pp_multistage", False)),
            pp_multistage_window=cfg.get("v2_pp_multistage_window", None),
            # **BBBB 修 (2026-05-28)**: ZeRO-2/3 + attn_dp > 1 时, grad_param_*
            # single die 实际只持 1/attn_dp shard (PyTorch FSDP RS per-bucket 立即切)。
            # simulator 简化为 iter-末单 dp_grad_AR, 不切 grad → 全 layer grad 累
            # GPU 偏大几百×。 传 dp_shard_factor 让 _instantiate_output 在
            # GRAD_SHARD alloc 时缩 size 模拟 RS 立即触发。 z<2 时 = 1.0 (不切)。
            dp_shard_factor=(
                float(strategy.attn_dp) if strategy.zero_stage >= 2 and strategy.attn_dp > 1
                else 1.0
            ),
            # **HHHH-5 修 (2026-05-29)**: multi-mb in-flight fwd activation scale。
            # PP > 1 真实 in-flight 多 mb 同时持 fwd activation, simulator single-mb DAG
            # 只算 1 mb peak → fwd act 偏低。 quick-fix: _instantiate_output ACTIVATION
            # size × inflight_scale (caller 算)。
            # - 1f1b / dualpipe: pp/2 个 mb 同时 (paper §3.4, d+1 activation buffer)
            # - **dualpipe_v: pp/4** (PP-plan Phase 2 修 2026-05-29): cut-in-half 单 stage
            #   activation = (d+1)/2 ≈ dualpipe 的一半 → inflight 取 dualpipe 的一半,
            #   对齐 memory_model V-C (memory_model.py:401 已对 dualpipe_v 减半), 之前两者
            #   都用 pp/2 让 dualpipe_v lifecycle 比公式偏高 ~2×。
            # - 其它 (no PP overlap): 1.0
            # 跟 num_microbatches 无关 — multi-mb 是 PP overlap, 不是 nmb 倍乘。
            # **注**: PP-plan Phase 5 真实多 die 仿真后此标量 hack 作废 (真实在飞自然涌现)。
            inflight_scale=(
                max(1.0, float(strategy.pp) / 4.0)
                if strategy.pp > 1 and strategy.pp_schedule == "dualpipe_v"
                else max(1.0, float(strategy.pp) / 2.0)
                if strategy.pp > 1 and strategy.pp_schedule in ("dualpipe", "1f1b")
                else 1.0
            ),
        )
        # **D25 (2026-05) bug 修**: 之前 pp<=1 走 _sim_v2 (single-mb DAG), 但 nmb>1
        # 时 iter_time 没 × nmb (pp=1 下 nmb 个 mb 串行无 PP overlap) → iter 偏短
        # nmb×, MFU 6N > 100% 物理不可能。 改成始终走 simulate_v2_pipelined, 它
        # 内部正确处理 pp=1 + nmb>1 的 outer scale (新 D25 修法)。
        result = simulate_v2_pipelined(
            model, cluster, strategy, opts=opts,
        )
    else:
        # resolve_version 已保证只返回 v2 版本（v1 已移除、未知版本已抛错）。
        # 这里是 v2-only 不变量的防御性兜底，正常流程不可达。
        raise ValueError(
            f"simulator_version {sim_version!r} 非 v2 路径（v1 已移除）"
        )

    metrics = compute_metrics(result, model, cluster, strategy)
    return val, result, metrics


@click.group()
def cli() -> None:
    """llmperf — analytical LLM training performance simulator."""


@cli.command("run")
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--output", "-o", type=click.Path(dir_okay=False), default=None,
              help="Write result JSON to this path.")
@click.option(
    "--simulator-version", type=click.Choice(list_visible_choices()), default=None,
    help="覆盖 YAML 内 simulator_version (默认 v2_latest，最准最新且唯一活跃路径)。 "
         "v2_latest = DAG-based simulator + placement 修复 + 可选 HBM contention; "
         "v2 = alias → v2_latest; "
         "v2_r1_*/v2_r2_* = 历史 revision (暂未注册)。 "
         "v1 (hide-ratio) 已移除，显式指定会报错。",
)
@click.option(
    "--v2-enable-hbm-contention", is_flag=True, default=False,
    help="v2 系列 simulator 时生效：开 Phase F HBM contention fair share",
)
def run_cmd(
    config: str, output: str | None,
    simulator_version: str | None, v2_enable_hbm_contention: bool,
) -> None:
    """Run a single simulation from YAML config."""
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    # CLI flag 覆盖 YAML（CLI 优先级高）
    if simulator_version is not None:
        cfg["simulator_version"] = simulator_version
    if v2_enable_hbm_contention:
        cfg["v2_enable_hbm_contention"] = True
    val, result, metrics = run_simulation(cfg)

    click.echo(f"=== {cfg['model']} on {cfg['cluster']} ===")
    click.echo(f"strategy:    {cfg['strategy']}")
    # 显示 per-component 并行配置（attn / moe / dense FFN 各自的 TP/EP）
    s = ParallelStrategy(**cfg["strategy"])
    attn_repl = s.attn_replication_factor
    shared_repl = s.moe_shared_replication_factor
    dense_repl = s.dense_ffn_replication_factor
    click.echo(
        f"components:  attn_tp={s.attn_tp}"
        + (f" (replicated {attn_repl}×)" if attn_repl > 1 else "")
        + f", moe_tp={s.moe_tp}, moe_ep={s.moe_ep}"
        + f", moe_shared_tp={s.moe_shared_tp}"
        + (f" (replicated {shared_repl}×)" if shared_repl > 1 else "")
        + f", dense_ffn_tp={s.dense_ffn_tp}"
        + (f" (replicated {dense_repl}×)" if dense_repl > 1 else "")
    )
    click.echo(f"confidence:  {metrics.confidence}")
    click.echo(f"iter_time:   P50 {metrics.iter_time*1000:.2f} ms  P95 {result.iter_time_p95*1000:.2f} ms")
    click.echo("")
    click.echo("MFU (vs active-dtype peak — \"native\" convention):")
    click.echo(f"   explicit:    {metrics.mfu*100:.2f}%")
    click.echo(f"   6N:          {metrics.mfu_6N*100:.2f}%")
    click.echo(f"   HFU:         {metrics.hfu*100:.2f}%")
    click.echo("MFU (vs BF16 peak — paper-compatible convention, e.g. DeepSeek V3):")
    click.echo(f"   explicit:    {metrics.mfu_bf16*100:.2f}%")
    click.echo(f"   6N:          {metrics.mfu_6N_bf16*100:.2f}%")
    click.echo("")
    click.echo(f"MBU:         {metrics.mbu*100:.2f}%")
    click.echo(f"tokens/gpu/s:{metrics.tokens_per_sec_per_gpu:,.0f}  (cluster: {metrics.tokens_per_sec:,.0f}/s)")
    click.echo(f"bottleneck:  {result.bottleneck_class}")
    click.echo(f"bubble:      {result.bubble_time*1000:.2f} ms")
    click.echo("")
    click.echo(f"memory total : {val.memory.total/1e9:.2f} GB ({val.memory_status})")
    click.echo(f"  static     : {val.memory.static_total/1e9:.2f} GB  (params + grad + optim + master)")
    click.echo(f"  runtime    : {val.memory.runtime_total/1e9:.2f} GB  (activation peak + comm + PP buffers)")

    if output:
        out = {
            "metrics": metrics.__dict__,
            "memory": val.memory.__dict__,
            "memory_status": val.memory_status,
            "breakdown": result.breakdown,
            "bottleneck": result.bottleneck_class,
            "iter_time_p50": result.iter_time_p50,
            "iter_time_p95": result.iter_time_p95,
            "bubble_time": result.bubble_time,
        }
        Path(output).write_text(json.dumps(out, indent=2), encoding="utf-8")
        click.echo(f"\nDetailed result written to {output}")


def main() -> None:
    cli(prog_name="llmperf")


if __name__ == "__main__":
    main()
