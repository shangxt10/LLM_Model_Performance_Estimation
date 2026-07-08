"""straggler tax (cluster-level 千卡级慢卡惩罚) 单测。

简述: outer schedule 默认对 iter_time 加千卡级慢卡惩罚
(design §1.5: tax = 0.03 + log10(n_gpus) × 0.015), 让 v2 iter 暴露真实物理
(否则 iter 偏短 → MFU 偏高 ~9%)。

锁定:
1. `_apply_straggler_tax_v2` 公式 = 0.03 + log10(n_gpus) × 0.015（沿用原始设计，见 simulator.md §1.5）
2. `simulate_v2_pipelined` 默认 apply (enable_straggler_tax=True)
3. tax 只在 outer entry 一次 (pp=1 / pp>1 都 cover), 不在 inner run_dag double-apply
4. iter 变大 → MFU 变小 (helps mfu_6N <= 1.0 sanity)
"""

from __future__ import annotations

import math

import pytest


def _mk_result(iter_p50: float):
    """构造最小 SimulationResult (所有 required 字段)。"""
    from llmperf.core.sim_result import SimulationResult
    return SimulationResult(
        iter_time_p50=iter_p50,
        iter_time_p95=iter_p50 * 1.1,
        timeline=[],
        breakdown={},
        bottleneck_class="compute_tc",
        total_useful_flops=1e15,
        total_hw_flops=1e15,
        total_mem_bytes=1e12,
        total_comm_time=0.0,
        bubble_time=0.0,
        confidence="medium",
    )


class TestStragglerTaxFormula:
    """`_apply_straggler_tax_v2` 公式 = v1 `Simulator._straggler_tax`。"""

    def test_formula_matches_v1(self) -> None:
        from llmperf.core.sim_result import SimulationResult
        from llmperf.core.outer_schedule import _apply_straggler_tax_v2

        # v1 公式: 0.03 + log10(n) × 0.015
        for n in [8, 64, 1024, 8192]:
            expected_tax = 0.03 + math.log10(n) * 0.015
            r = _mk_result(iter_p50=1.0)
            _apply_straggler_tax_v2(r, n_gpus=n)
            assert r.iter_time_p50 == pytest.approx(1.0 * (1 + expected_tax), rel=1e-9), (
                f"n={n}: tax 公式跟 v1 不一致"
            )
            assert r.breakdown["straggler_tax_frac"] == pytest.approx(expected_tax, rel=1e-9)

    def test_8192_gpu_tax_is_8_87_pct(self) -> None:
        """8192-GPU 集群 tax ≈ 8.87% (跟 mfu.py 注释一致)。"""
        from llmperf.core.sim_result import SimulationResult
        from llmperf.core.outer_schedule import _apply_straggler_tax_v2

        r = _mk_result(iter_p50=1.0)
        _apply_straggler_tax_v2(r, n_gpus=8192)
        assert r.breakdown["straggler_tax_frac"] == pytest.approx(0.0887, abs=1e-4)

    def test_zero_iter_no_crash(self) -> None:
        """iter_time=0 (OOM partial) 不崩。"""
        from llmperf.core.sim_result import SimulationResult
        from llmperf.core.outer_schedule import _apply_straggler_tax_v2

        r = _mk_result(iter_p50=0.0)
        _apply_straggler_tax_v2(r, n_gpus=8192)  # 不 raise
        assert r.iter_time_p50 == 0.0


class TestStragglerTaxEndToEnd:
    """simulate_v2_pipelined 默认 apply tax; on/off 差 = tax frac。"""

    def _run(self, enable_tax: bool, pp: int = 1):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.configs.parallel_configs import ParallelStrategy
        from llmperf.core.outer_schedule import simulate_v2_pipelined
        from llmperf.core.simulator_dag import V2RunOptions

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        if pp == 1:
            strategy = ParallelStrategy(
                attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
                zero_stage=3, recompute="selective", amp_dtype="fp8",
                pp_schedule="dualpipe", num_microbatches=1, seq_len=4096, micro_batch=1,
                attn_tp=1, moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1,
            )
        else:
            strategy = ParallelStrategy(
                attn_dp=1024, tp=1, pp=8, ep=128, sp=1,
                zero_stage=1, recompute="sublayer", amp_dtype="fp8",
                pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
                attn_tp=1, moe_tp=1, moe_ep=128, moe_shared_tp=1, dense_ffn_tp=1,
            )
        opts = V2RunOptions(enable_straggler_tax=enable_tax)
        return simulate_v2_pipelined(model, cluster, strategy, opts=opts), cluster

    def test_pp1_tax_default_on(self) -> None:
        """pp=1 默认 apply tax: iter ON > iter OFF。"""
        res_on, cluster = self._run(enable_tax=True, pp=1)
        res_off, _ = self._run(enable_tax=False, pp=1)
        expected = 0.03 + math.log10(cluster.total_gpus) * 0.015
        ratio = res_on.iter_time_p50 / res_off.iter_time_p50
        assert ratio == pytest.approx(1 + expected, rel=1e-3), (
            f"pp=1 tax ratio {ratio:.4f} != {1+expected:.4f}"
        )
        assert res_on.breakdown.get("straggler", 0) > 0

    def test_pp8_tax_default_on(self) -> None:
        """pp>1 路径也 apply tax (outer entry 一次)。"""
        res_on, cluster = self._run(enable_tax=True, pp=8)
        res_off, _ = self._run(enable_tax=False, pp=8)
        expected = 0.03 + math.log10(cluster.total_gpus) * 0.015
        ratio = res_on.iter_time_p50 / res_off.iter_time_p50
        assert ratio == pytest.approx(1 + expected, rel=1e-3), (
            f"pp=8 tax ratio {ratio:.4f} != {1+expected:.4f}"
        )

    def test_tax_default_is_on(self) -> None:
        """V2RunOptions 默认 enable_straggler_tax=True (跟 v1 默认行为一致)。"""
        from llmperf.core.simulator_dag import V2RunOptions
        assert V2RunOptions().enable_straggler_tax is True
