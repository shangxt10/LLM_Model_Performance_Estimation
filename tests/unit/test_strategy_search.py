"""Tests for the auto-pick strategy heuristic (doc/modeling/parallel_strategy.md §5.2)."""

from __future__ import annotations

# **F (2026-05) 清理**: cluster/model 改 yaml-loaded REGISTRY (E1 后), 不再直 import
# Python 实例。 H100_8GPU / LLAMA3_8B 仍是 Python test fixture (未入 yaml)。
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, H100_8GPU
from llmperf.configs.model_configs import LLAMA3_8B, MODEL_REGISTRY

H800_2048_IB = CLUSTER_REGISTRY["NV_H800_IB_2048"]
DEEPSEEK_V3_BF16 = MODEL_REGISTRY["DeepSeekV3-BF16"]
DEEPSEEK_V3_PAPER = MODEL_REGISTRY["DeepSeekV3-Paper"]
DEEPSEEK_V3 = DEEPSEEK_V3_BF16   # legacy alias name
from llmperf.core.strategy_search import auto_pick


def test_auto_pick_dense_h100_8gpu_uses_tp_only() -> None:
    auto = auto_pick(LLAMA3_8B, H100_8GPU)
    s = auto.strategy
    assert s.tp * s.pp * s.attn_dp * s.sp == H100_8GPU.total_dies
    # No PP for single-node clusters
    assert s.pp == 1


def test_auto_pick_deepseek_h800_2048_uses_pp_and_ep() -> None:
    auto = auto_pick(DEEPSEEK_V3, H800_2048_IB)
    s = auto.strategy
    assert s.tp * s.pp * s.attn_dp * s.sp == H800_2048_IB.total_dies
    assert s.pp > 1, "multi-node DeepSeek should use PP"
    assert s.ep is not None and s.ep > 1, "MoE should activate EP"
    # **PP 只留 DualPipe-V (2026-05-29)**: pp>1 一律 dualpipe_v (其余 schedule
    # auto-pick 不再选; 闭式公式仍保留作 fallback)。
    assert s.pp_schedule == "dualpipe_v"


def test_auto_pick_uses_paper_amp_dtype_when_set() -> None:
    """auto_pick uses model.paper_amp_dtype as the strategy amp_dtype default:
    - DeepSeekV3-Paper has paper_amp_dtype="fp8" → fp8
    - DeepSeekV3-BF16 has paper_amp_dtype="bf16" → bf16
    - DEEPSEEK_V3 module alias → DEEPSEEK_V3_BF16 → bf16
    - Llama (no paper_amp_dtype set) → fallback bf16
    """
    auto_paper = auto_pick(DEEPSEEK_V3_PAPER, H800_2048_IB)
    assert auto_paper.strategy.amp_dtype == "fp8", (
        f"DeepSeekV3-Paper should pick paper precision fp8, got {auto_paper.strategy.amp_dtype}"
    )
    auto_bf16 = auto_pick(DEEPSEEK_V3_BF16, H800_2048_IB)
    assert auto_bf16.strategy.amp_dtype == "bf16"
    # 模块级 DEEPSEEK_V3 alias 现在指向 -BF16（不在 registry，仅 import 用）
    auto_alias = auto_pick(DEEPSEEK_V3, H800_2048_IB)
    assert auto_alias.strategy.amp_dtype == "bf16"
    auto2 = auto_pick(LLAMA3_8B, H100_8GPU)
    assert auto2.strategy.amp_dtype == "bf16"  # no paper_amp_dtype set → fallback
