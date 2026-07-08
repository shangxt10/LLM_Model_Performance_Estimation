"""ParallelStrategy 显式 component 字段（attn_tp / moe_tp / moe_ep / ...）.

验证：
- 0 sentinel auto-fill：写 attn_tp=0 / 不写 → 自动填成 global tp
- 显式覆写：attn_tp=1 + tp=8 → 保持 attn_tp=1
- model_dump 完整显示 5 个 component 字段（无 None）
- model_validator 拦不合法配置（不整除 / 超 cap）
- replication_factor 计算
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import LLAMA3_70B, MODEL_REGISTRY

H800_2048_IB = CLUSTER_REGISTRY["NV_H800_IB_2048"]
DEEPSEEK_V3 = MODEL_REGISTRY["DeepSeekV3-BF16"]
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_validator import validate_strategy


def test_default_inheritance() -> None:
    """不写 component 字段 → 自动用 global tp / ep 填."""
    s = ParallelStrategy(attn_dp=8, tp=4, pp=1, ep=2)
    assert s.attn_tp == 4         # 继承 tp
    assert s.moe_tp == 4          # 继承 tp
    assert s.moe_ep == 2          # 继承 ep
    assert s.moe_shared_tp == 4   # 继承 moe_tp
    assert s.dense_ffn_tp == 4    # 继承 tp


def test_explicit_zero_is_auto_fill() -> None:
    """显式 attn_tp=0 等价于不写：auto-fill 成 global tp."""
    s = ParallelStrategy(attn_dp=8, tp=4, pp=1, ep=2, attn_tp=0, moe_tp=0)
    assert s.attn_tp == 4
    assert s.moe_tp == 4


def test_explicit_override() -> None:
    """显式 attn_tp=1, moe_tp=2 → 保持 1, 2 (不被 auto-fill 覆盖)."""
    s = ParallelStrategy(
        attn_dp=8, tp=4, pp=1, ep=2,
        attn_tp=1, moe_tp=2, dense_ffn_tp=4, moe_shared_tp=1,
    )
    assert s.attn_tp == 1
    assert s.moe_tp == 2
    assert s.dense_ffn_tp == 4
    assert s.moe_shared_tp == 1
    assert s.moe_ep == 2          # 继承 ep


def test_model_dump_shows_all_5_fields() -> None:
    """dump 出来 5 个 component 字段都是正整数，无 None."""
    s = ParallelStrategy(attn_dp=8, tp=4, pp=1, ep=2)
    d = s.model_dump()
    assert d["attn_tp"] == 4 and isinstance(d["attn_tp"], int)
    assert d["moe_tp"] == 4 and isinstance(d["moe_tp"], int)
    assert d["moe_ep"] == 2 and isinstance(d["moe_ep"], int)
    assert d["moe_shared_tp"] == 4 and isinstance(d["moe_shared_tp"], int)
    assert d["dense_ffn_tp"] == 4 and isinstance(d["dense_ffn_tp"], int)


def test_validator_attn_tp_must_divide_tp() -> None:
    with pytest.raises(ValidationError, match="attn_tp.*must divide tp"):
        ParallelStrategy(attn_dp=8, tp=8, pp=1, attn_tp=3)


def test_validator_moe_tp_must_divide_tp() -> None:
    with pytest.raises(ValidationError, match="moe_tp.*must divide tp"):
        ParallelStrategy(attn_dp=8, tp=8, pp=1, moe_tp=3)


def test_validator_dense_ffn_tp_must_divide_tp() -> None:
    with pytest.raises(ValidationError, match="dense_ffn_tp.*must divide tp"):
        ParallelStrategy(attn_dp=8, tp=8, pp=1, dense_ffn_tp=3)


def test_validator_moe_ep_must_divide_dp() -> None:
    with pytest.raises(ValidationError, match="moe_ep.*must divide attn_dp"):
        ParallelStrategy(attn_dp=8, tp=1, pp=1, moe_ep=3)


def test_validator_moe_ep_times_moe_tp_le_dp_times_tp() -> None:
    """moe_ep × moe_tp 不能超过 dp × tp 这个 rank space."""
    # attn_dp=2, tp=2 → rank space=4. moe_ep=2 × moe_tp=4 = 8 > 4 → 应失败
    # 但 moe_tp=4 不整除 tp=2，先被 attn_tp/moe_tp 整除性拦住。
    # 用 attn_dp=4, tp=2: rank space=8, moe_ep=4 × moe_tp=4=16 > 8 → 应失败
    # 但 moe_tp=4 不整除 tp=2.
    # 所以构造一个真能触发该约束的：attn_dp=2, tp=4, moe_ep=2, moe_tp=4
    #   → 整除 ok (4|4, 2|2), rank space=8, moe_ep×moe_tp=8 ≤ 8 → pass.
    # attn_dp=2, tp=4, moe_ep=4, moe_tp=4 → moe_ep=4 不整除 attn_dp=2 → 先被另一约束拦
    # 实际上 moe_ep ≤ dp 和 moe_tp ≤ tp 一起约束：moe_ep × moe_tp ≤ dp × tp
    # 总能成立。所以这条约束在 v1 是冗余 invariant。跳过单独测试。
    pytest.skip("moe_ep × moe_tp ≤ dp × tp is implied by moe_ep ≤ dp and moe_tp ≤ tp")


def test_replication_factor() -> None:
    """tp / component_tp = 复制因子."""
    s = ParallelStrategy(attn_dp=8, tp=8, pp=1, ep=8, attn_tp=1, moe_tp=2,
                         dense_ffn_tp=8, moe_shared_tp=1)
    assert s.attn_replication_factor == 8        # 8 / 1
    assert s.dense_ffn_replication_factor == 1   # 8 / 8
    assert s.moe_shared_replication_factor == 8  # 8 / 1


def test_dsv3_paper_config_validates() -> None:
    """DSV3 paper 配置 (tp=1, ep=64) 用新显式字段表达：
    attn_tp=1 + moe_tp=1 + moe_ep=64 + dense_ffn_tp=1 + moe_shared_tp=1.
    所有 component 字段都 = 1（同 global tp=1），等价于旧 yaml 的 tp=1,ep=64.
    """
    s = ParallelStrategy(
        attn_dp=128, tp=1, pp=16, sp=1, ep=64,
        # 显式写出所有 component（即使全部等于 global tp/ep）
        attn_tp=1, moe_tp=1, moe_ep=64, dense_ffn_tp=1, moe_shared_tp=1,
        zero_stage=2, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096,
    )
    val = validate_strategy(DEEPSEEK_V3, H800_2048_IB, s)
    assert val.legal, val.reasons
    # 同质场景：所有复制因子 = 1
    assert s.attn_replication_factor == 1
    assert s.dense_ffn_replication_factor == 1
    assert s.moe_shared_replication_factor == 1


def test_validator_attn_tp_exceeds_heads() -> None:
    """attn_tp 超过 num_attention_heads/num_kv_heads → reasons."""
    s = ParallelStrategy(attn_dp=1, tp=128, pp=1, attn_tp=128)
    # Llama-3-70B kv heads = 8，超过会 fail
    val = validate_strategy(LLAMA3_70B, H800_2048_IB, s)
    # 此处肯定 fail（cluster size 不匹配也算）；只看 attn_tp 部分
    assert any("attn_tp" in r and "exceeds" in r for r in val.reasons), val.reasons


def test_validator_dense_ffn_tp_must_divide_ffn_hidden() -> None:
    """dense_ffn_tp=3 不整除 Llama 70B ffn_hidden_size=28672."""
    # Llama 70B ffn_hidden_size = 28672 = 2^12 × 7. 3 不整除 → 应 fail
    s = ParallelStrategy(attn_dp=1, tp=3, pp=1, dense_ffn_tp=3)
    val = validate_strategy(LLAMA3_70B, H800_2048_IB, s)
    assert any("dense_ffn_tp" in r for r in val.reasons), val.reasons


# ─── attn_dp / moe_dp（per-component DP）────────────────────────────────────


def test_attn_dp_moe_dp_default_inheritance_dsv3() -> None:
    """DSV3 paper 风格：attn_dp=128 + moe_ep=64 → 自动派生 attn_dp=128, moe_dp=2."""
    s = ParallelStrategy(attn_dp=128, tp=1, pp=16, ep=64)
    assert s.attn_dp == 128                  # = dp（attention 跨整 tile）
    assert s.moe_dp == 2                     # = dp / moe_ep
    assert s.moe_dp * s.moe_ep == s.attn_dp  # consistency


def test_attn_dp_moe_dp_explicit_override() -> None:
    """显式 attn_dp / moe_dp 一致：通过；不一致：fail。"""
    # 一致
    s = ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, moe_dp=2,
    )
    assert s.attn_dp == 128 and s.moe_dp == 2

    # 不一致
    with pytest.raises(ValidationError, match="moe_dp.*moe_ep.*must equal"):
        ParallelStrategy(
            attn_dp=128, tp=1, pp=16, ep=64, moe_dp=4,  # 4 × 64 = 256 != 128
        )


def test_attn_dp_moe_dp_non_moe() -> None:
    """非 MoE 模型：moe_ep=1 → moe_dp == attn_dp."""
    s = ParallelStrategy(attn_dp=8, tp=1, pp=1)
    assert s.attn_dp == 8
    assert s.moe_dp == 8
