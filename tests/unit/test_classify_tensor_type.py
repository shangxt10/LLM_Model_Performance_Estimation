"""JJJ 修 (2026-05-28): _classify_tensor_type grad_act_ vs grad_param_ 区分测试。

之前 simulator_dag.py:_classify_tensor_type 把所有 grad_* 都分 GRAD_SHARD (persistent
param gradient), 但 grad_of() helper 自动给 fwd activation 加 grad_ prefix 后变成
grad_act_X (transient activation gradient), 也被错归 GRAD_SHARD → 不被 FFF-A bwd free
hook 清 → 累 89 GB 触发 DSV3-Paper × Ascend_950DT_8192 false-positive OOM。

修: grad_act_* 重分类 ACTIVATION (跟 PyTorch autograd 一致, transient 用完即弃);
其它 grad_* (grad_param_/ grad_pp_ / grad_dp_) 仍 GRAD_SHARD。
"""
from __future__ import annotations

from llmperf.core.memory_object import TensorType
from llmperf.core.simulator_dag import _classify_tensor_type


def test_act_prefix_classified_as_activation() -> None:
    """fwd activation obj_id → ACTIVATION。"""
    assert _classify_tensor_type("L42/act_qkv") == TensorType.ACTIVATION
    assert _classify_tensor_type("L0/act_mla_q_nope_up") == TensorType.ACTIVATION
    assert _classify_tensor_type("act_embed") == TensorType.ACTIVATION


def test_param_prefix_classified_as_param_shard() -> None:
    """param shard obj_id → PARAM_SHARD (persist 跨 iter)。"""
    assert _classify_tensor_type("L42/param_attn_qkv") == TensorType.PARAM_SHARD
    assert _classify_tensor_type("param_lm_head") == TensorType.PARAM_SHARD


def test_grad_act_classified_as_activation() -> None:
    """**JJJ 修核心**: grad_act_* (activation gradient) 应分 ACTIVATION 不 GRAD_SHARD.

    这些是 PyTorch autograd transient buffer (∂L/∂act), 用完即弃, 不跨 op 持有。
    FFF-A bwd free hook 会自动清 (phase=bwd + ACTIVATION + ref==0 + GPU → force_free)。
    之前错分 GRAD_SHARD 让 261 个 grad_act_ 累 89 GB 触发 false-positive OOM。
    """
    assert _classify_tensor_type("L42/grad_act_mla_q_nope_up") == TensorType.ACTIVATION
    assert _classify_tensor_type("L0/grad_act_residual_ffn") == TensorType.ACTIVATION
    assert _classify_tensor_type("L38/grad_act_moe_a2a_reverse_chunk0") == TensorType.ACTIVATION
    assert _classify_tensor_type("grad_act_embed") == TensorType.ACTIVATION


def test_grad_param_classified_as_grad_shard() -> None:
    """grad_param_* (parameter gradient) 仍是 GRAD_SHARD (persistent 累 RS)。"""
    assert _classify_tensor_type("L42/grad_param_attn_qkv") == TensorType.GRAD_SHARD
    assert _classify_tensor_type("L0/grad_param_lm_head") == TensorType.GRAD_SHARD


def test_grad_full_classified_as_grad_full() -> None:
    """带 _full 后缀的 grad obj_id → GRAD_FULL (ZeRO-3 RS 前的完整 grad)。"""
    assert _classify_tensor_type("L42/grad_param_full_attn_qkv") == TensorType.GRAD_FULL


def test_grad_pp_grad_dp_other_remain_grad_shard() -> None:
    """其它 grad_* 前缀 (grad_pp_ / grad_dp_ / grad_xxx_) 仍归 GRAD_SHARD (persistent buffer)。"""
    assert _classify_tensor_type("grad_pp_send_buffer") == TensorType.GRAD_SHARD
    assert _classify_tensor_type("grad_dp_ar_buffer") == TensorType.GRAD_SHARD
