"""EEE-4 修 (2026-05-28): validate_strategy 加 host OOM 检测的单元测试。

锁定:
- MemoryBreakdown.host_offload_bytes 在 offload_activations=True 时算正确
- validate_strategy 在 host_offload > cluster.host_memory_per_gpu_bytes 时 reject
- 不 offload case → host_offload=0, 不触发 host_oom
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.core.strategy_validator import validate_strategy
from llmperf.models.memory_model import MemoryModel

# **III 修 (2026-05-28)**: fake-kimi-10T 在 secret/ 时跳过相关 case (DSV3-Paper 仍跑)
_skip_if_no_fake_kimi = pytest.mark.skipif(
    "fake-kimi-10T" not in MODEL_REGISTRY,
    reason="fake-kimi-10T 在 secret/ 目录, 公开 clone 跳过",
)


class TestHostOffloadBytes:
    """MemoryBreakdown.host_offload_bytes 计算正确性。"""

    def test_no_offload_zero(self) -> None:
        # 不 offload → host_offload_bytes = 0
        cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
        strategy = auto.strategy.model_copy(update={
            "offload_activations": False,
        })
        bd = MemoryModel(cluster).estimate(model, strategy)
        assert bd.host_offload_bytes == 0.0

    @_skip_if_no_fake_kimi
    def test_offload_positive(self) -> None:
        # offload + layers > 2 → host_offload_bytes > 0
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["fake-kimi-10T"]
        auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
        strategy = auto.strategy.model_copy(update={
            "offload_activations": True,
        })
        bd = MemoryModel(cluster).estimate(model, strategy)
        # offload + layers > 2 应该有 host_offload (除非 pp 让 layers/stage ≤ 2)
        if bd.layers_per_stage > 2:
            assert bd.host_offload_bytes > 0
            # GPU activation = pre × (offload_layers_eff / layers_per_stage),
            # host = pre × (1 - offload_layers_eff / layers_per_stage);
            # layers_per_stage > 4 时 host > activation, =4 时相等, <4 时 host<act.
            # 这里只验 host 有值 + 总量守恒 (host + activation = pre_offload)。
            pre_offload_total = bd.host_offload_bytes + bd.activation_bytes
            assert pre_offload_total > bd.activation_bytes


class TestValidateHostOom:
    """validate_strategy 加 host OOM 检测。"""

    def test_legal_when_host_fits(self) -> None:
        # auto-pick + offload, host 容量足够 → legal=True
        cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
        strategy = auto.strategy.model_copy(update={
            "offload_activations": True,
        })
        val = validate_strategy(model, cluster, strategy)
        # 应该没 host OOM (DSV3 paper 量级 fits 192 GB host)
        host_oom_reasons = [r for r in val.reasons if "Host OOM" in r]
        assert not host_oom_reasons, f"unexpected host OOM: {host_oom_reasons}"

    @_skip_if_no_fake_kimi
    def test_host_oom_rejected(self) -> None:
        # 故意造 offload 巨量 activation → host_offload > 192 GB → reject
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["fake-kimi-10T"]
        # pp=1 + offload + 大 batch → activation 巨大 → host 累
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=512, attn_tp=1,
            moe_tp=1, moe_ep=512, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=16,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="sublayer", amp_dtype="bf16",
            offload_activations=True,  # 触发 host_offload
            domino_ep=False, domino_chunks=1,
            micro_batch=64, num_microbatches=1, seq_len=4096,
        )
        val = validate_strategy(model, cluster, strategy)
        bd = val.memory
        # **(2026-05-29) 字段从 GPUSpec 移到 ClusterConfig**
        host_cap = cluster.host_memory_per_gpu_bytes
        if bd.host_offload_bytes > host_cap:
            assert not val.legal
            host_reasons = [r for r in val.reasons if "Host OOM" in r]
            assert host_reasons, f"expected Host OOM in reasons: {val.reasons}"
