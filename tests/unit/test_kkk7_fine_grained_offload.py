"""KKK-7 修 (2026-05-28): op-level fine-grained activation offload 测试。

跟现 _inject_offload_copy_nodes (layer-boundary residual_ffn offload) 互补:
KKK-7 给 fwd op output > min_size_bytes 的大 ACTIVATION (MoE expert / MLA up-proj)
加 op-level d2h_fwd + h2d_bwd 节点对, 让大 activation 跨 layer 边界也 swap to host。

跟 PyTorch DeepSpeed selective activation offloading 一致。 默认关 (experimental)。
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.core.simulator_dag import V2RunOptions, simulate_v2
from llmperf.models.op_model import OpModel


def _make_strategy() -> ParallelStrategy:
    return ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
        moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
        pp_schedule="dualpipe", num_chunks=1,
        zero_stage=3, recompute="sublayer", amp_dtype="bf16",
        offload_activations=False,
        domino_ep=False, domino_chunks=1,
        micro_batch=1, num_microbatches=1, seq_len=4096,
    )


class TestFineGrainedOffloadEmit:
    """KKK-7 emit d2h/h2d 节点结构断言。"""

    def test_disabled_no_op_offload_emit(self) -> None:
        """enable_fine_grained_offload=False (默认) → 不 emit op-level d2h/h2d."""
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(
            model, cluster, _make_strategy(), op,
            stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=True,
            enable_fine_grained_offload=False,
        )
        op_d2h = [nid for nid in dag.nodes if "op_offload" in nid and "d2h" in nid]
        op_h2d = [nid for nid in dag.nodes if "op_offload" in nid and "h2d" in nid]
        assert len(op_d2h) == 0, f"fine_grained=False 不应 emit, 但有 {len(op_d2h)} 个 d2h"
        assert len(op_h2d) == 0

    def test_enabled_emits_op_level_offload(self) -> None:
        """enable_fine_grained_offload=True → emit op-level d2h/h2d 节点。"""
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(
            model, cluster, _make_strategy(), op,
            stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=True,
            enable_fine_grained_offload=True,
            fine_grained_offload_min_size_bytes=100e6,
        )
        op_d2h = [nid for nid in dag.nodes if "op_offload" in nid and "d2h_op" in nid]
        op_h2d = [nid for nid in dag.nodes if "op_offload" in nid and "h2d_op" in nid]
        assert len(op_d2h) > 0, "DSV3-Paper 61 layer 应至少 emit 几十个 op-level d2h"
        # d2h ≥ h2d (有些 fwd output 没 bwd consumer, 跳过 h2d)
        assert len(op_d2h) >= len(op_h2d), f"d2h={len(op_d2h)} h2d={len(op_h2d)}"

    def test_threshold_filter(self) -> None:
        """min_size_bytes 调高 → emit 节点数减少 (小 op 被 filter 掉)."""
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)

        # threshold 100 MB
        dag_lo = build_v2_graph(
            model, cluster, _make_strategy(), op,
            stage_idx=0, mb_idx=0,
            enable_fine_grained_offload=True,
            fine_grained_offload_min_size_bytes=100e6,
        )
        # threshold 500 MB
        dag_hi = build_v2_graph(
            model, cluster, _make_strategy(), op,
            stage_idx=0, mb_idx=0,
            enable_fine_grained_offload=True,
            fine_grained_offload_min_size_bytes=500e6,
        )
        n_lo = sum(1 for nid in dag_lo.nodes if "op_offload" in nid and "d2h_op" in nid)
        n_hi = sum(1 for nid in dag_hi.nodes if "op_offload" in nid and "d2h_op" in nid)
        assert n_hi < n_lo, (
            f"threshold 500MB ({n_hi}) 应比 100MB ({n_lo}) emit 少"
        )


class TestFineGrainedOffloadOptsPassthrough:
    """KKK-7 V2RunOptions flag 透传 + build_v2_graph kwarg 正确传到 inject helper."""

    def test_v2runoptions_flag_default_false(self) -> None:
        """V2RunOptions.enable_fine_grained_offload 默认 False (experimental, 用户 opt-in)。"""
        opts = V2RunOptions()
        assert opts.enable_fine_grained_offload is False
        assert opts.fine_grained_offload_min_size_bytes == 100e6   # 100 MB

    def test_emit_idempotent_lifecycle_off(self) -> None:
        """lifecycle=False + fine_grained=True 仍能 emit (dep chain backpressure
        skip, 但 d2h/h2d 节点照常 emit)。"""
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(
            model, cluster, _make_strategy(), op,
            stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=False,
            enable_fine_grained_offload=True,
        )
        # 没 lifecycle 仍 emit d2h/h2d (但 simulator 不走 hook, 不影响 schedule)
        op_d2h = [nid for nid in dag.nodes if "op_offload" in nid and "d2h_op" in nid]
        assert len(op_d2h) > 0
