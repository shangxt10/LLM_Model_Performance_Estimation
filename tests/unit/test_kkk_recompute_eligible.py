"""KKK-1 修 (2026-05-28): fwd ACTIVATION recompute-eligible op-level free 测试。

之前 EEE-3 Phase 2 一律不 free fwd ACTIVATION (留 iter 末 force_cleanup_transient),
跟 PyTorch autograd graph 一致 (fwd 持到 bwd 用完才 release)。 但 pp=1 + sublayer
recompute 时, 物理上 rmsnorm/swiglu 之类 op activation 应跑完即弃 (bwd 通过
_emit_recompute_real emit 的 recompute pass node 重算), 不需要 hold 到 iter 末。

KKK-1 加 op-level recompute_eligible 标记 + simulator fwd phase 选择性 free, 让
sublayer selector 内 op (rmsnorm/swiglu) 跟 PyTorch gradient checkpoint 一致, 其它
op (MoE/MLA/gemm) 仍持有给 bwd 用。
"""

from __future__ import annotations

from llmperf.core.compute_graph import (
    ComputeNode,
    _RECOMPUTE_SELECTORS,
    _mark_recompute_eligible_fwd_nodes,
)
from llmperf.core.memory_object import TensorOwner, TensorType


def _make_node(name: str, phase: str, op_class: str) -> ComputeNode:
    return ComputeNode(
        name=name, node_type="compute", stream="tensorcore", phase=phase,
        duration=1e-3, flops_useful=1e9, flops_hw=1e9, mem_bytes=1e6,
        op_class=op_class, extras={},
    )


class TestMarkRecomputeEligibleFwdNodes:
    """compute_graph helper 标记 sublayer selector 内 op。"""

    def test_sublayer_marks_rmsnorm_swiglu(self) -> None:
        nodes = [
            _make_node("L0/rmsnorm1_fwd", "fwd", "rmsnorm"),
            _make_node("L0/swiglu_fwd", "fwd", "swiglu"),
            _make_node("L0/gemm_fwd", "fwd", "gemm"),
            _make_node("L0/mla_attn_fwd", "fwd", "mla_attn"),
        ]
        _mark_recompute_eligible_fwd_nodes(nodes, "sublayer")
        assert nodes[0].extras.get("recompute_eligible") is True   # rmsnorm
        assert nodes[1].extras.get("recompute_eligible") is True   # swiglu
        assert nodes[2].extras.get("recompute_eligible", False) is False  # gemm
        assert nodes[3].extras.get("recompute_eligible", False) is False  # mla_attn

    def test_none_mode_skips_all(self) -> None:
        nodes = [_make_node("L0/rmsnorm_fwd", "fwd", "rmsnorm")]
        _mark_recompute_eligible_fwd_nodes(nodes, "none")
        assert nodes[0].extras.get("recompute_eligible", False) is False

    def test_full_mode_marks_all_fwd_compute(self) -> None:
        nodes = [
            _make_node("L0/rmsnorm_fwd", "fwd", "rmsnorm"),
            _make_node("L0/gemm_fwd", "fwd", "gemm"),
            _make_node("L0/mla_attn_fwd", "fwd", "mla_attn"),
            _make_node("L0/flash_attn_fwd", "fwd", "flash_attn"),
        ]
        _mark_recompute_eligible_fwd_nodes(nodes, "full")
        for n in nodes:
            assert n.extras.get("recompute_eligible") is True, f"full mode 应标 {n.op_class}"

    def test_bwd_phase_not_marked(self) -> None:
        """bwd compute 不该标 recompute_eligible (这个 flag 只给 fwd act 用)。"""
        nodes = [_make_node("L0/rmsnorm_bwd", "bwd", "rmsnorm")]
        _mark_recompute_eligible_fwd_nodes(nodes, "sublayer")
        assert nodes[0].extras.get("recompute_eligible", False) is False


class TestOnOpDeactivateFwdRecomputeFree:
    """KKK-1 hook: fwd ACTIVATION + ref==0 + GPU + recompute_eligible → force_free."""

    def test_eligible_fwd_activation_freed(self) -> None:
        from llmperf.core.memory_object import MemoryObject
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import _on_op_deactivate

        pool = MemoryPool(hbm_capacity=92e9, host_capacity=192e9)
        # 上游 op (rmsnorm fwd) alloc activation 时标 recompute_eligible
        act_obj = MemoryObject(
            obj_id="L0/act_rmsnorm_out", tensor_type=TensorType.ACTIVATION,
            size_bytes=1e9, owner=TensorOwner.GPU, layer_idx=0,
            extras={"recompute_eligible": True},
        )
        pool.alloc(act_obj, t=0.0)
        pool.add_ref("L0/act_rmsnorm_out")   # ref=1 (next fwd op consume)

        # 下游 fwd op deactivate consume 它
        class _FwdNode:
            op_class = "gemm"
            phase = "fwd"
            inputs = ("L0/act_rmsnorm_out",)

        _on_op_deactivate(_FwdNode(), pool, t_end=1.0)
        # KKK-1: ref=0 + ACTIVATION + GPU + recompute_eligible → force_free
        assert pool.used_bytes(TensorOwner.GPU) == 0
        assert "L0/act_rmsnorm_out" not in pool.objects

    def test_non_eligible_fwd_activation_not_freed(self) -> None:
        """non-recompute_eligible obj (MoE/MLA/gemm) fwd ref=0 仍 hold (跟 EEE-3 Phase 2 一致)."""
        from llmperf.core.memory_object import MemoryObject
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import _on_op_deactivate

        pool = MemoryPool(hbm_capacity=92e9, host_capacity=192e9)
        act_obj = MemoryObject(
            obj_id="L0/act_mla_kv_up", tensor_type=TensorType.ACTIVATION,
            size_bytes=1e9, owner=TensorOwner.GPU, layer_idx=0,
            extras={"recompute_eligible": False},   # MLA 不在 sublayer selector
        )
        pool.alloc(act_obj, t=0.0)
        pool.add_ref("L0/act_mla_kv_up")

        class _FwdNode:
            op_class = "gemm"
            phase = "fwd"
            inputs = ("L0/act_mla_kv_up",)

        _on_op_deactivate(_FwdNode(), pool, t_end=1.0)
        # KKK-1: 不 free (recompute_eligible=False, 要给 bwd 用)
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        assert "L0/act_mla_kv_up" in pool.objects
