"""HHHH-followup (2026-05-29): HBM 容量 tooltip breakdown 加 HHHH-1/2/3 新分类。

简述: `_collect_gpu_bytes_by_prefix` 之前用 obj_id name 解析 (4 类), 漏算 HHHH
加的 PARAM_FULL / OPTIM_STATE / COMM_BUFFER (NCCL `_nccl_buf__` 名字奇怪, 不
匹配 `act_/param_/grad_` 前缀)。 改用 obj.tensor_type 准确分类 7 类:
- act_* (fwd-persist) — ACTIVATION 持久 (FFF-A 后 fwd-only persist)
- grad_act_* — ACTIVATION 短瞬 bwd grad
- param_full_* (ZeRO-3 AG) — PARAM_FULL (HHHH-3 transient)
- param_* (shard) — PARAM_SHARD (persistent)
- grad_* (param-grad) — GRAD_SHARD/FULL
- optim_state_* (Adam/Muon) — OPTIM_STATE (HHHH-2 persistent fp32)
- _nccl_buf__* (transient) — COMM_BUFFER (HHHH-1 collective workspace)
"""

from __future__ import annotations


class TestPrefixLabelsCoverage:
    """7 个分类标签应全部 init 0 出现在 dict 里 (即使无 obj)。"""

    def test_all_labels_initialized_when_pool_empty(self) -> None:
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import (
            _GPU_PREFIX_LABELS,
            _collect_gpu_bytes_by_prefix,
        )
        pool = MemoryPool(hbm_capacity=80e9, host_capacity=192e9)
        bd = _collect_gpu_bytes_by_prefix(pool)
        for label in _GPU_PREFIX_LABELS:
            assert label in bd, f"label {label!r} 应 init 0 出现"
            assert bd[label] == 0.0

    def test_labels_include_hhhh_categories(self) -> None:
        from llmperf.core.simulator_dag import _GPU_PREFIX_LABELS
        assert "param_full_* (ZeRO-3 AG)" in _GPU_PREFIX_LABELS, "HHHH-3 PARAM_FULL"
        assert "optim_state_* (Adam/Muon)" in _GPU_PREFIX_LABELS, "HHHH-2 OPTIM_STATE"
        assert "_nccl_buf__* (transient)" in _GPU_PREFIX_LABELS, "HHHH-1 COMM_BUFFER"
        assert "param_* (shard)" in _GPU_PREFIX_LABELS, "PARAM_SHARD"


class TestClassifyByTensorType:
    """`_collect_gpu_bytes_by_prefix` 用 tensor_type 分类 (不再 name 解析)。"""

    def _alloc_into_pool(self, ttype: str, obj_id: str, size: float):
        from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
        from llmperf.core.resource_pool import MemoryPool
        pool = MemoryPool(hbm_capacity=100e9, host_capacity=100e9)
        obj = MemoryObject(
            obj_id=obj_id,
            tensor_type=getattr(TensorType, ttype),
            size_bytes=size,
            owner=TensorOwner.GPU,
        )
        pool.alloc(obj, t=0.0)
        return pool

    def test_comm_buffer_classified_by_type(self) -> None:
        """_nccl_buf__ 名字 rsplit('/') 后丢失前缀, 但 tensor_type=COMM_BUFFER 仍正确分类。"""
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix
        pool = self._alloc_into_pool("COMM_BUFFER", "_nccl_buf__mb0/L0/zero3_ag_fwd", 1e6)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["_nccl_buf__* (transient)"] == 1e6
        # 其它类应保 0
        assert bd["act_* (fwd-persist)"] == 0

    def test_param_full_classified(self) -> None:
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix
        pool = self._alloc_into_pool("PARAM_FULL", "L0/param_full_layer_weights", 2e9)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["param_full_* (ZeRO-3 AG)"] == 2e9
        assert bd["param_* (shard)"] == 0

    def test_param_shard_classified(self) -> None:
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix
        pool = self._alloc_into_pool("PARAM_SHARD", "L0/param_attn_qkv", 0.5e9)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["param_* (shard)"] == 0.5e9
        assert bd["param_full_* (ZeRO-3 AG)"] == 0

    def test_optim_state_classified(self) -> None:
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix
        pool = self._alloc_into_pool("OPTIM_STATE", "optim_state_adamw", 12e9)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["optim_state_* (Adam/Muon)"] == 12e9

    def test_grad_act_distinguished_from_act(self) -> None:
        """ACTIVATION 里 grad_act_* 跟 act_* 仍按 name 区分 (JJJ-同源)。"""
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix
        from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
        from llmperf.core.resource_pool import MemoryPool
        pool = MemoryPool(hbm_capacity=100e9, host_capacity=100e9)
        pool.alloc(MemoryObject(obj_id="L0/act_qkv", tensor_type=TensorType.ACTIVATION,
                                 size_bytes=1e6, owner=TensorOwner.GPU), t=0.0)
        pool.alloc(MemoryObject(obj_id="L0/grad_act_qkv", tensor_type=TensorType.ACTIVATION,
                                 size_bytes=2e6, owner=TensorOwner.GPU), t=0.0)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["act_* (fwd-persist)"] == 1e6
        assert bd["grad_act_*"] == 2e6


class TestEndToEndBreakdownHasAllTypes:
    """端到端: DSV3-Paper paper config peak breakdown 应有 HHHH 全部类型 (act/grad_act/param_full/optim/comm_buf)。"""

    def test_breakdown_includes_hhhh_types(self) -> None:
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import (
            V2RunOptions, _collect_gpu_bytes_by_prefix,
            run_dag_with_contention,
        )
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="full", amp_dtype="fp8",
            offload_activations=True, domino_ep=True, domino_chunks=4,
            micro_batch=1, num_microbatches=1, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                              enable_memory_lifecycle=True)
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=0.5e9, max_concurrent_layers=2,
            dp_shard_factor=8192.0,
        )

        peak = {"total": 0.0, "bd": None}
        orig_alloc = MemoryPool.alloc

        def traced(self, obj, t):
            ret = orig_alloc(self, obj, t)
            bd = _collect_gpu_bytes_by_prefix(self)
            total = sum(bd.values())
            if total > peak["total"]:
                peak["total"] = total
                peak["bd"] = dict(bd)
            return ret

        MemoryPool.alloc = traced
        try:
            run_dag_with_contention(dag, cluster, opts=opts)
        finally:
            MemoryPool.alloc = orig_alloc

        bd = peak["bd"]
        assert bd is not None, "应跑出 peak breakdown"
        # HHHH 新建模的类型都应有非零 (paper config 跑出全套 lifecycle obj)
        assert bd["param_full_* (ZeRO-3 AG)"] > 0, "ZeRO-3 应 alloc PARAM_FULL (HHHH-3)"
        assert bd["optim_state_* (Adam/Muon)"] > 0, "应 alloc OPTIM_STATE (HHHH-2)"
        assert bd["_nccl_buf__* (transient)"] > 0, "应 alloc NCCL transient buffer (HHHH-1)"
