"""EEEE-1 修 (2026-05-28): MemoryObject dtype 字段 + per-op dtype 透传。

锁定:
1. `MemoryObject.dtype` 字段存在 (default 'bf16' 后向兼容)
2. `OPTIM_STATE` 强制 'fp32' (Adam master + m + v)
3. `_instantiate_output` 从 producer node.extras['dtype'] 透传 dtype
4. `_collect_gpu_bytes_by_dtype` 按 dtype 聚合
5. 端到端 DSV3 fp8 strategy: MoE/dense gemm output → fp8, rmsnorm/swiglu/attn → bf16
"""

from __future__ import annotations


class TestMemoryObjectDtype:
    def test_dtype_field_default_bf16(self) -> None:
        """`MemoryObject.dtype` 默认 'bf16' (后向兼容老代码 / 没标 dtype 的 obj)。"""
        from llmperf.core.memory_object import MemoryObject, TensorType
        obj = MemoryObject(obj_id="L0/act_x", tensor_type=TensorType.ACTIVATION, size_bytes=1e6)
        assert obj.dtype == "bf16"

    def test_dtype_field_explicit(self) -> None:
        from llmperf.core.memory_object import MemoryObject, TensorType
        obj = MemoryObject(obj_id="L0/act_x", tensor_type=TensorType.ACTIVATION,
                            size_bytes=1e6, dtype="fp8")
        assert obj.dtype == "fp8"


class TestInstantiateOutputDtype:
    """`_instantiate_output` 从 producer node 透传 dtype。"""

    def _fake_node(self, dtype: str, op_class: str = "gemm", phase: str = "fwd",
                    obj_id: str = "L0/act_x"):
        from collections import namedtuple
        N = namedtuple("N", "extras outputs inputs phase mem_bytes node_id")
        return N(extras={"dtype": dtype}, outputs=(obj_id,), inputs=(), phase=phase,
                  mem_bytes=1e9, node_id="test/n01")

    def test_activation_takes_producer_dtype_fp8(self) -> None:
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._fake_node("fp8", obj_id="L0/act_qkv")
        obj = _instantiate_output("L0/act_qkv", node, 1e9)
        assert obj.dtype == "fp8"

    def test_activation_takes_producer_dtype_bf16(self) -> None:
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._fake_node("bf16", obj_id="L0/act_rmsnorm")
        obj = _instantiate_output("L0/act_rmsnorm", node, 1e9)
        assert obj.dtype == "bf16"

    def test_optim_state_forces_fp32(self) -> None:
        """OPTIM_STATE 强制 fp32 (Adam master + m + v)。"""
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type, _instantiate_output
        # construct obj_id 让它分类为 OPTIM_STATE — _classify_tensor_type fallback
        # 用 grad_full_xxx 测试 (但 我们想要 OPTIM_STATE), 直接用 monkey-patch
        node = self._fake_node("fp8", obj_id="L0/optim_state_x")
        import llmperf.core.simulator_dag as sdmod
        orig = sdmod._classify_tensor_type
        sdmod._classify_tensor_type = lambda oid: TensorType.OPTIM_STATE
        try:
            obj = _instantiate_output("L0/optim_state_x", node, 1e9)
            assert obj.dtype == "fp32", f"OPTIM_STATE 应强制 fp32, got {obj.dtype}"
        finally:
            sdmod._classify_tensor_type = orig


class TestCollectByDtype:
    def test_helper_aggregates_by_dtype(self) -> None:
        from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_dtype

        pool = MemoryPool(hbm_capacity=100e9, host_capacity=200e9)
        # 3 obj: 2 fp8 + 1 bf16 + 1 host (不计入)
        pool.alloc(MemoryObject(obj_id="L0/a", tensor_type=TensorType.ACTIVATION,
                                  size_bytes=1e9, dtype="fp8"), t=0.0)
        pool.alloc(MemoryObject(obj_id="L0/b", tensor_type=TensorType.ACTIVATION,
                                  size_bytes=2e9, dtype="fp8"), t=0.0)
        pool.alloc(MemoryObject(obj_id="L0/c", tensor_type=TensorType.ACTIVATION,
                                  size_bytes=3e9, dtype="bf16"), t=0.0)
        pool.alloc(MemoryObject(obj_id="L0/d", tensor_type=TensorType.ACTIVATION,
                                  size_bytes=4e9, dtype="bf16",
                                  owner=TensorOwner.HOST), t=0.0)
        bd = _collect_gpu_bytes_by_dtype(pool)
        assert bd["fp8"] == 3e9, f"fp8 总 = 1+2 GB, got {bd['fp8']/1e9}"
        assert bd["bf16"] == 3e9, f"bf16 GPU = 3 GB (4 GB on HOST 不计), got {bd['bf16']/1e9}"
        assert sum(bd.values()) == 6e9, f"total GPU = 6 GB, got {sum(bd.values())/1e9}"

    def test_none_pool_empty(self) -> None:
        from llmperf.core.simulator_dag import _collect_gpu_bytes_by_dtype
        assert _collect_gpu_bytes_by_dtype(None) == {}


class TestEndToEndDtypeDistribution:
    """端到端: DSV3 fp8 strategy 跑后 GPU 上 obj 含 fp8 + bf16 混合 (跟 op_model
    `_amp_to_op_dtype` 翻译表一致, DSV3 §3.3 mixed precision)。"""

    def test_dsv3_fp8_has_mixed_precision_objs(self) -> None:
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        # Capture alloc'd obj dtypes
        from collections import Counter
        orig = MemoryPool.alloc
        captured = Counter()
        def traced(self, obj, t):
            captured[obj.dtype] += 1
            return orig(self, obj, t)
        MemoryPool.alloc = traced

        try:
            model = MODEL_REGISTRY["DeepSeekV3-Paper"]
            cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
            strategy = ParallelStrategy(
                attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
                moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
                pp_schedule="dualpipe", num_chunks=1,
                zero_stage=2, recompute="sublayer", amp_dtype="fp8",
                offload_activations=True, domino_ep=True, domino_chunks=4,
                micro_batch=1, num_microbatches=1, seq_len=4096,
            )
            op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
            dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                                   enable_memory_lifecycle=True)
            opts = V2RunOptions(enable_hbm_contention=True, enable_memory_lifecycle=True,
                                  per_layer_activation_bytes=1e9, max_concurrent_layers=88,
                                  dp_shard_factor=8192.0)
            run_dag_with_contention(dag, cluster, opts=opts)
            # 必须看到 fp8 + bf16 混合 (DSV3 §3.3)
            assert captured["fp8"] > 0, f"应有 fp8 obj (gemm output), got {dict(captured)}"
            assert captured["bf16"] > 0, f"应有 bf16 obj (rmsnorm/attn/swiglu output), got {dict(captured)}"
        finally:
            MemoryPool.alloc = orig
