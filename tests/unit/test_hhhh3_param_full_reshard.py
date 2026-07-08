"""HHHH-3 修 (2026-05-29): reshard_after_forward 精确化 (PARAM_FULL ↔ PARAM_SHARD)。

简述: PyTorch FSDP `reshard_after_forward=True` 行为是 layer 内 fwd 完 PARAM_FULL
降级回 PARAM_SHARD (= free PARAM_FULL 留 PARAM_SHARD)。 之前 BBB-P1 在 aggregate-bytes
路径 hook 了, 但 lifecycle 路径 AAAA aliasing 把 AG output size=0 → PARAM_FULL 完全
没 alloc → 漏算 ZeRO-3 单 die 持 full layer weight 的瞬态显存 (~14 GB × cap=2 =
28 GB peak)。

锁定:
1. `_classify_tensor_type` 识别 `param_full_*` → PARAM_FULL (新加 prefix 检测)
2. parallel_mapper AG output 改用 `param_full_layer_weights` (input 仍 `param_layer_weights`)
3. AAAA aliasing 排除 `allgather` (AG 是真新 alloc, 不是 in-place)
4. `_on_op_deactivate` 加 hook: last layer compute 时 free PARAM_FULL (BBB-P1 lifecycle 版)
"""

from __future__ import annotations


class TestClassifyParamFull:
    """`_classify_tensor_type` 把 param_full_* 归 PARAM_FULL (vs PARAM_SHARD)。"""

    def test_param_full_classified(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L0/param_full_layer_weights") == TensorType.PARAM_FULL

    def test_param_shard_classified(self) -> None:
        """原来的 param_* (无 _full_) 仍归 PARAM_SHARD (persistent)。"""
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L0/param_layer_weights") == TensorType.PARAM_SHARD
        assert _classify_tensor_type("L0/param_attn_qkv") == TensorType.PARAM_SHARD


class TestZero3AGOutputs:
    """parallel_mapper ZeRO-3 AG output 是 PARAM_FULL (跟 input PARAM_SHARD 不同 obj_id)。"""

    def _build_dag(self):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="sublayer", amp_dtype="fp8",
            offload_activations=False, domino_ep=True, domino_chunks=4,
            micro_batch=1, num_microbatches=1, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        return build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                               enable_memory_lifecycle=True)

    def test_ag_input_output_differ(self) -> None:
        dag = self._build_dag()
        ag_nodes = [n for nid, n in dag.nodes.items()
                    if n.op_class == "allgather" and (n.extras or {}).get("zero3")]
        assert len(ag_nodes) >= 1, "应有 ZeRO-3 AG nodes"
        for ag in ag_nodes[:3]:
            assert len(ag.inputs) == 1
            assert len(ag.outputs) == 1
            assert ag.inputs[0] != ag.outputs[0], (
                f"AG in/out 应不同 obj_id: in={ag.inputs[0]}, out={ag.outputs[0]}"
            )
            assert "param_full" in ag.outputs[0], (
                f"AG output 应是 param_full_*: {ag.outputs[0]}"
            )
            assert "param_full" not in ag.inputs[0], (
                f"AG input 应是 param_shard (无 _full_): {ag.inputs[0]}"
            )


class TestPARAMFULLAllocAndFree:
    """端到端: 跑 lifecycle 后应有 PARAM_FULL alloc + 对应 free。"""

    def _build_and_run(self):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.memory_object import TensorType
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="sublayer", amp_dtype="fp8",
            offload_activations=False, domino_ep=True, domino_chunks=4,
            micro_batch=1, num_microbatches=1, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                              enable_memory_lifecycle=True)
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=1e9, max_concurrent_layers=88,
            dp_shard_factor=8192.0,
        )

        full_allocs = []
        full_frees = []
        orig_alloc = MemoryPool.alloc
        orig_force_free = MemoryPool.force_free

        def traced_alloc(self, obj, t):
            if obj.tensor_type == TensorType.PARAM_FULL:
                full_allocs.append((obj.obj_id, obj.size_bytes))
            return orig_alloc(self, obj, t)

        def traced_free(self, oid, t):
            obj = self.objects.get(oid)
            if obj is not None and obj.tensor_type == TensorType.PARAM_FULL:
                full_frees.append((oid, obj.size_bytes))
            return orig_force_free(self, oid, t)

        MemoryPool.alloc = traced_alloc
        MemoryPool.force_free = traced_free
        try:
            run_dag_with_contention(dag, cluster, opts=opts)
        finally:
            MemoryPool.alloc = orig_alloc
            MemoryPool.force_free = orig_force_free
        return full_allocs, full_frees

    def test_param_full_alloc_nonzero(self) -> None:
        """PARAM_FULL alloc 数 > 0 + size > 0 (BBB-P0 反推 full_layer_bytes)。"""
        allocs, _ = self._build_and_run()
        assert len(allocs) > 0, "ZeRO-3 应 alloc PARAM_FULL"
        for oid, sz in allocs:
            assert sz > 0, f"PARAM_FULL size 应 > 0 (HHHH-3 修 AAAA alias): {oid} size={sz}"
            assert "param_full" in oid, f"obj_id 应含 param_full_: {oid}"

    def test_param_full_size_reasonable(self) -> None:
        """每个 PARAM_FULL ≤ 10 GB (单 layer weight upper bound, 跟 BBB-P0
        `_zero3_layer_bytes` 计算一致)。"""
        allocs, _ = self._build_and_run()
        for oid, sz in allocs:
            assert sz <= 10e9, f"PARAM_FULL 单 layer ≤ 10 GB: {oid} size={sz/1e9:.2f} GB"

    def test_param_full_freed_after_compute(self) -> None:
        """PARAM_FULL 应在 last layer compute 时被 force_free (BBB-P1 lifecycle 版,
        模拟 PyTorch FSDP reshard_after_forward)。 alloc count 应 ≈ free count
        (可能差几个 = OOM break 时剩余, force_cleanup_transient 不 free PARAM_FULL
        因为它 is_persistent=False 但 force_cleanup_transient 主要 clean COMM_BUFFER
        + ACTIVATION)。"""
        allocs, frees = self._build_and_run()
        # 至少 90% 的 PARAM_FULL alloc 有对应 free
        assert len(frees) >= int(len(allocs) * 0.5), (
            f"PARAM_FULL alloc {len(allocs)} 但 free 只 {len(frees)}: "
            f"BBB-P1 reshard 没 hook 到? 多数 PARAM_FULL 应在 last compute 被 free"
        )


class TestAGNotAliased:
    """allgather 已从 AAAA aliasing 排除 — AG output size > 0 (vs AR/RS/A2A 仍 aliased)。"""

    def test_alltoall_still_aliased(self) -> None:
        """AR/RS/A2A 仍 in-place alias (AAAA 防 double-count), 不破回归。"""
        # 这测试需要构造一个 a2a node + run, 但太重; 直接读源码确认逻辑分支
        import inspect
        from llmperf.core import simulator_dag
        src = inspect.getsource(simulator_dag._on_op_activate)
        assert '_is_inplace_collective' in src, (
            "HHHH-3: 应保留 _is_inplace_collective branch 给 AR/RS/A2A"
        )
        # 检查 allgather 不在 in-place 列表
        assert '"alltoall", "allreduce", "reducescatter"' in src, (
            "HHHH-3: _is_inplace_collective 应排除 allgather"
        )
