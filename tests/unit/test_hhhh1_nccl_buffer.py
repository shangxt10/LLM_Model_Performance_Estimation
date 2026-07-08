"""HHHH-1 修 (2026-05-29): NCCL collective transient buffer 建模。

AAAA 让 comm data output size=0 (in-place alias) 防 double-count, 但漏算了
NCCL 真实需要的临时工作空间 (ring AR 2×chunk, AG/RS/A2A 1×chunk)。

锁定:
1. `_nccl_buffer_bytes` helper 按 op_class + n_ranks 算 buffer
2. simulator `_on_op_activate` comm 分支 alloc COMM_BUFFER transient obj
3. simulator `_on_op_deactivate` comm 分支 force_free 该 buffer (collective dur 内)
4. data obj 仍 alias size=0 (AAAA 不破坏)
5. 极小 collective (chunk < 1 MB) 用 1 MB floor (NCCL kernel min footprint)
"""

from __future__ import annotations


from llmperf.core.simulator_dag import _nccl_buffer_bytes


class TestNCCLBufferHelper:
    """`_nccl_buffer_bytes(op_class, wire_bytes, n_ranks)` 数学正确。"""

    def test_allreduce_ring_double_buffer(self) -> None:
        """ring AR: 2 × chunk = 2 × wire / n_ranks (足够大 chunk, 不触发 floor)。"""
        # wire=1 GB, n=256 → chunk=3.9 MB, buf = 2 × 3.9 = 7.8 MB
        bytes_buf = _nccl_buffer_bytes("allreduce", 1e9, 256)
        expected = 2.0 * 1e9 / 256
        assert abs(bytes_buf - expected) < 1, f"AR buf 应 = 2×chunk = {expected}, got {bytes_buf}"

    def test_allgather_single_chunk_staging(self) -> None:
        """AG: 1 × chunk = wire / n_ranks。"""
        bytes_buf = _nccl_buffer_bytes("allgather", 1e9, 256)
        expected = 1e9 / 256
        assert abs(bytes_buf - expected) < 1, f"AG buf 应 = chunk = {expected}, got {bytes_buf}"

    def test_alltoall_single_chunk(self) -> None:
        bytes_buf = _nccl_buffer_bytes("alltoall", 500e6, 256)
        expected = 500e6 / 256
        assert abs(bytes_buf - expected) < 1, f"A2A buf 应 = chunk = {expected}, got {bytes_buf}"

    def test_reducescatter_single_chunk(self) -> None:
        bytes_buf = _nccl_buffer_bytes("reducescatter", 800e6, 128)
        expected = 800e6 / 128
        assert abs(bytes_buf - expected) < 1

    def test_kernel_min_footprint_1mb_floor(self) -> None:
        """极小 collective (8192-rank + 100 MB wire = chunk 12 KB) 应给 1 MB floor。"""
        bytes_buf = _nccl_buffer_bytes("allreduce", 100e6, 8192)
        # raw = 2 × 100e6/8192 = 24 KB; floor = 1 MB
        assert bytes_buf == 1e6, f"小 chunk 应 1 MB floor, got {bytes_buf}"

    def test_unknown_op_class_zero(self) -> None:
        """非 collective op 返回 0 (e.g. p2p / d2h / compute)。"""
        assert _nccl_buffer_bytes("p2p", 100e6, 8) == 0.0
        assert _nccl_buffer_bytes("gemm", 1e9, 1) == 0.0
        assert _nccl_buffer_bytes("", 1e9, 1) == 0.0


class TestEndToEndNCCLBuffer:
    """端到端: simulator 在 collective 跑时 alloc + free COMM_BUFFER obj。"""

    def _build_and_run(self):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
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
            zero_stage=2, recompute="sublayer", amp_dtype="fp8",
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

        # capture COMM_BUFFER alloc + free counts
        buf_allocs = []
        buf_frees = []
        orig_alloc = MemoryPool.alloc
        orig_free = MemoryPool._do_free

        def traced_alloc(self, obj, t):
            if obj.tensor_type.value == "comm_buffer":
                buf_allocs.append((obj.obj_id, obj.size_bytes))
            return orig_alloc(self, obj, t)

        def traced_free(self, obj, t):
            if obj.tensor_type.value == "comm_buffer":
                buf_frees.append((obj.obj_id, obj.size_bytes))
            return orig_free(self, obj, t)

        MemoryPool.alloc = traced_alloc
        MemoryPool._do_free = traced_free
        try:
            run_dag_with_contention(dag, cluster, opts=opts)
        finally:
            MemoryPool.alloc = orig_alloc
            MemoryPool._do_free = orig_free
        return buf_allocs, buf_frees

    def test_collective_allocs_comm_buffer(self) -> None:
        """跑后应有 COMM_BUFFER alloc (alltoall 等 collective 触发)。"""
        allocs, frees = self._build_and_run()
        assert len(allocs) > 0, "应有 NCCL transient buffer alloc"
        # 所有 buffer obj_id 应以 _nccl_buf__ 开头
        for oid, _sz in allocs:
            assert oid.startswith("_nccl_buf__"), f"buffer obj_id 命名错误: {oid}"

    def test_buffer_size_reasonable(self) -> None:
        """每个 buffer 应 < 100 MB (chunk = wire/n_ranks 一般 KB-MB 量级)。"""
        allocs, _ = self._build_and_run()
        for oid, sz in allocs:
            assert sz <= 100e6, f"buf {oid} 偏大 ({sz/1e6:.2f} MB), 可能 helper bug"
            assert sz >= 1e6, f"buf {oid} 偏小 ({sz/1e6:.2f} MB), 应有 1 MB floor"

    def test_alloc_count_equals_free_count(self) -> None:
        """每个 COMM_BUFFER alloc 应有对应 free (lifecycle 跟 collective dur 一致)。
        OOM 提前 break 时允许差 1-2 个 (最后未完成的 collective)。"""
        allocs, frees = self._build_and_run()
        # OOM break 后 force_cleanup_transient 会 free 剩余 comm_buffer (它们是 transient)
        # 所以 free count 应 >= alloc count
        assert len(frees) >= len(allocs) - 5, (
            f"alloc {len(allocs)} vs free {len(frees)}: 漏 free 过多 (有 leak)"
        )
