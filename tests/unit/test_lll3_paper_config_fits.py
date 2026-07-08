"""LLL-3 验证 (2026-05-29): paper config (pp=1 z=3 recompute=full offload) 必须 fit。

简述: 之前 LLL-2 修了 offload sync backpressure, HHHH-1~5 又精化了 lifecycle
建模。 端到端验证: DSV3-Paper paper config 在 H800/Atlas/H200/B300 上应 fit
peak < 30 GB (跟 memory_model.estimate ~3 GB 同量级, ±10x 容差)。

如果未来某个 commit 让 lifecycle 物理偏紧 (e.g. AAAA aliasing 改 + 漏 free),
此测试 fail 防止 paper config 退化为 false-positive OOM。
"""

from __future__ import annotations


def _build_paper_config(cluster_name: str):
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_validator import ParallelStrategy
    from llmperf.models.op_model import OpModel

    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    cluster = CLUSTER_REGISTRY[cluster_name]
    strategy = ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
        moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
        pp_schedule="dualpipe", num_chunks=1,
        zero_stage=3, recompute="full", amp_dtype="fp8",
        offload_activations=True, domino_ep=True, domino_chunks=4,
        micro_batch=1, num_microbatches=1, seq_len=4096,
        backward_prefetch="BACKWARD_PRE",
    )
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    return model, cluster, strategy, op


def _run_lifecycle(model, cluster, strategy, op):
    from llmperf.core.compute_graph_v2 import build_v2_graph
    from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention

    dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                          enable_memory_lifecycle=True)
    opts = V2RunOptions(
        enable_hbm_contention=True, enable_memory_lifecycle=True,
        per_layer_activation_bytes=0.5e9,
        max_concurrent_layers=2,    # offload cap
        dp_shard_factor=8192.0,
        inflight_scale=1.0,
    )
    return run_dag_with_contention(dag, cluster, opts=opts)


class TestPaperConfigFits:
    """DSV3-Paper paper config (pp=1 z=3 full recompute + offload) 在所有主流 cluster 应 fit。"""

    def _check_fits(self, cluster_name: str, max_peak_gb: float = 30.0):
        model, cluster, strategy, op = _build_paper_config(cluster_name)
        res = _run_lifecycle(model, cluster, strategy, op)
        peak = max((d for _, _, d in res.memory_occupancy_history), default=0)
        oom = bool(res.breakdown.get("oom_deadlock", 0.0) > 0) if res.breakdown else False
        cap = cluster.nodes[0].gpu_specs.memory_capacity

        assert not oom, f"{cluster_name}: OOM deadlock 触发 (HHHH-1~5 修后不应 OOM)"
        assert peak < cap, (
            f"{cluster_name}: peak {peak/1e9:.2f} GB ≥ cap {cap/1e9:.0f} GB"
        )
        assert peak < max_peak_gb * 1e9, (
            f"{cluster_name}: peak {peak/1e9:.2f} GB ≥ {max_peak_gb} GB target. "
            f"HHHH 修后 paper config 应跑 < {max_peak_gb} GB"
        )
        assert res.iter_time_p50 > 0, f"{cluster_name}: iter_time 应 > 0"

    def test_atlas_950dt_8192_fits(self) -> None:
        self._check_fits("Ascend_950DT_8192")

    def test_h800_8192xib_fits(self) -> None:
        self._check_fits("NV_H800_IB_8192")

    def test_h200_8192xib_fits(self) -> None:
        self._check_fits("NV_H200_IB_8192")

    def test_b300_8192xib_fits(self) -> None:
        self._check_fits("NV_B300_IB_8192")


class TestPaperConfigBreakdown:
    """paper config peak 应主要由 ACTIVATION 占, PARAM_FULL/OPTIM 应 < 5 GB 各。"""

    def test_breakdown_reasonable(self) -> None:
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.memory_object import TensorOwner
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention

        model, cluster, strategy, op = _build_paper_config("Ascend_950DT_8192")
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                              enable_memory_lifecycle=True)
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=0.5e9, max_concurrent_layers=2,
            dp_shard_factor=8192.0, inflight_scale=1.0,
        )

        peaks_by_type: dict = {}
        orig_alloc = MemoryPool.alloc

        def traced(self, obj, t):
            ret = orig_alloc(self, obj, t)
            cur = {}
            for o in self.objects.values():
                if o.owner == TensorOwner.GPU:
                    cur[o.tensor_type.name] = cur.get(o.tensor_type.name, 0.0) + o.size_bytes
            for k, v in cur.items():
                peaks_by_type[k] = max(peaks_by_type.get(k, 0.0), v)
            return ret

        MemoryPool.alloc = traced
        try:
            run_dag_with_contention(dag, cluster, opts=opts)
        finally:
            MemoryPool.alloc = orig_alloc

        # PARAM_FULL ≤ 5 GB (BBB-P2 cap=2 × ~2 GB/layer)
        assert peaks_by_type.get("PARAM_FULL", 0) < 5e9, (
            f"PARAM_FULL peak {peaks_by_type.get('PARAM_FULL', 0)/1e9:.2f} GB 应 < 5 GB (cap=2)"
        )
        # OPTIM_STATE ≤ 1 GB (ZeRO-3 dp=8192 切, Adam 3× fp32 per shard)
        assert peaks_by_type.get("OPTIM_STATE", 0) < 1e9, (
            f"OPTIM_STATE peak {peaks_by_type.get('OPTIM_STATE', 0)/1e9:.2f} GB 应 < 1 GB"
        )
        # COMM_BUFFER ≤ 1 GB (NCCL transient, 1 MB floor × N collectives)
        assert peaks_by_type.get("COMM_BUFFER", 0) < 1e9, (
            f"COMM_BUFFER peak {peaks_by_type.get('COMM_BUFFER', 0)/1e9:.2f} GB 应 < 1 GB"
        )
