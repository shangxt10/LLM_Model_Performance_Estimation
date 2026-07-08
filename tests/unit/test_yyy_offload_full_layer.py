"""YYY 修 (2026-05-28): d2h offload 搬整层 activation, 不只 layer boundary。

Bug: 之前 `_inject_offload_copy_nodes` d2h.inputs = `(L{i}/act_residual_ffn,)`
只 1 个 obj (~60 MB), 漏 qkv/fa/swiglu/expert 等 op output (~50-200 MB 各),
实际一层 1-2 GB 但只搬 60 MB → GPU 持续累, Host 几乎不涨。

修法: 收集整层 fwd compute outputs (= act_*) 当 d2h.inputs, swap 全部。

锁定:
1. d2h node.inputs 含 multi obj (不只 1 个 act_residual_ffn)
2. h2d node.inputs 跟 d2h 同 obj 集合 (mirror swap-back)
3. 端到端: host_memory_history peak > 1 GB (实际有内存被 offload), 不再 < 100 MB
"""

from __future__ import annotations


class TestYYYOffloadFullLayer:
    """`_inject_offload_copy_nodes` d2h/h2d 搬整层 activation。"""

    def _build_dag_with_offload(self):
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
            zero_stage=3, recompute="sublayer", amp_dtype="bf16",
            offload_activations=True,
            domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=4, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        return build_v2_graph(
            model, cluster, strategy, op, stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=True,
        )

    def test_d2h_has_multi_obj_inputs(self) -> None:
        """d2h.inputs 应至少 5 个 obj (整层 fwd op 累积), 不再仅 1 个 boundary。"""
        dag = self._build_dag_with_offload()
        d2h_inputs_counts = []
        for nid, n in dag.nodes.items():
            if n.op_class == "d2h":
                d2h_inputs_counts.append(len(n.inputs))
        assert d2h_inputs_counts, "应至少有 1 个 d2h node"
        # 最小 layer 应至少 5 个 obj (act_rmsnorm/qkv/fa/swiglu/expert 等)
        max_count = max(d2h_inputs_counts)
        assert max_count >= 5, (
            f"YYY: d2h.inputs 应整层 activation (>= 5 obj), got max {max_count}"
        )
        # mean 应远大于 1 (= 不再单 boundary)
        avg = sum(d2h_inputs_counts) / len(d2h_inputs_counts)
        assert avg >= 5, f"YYY: 平均每 d2h.inputs >= 5 obj, got {avg:.1f}"

    def test_h2d_mirrors_d2h_inputs(self) -> None:
        """h2d.inputs 跟同 layer d2h.inputs 应一致 (mirror swap-back)。"""
        dag = self._build_dag_with_offload()
        d2h_by_layer = {}
        h2d_by_layer = {}
        for nid, n in dag.nodes.items():
            if n.op_class == "d2h" and n.layer_idx is not None:
                d2h_by_layer[n.layer_idx] = tuple(n.inputs)
            elif n.op_class == "h2d" and n.layer_idx is not None:
                h2d_by_layer[n.layer_idx] = tuple(n.inputs)
        common_layers = set(d2h_by_layer) & set(h2d_by_layer)
        assert common_layers, "应有 layer 同时存在 d2h + h2d"
        for L in common_layers:
            assert d2h_by_layer[L] == h2d_by_layer[L], (
                f"L{L}: d2h.inputs 跟 h2d.inputs 不一致 — d2h={d2h_by_layer[L]}, "
                f"h2d={h2d_by_layer[L]}"
            )

    def test_d2h_only_act_prefix_objs(self) -> None:
        """d2h.inputs 应只含 act_* obj_id (排除 param_* / 跨 layer 共享)。"""
        dag = self._build_dag_with_offload()
        for nid, n in dag.nodes.items():
            if n.op_class != "d2h":
                continue
            for obj_id in n.inputs:
                tail = obj_id.rsplit("/", 1)[-1]
                assert tail.startswith("act_"), (
                    f"d2h.inputs 含非 act_ obj_id: {obj_id} (tail={tail})"
                )
                # 必须含 layer prefix 跟 d2h.layer_idx 一致
                assert f"L{n.layer_idx}/" in obj_id, (
                    f"d2h L{n.layer_idx}.inputs 含跨 layer obj: {obj_id}"
                )

    def test_end_to_end_host_used_nonzero(self) -> None:
        """端到端: 跑后 host_memory_history peak > 1 GB (= d2h 真搬了)。"""
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention
        dag = self._build_dag_with_offload()
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=1e9, max_concurrent_layers=88,
        )
        res = run_dag_with_contention(dag, cluster, opts=opts)
        host_h = list(res.host_memory_history)
        assert host_h, "应有 host_memory_history entries"
        peak_host = max(d for _, _, d in host_h)
        # 修前 peak host 仅 ~1.3 GB (8 layer × 0.06 GB swap); 修后应 > 5 GB
        # (= 几 layer × 几 GB 整层 swap)
        assert peak_host > 5e9, (
            f"YYY: host peak 应 > 5 GB (= 整层 act 搬到 host), got {peak_host/1e9:.2f} GB"
        )
