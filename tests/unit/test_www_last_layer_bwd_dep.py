"""WWW 修 (2026-05-28): last layer first bwd 必须 dep on lm_head_bwd 链。

锁定: `_emit_inter_layer_bwd_deps` 在 max_layer (e.g. L60 / pp 最后一 stage 的
last layer) 边界处也加 explicit_deps, 让 last layer 的 first bwd op 显式 dep
on **全部** head 类 bwd 节点 (lm_head_bwd_input/weight, ce_loss_bwd, mtp_*_bwd)。

Bug: 之前 `_emit_inter_layer_bwd_deps` 注释写 "K 是最高 layer, 不加 dep" — 让
last layer first bwd (e.g. L60/residual_ffn_bwd) deps=() 空依赖, simulator
在 t=0 立即让它 ready, 拓扑错乱 (fwd 还没跑 lm_head 就让 last layer bwd 链
fire)。 用户截图: L59 moe_routed_expert_down_bwd_weight/chunk1 在 t=31 ms 启动,
fwd lm_head 还没完成。

修法: 让最高 layer 的 first bwd 兜底 dep on all head_bwd_names。
"""

from __future__ import annotations


class TestWWWLastLayerBwdDep:
    """`_emit_inter_layer_bwd_deps` 给 last layer 兜底 dep on head bwd 链。"""

    def _build_dsv3_dag(self):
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
            offload_activations=False,
            domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=4, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        return build_v2_graph(
            model, cluster, strategy, op, stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=False,
        )

    def test_no_bwd_compute_with_zero_deps(self) -> None:
        """WWW: 修后所有 bwd compute 节点都至少有 1 个 dep, 不存在 deps=0
        的"空依赖 bwd 节点"让 simulator t=0 立即 fire。"""
        dag = self._build_dsv3_dag()
        zero_dep_bwd = []
        for nid, n in dag.nodes.items():
            if n.phase == "bwd" and n.node_type == "compute" and len(n.deps) == 0:
                zero_dep_bwd.append((nid, n.op_class))
        assert not zero_dep_bwd, (
            f"WWW: 仍有 {len(zero_dep_bwd)} 个 bwd compute deps=0 (拓扑断裂!): "
            f"{zero_dep_bwd[:3]}"
        )

    def test_last_layer_first_bwd_deps_on_lm_head_bwd(self) -> None:
        """WWW: last layer 的 first bwd (residual_ffn_bwd) deps 含 lm_head_bwd_input
        + ce_loss_bwd, 强制 fwd → lm_head → bwd 拓扑顺序。"""
        dag = self._build_dsv3_dag()
        import re
        LAYER_RE = re.compile(r"L(\d+)/")
        max_layer = -1
        for nid, n in dag.nodes.items():
            if n.phase == "fwd":
                m = LAYER_RE.search(nid)
                if m:
                    max_layer = max(max_layer, int(m.group(1)))
        assert max_layer >= 0
        # 找 last layer first bwd (residual_ffn_bwd)
        target = None
        for nid, n in dag.nodes.items():
            if (n.phase == "bwd" and n.node_type == "compute"
                    and f"L{max_layer}/" in nid and "residual_ffn_bwd" in nid):
                target = (nid, n)
                break
        assert target is not None, f"未找到 L{max_layer}/residual_ffn_bwd"
        nid, n = target
        # DagNode 没 .name 字段, 用 node_id (字符串, 包含 layer/op name segment)
        dep_node_names = [d for d in n.deps if d in dag.nodes]
        # 必须 dep on lm_head_bwd_input + ce_loss_bwd (head 类 bwd 节点)
        assert any("lm_head_bwd_input" in name for name in dep_node_names), (
            f"L{max_layer} first bwd 没 dep on lm_head_bwd_input, deps: {dep_node_names[:5]}"
        )
        assert any("ce_loss_bwd" in name for name in dep_node_names), (
            f"L{max_layer} first bwd 没 dep on ce_loss_bwd, deps: {dep_node_names[:5]}"
        )

    def test_bwd_compute_starts_after_lm_head_completes(self) -> None:
        """端到端: 真 bwd compute (排除 h2d_bwd offload prefetch) first_start
        必须 >= lm_head last_end。 物理: fwd → lm_head → ce_loss → bwd 顺序。"""
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        # full + offload 让 case 真跑完 iter (不 OOM)
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="full", amp_dtype="bf16",
            offload_activations=True,
            domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=4, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                             enable_memory_lifecycle=False)
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=False,
            per_layer_activation_bytes=1e9, max_concurrent_layers=88,
        )
        res = run_dag_with_contention(dag, cluster, opts=opts)
        # 排除 h2d/d2h (offload prefetch 物理上跟 fwd 期重叠, phase 标 bwd 是 naming)
        bwd_compute = [
            e for e in res.timeline
            if e.phase == "bwd" and e.node_type == "compute"
        ]
        lm_events = [e for e in res.timeline if e.phase == "lm_head"]
        assert bwd_compute, "应有 bwd compute 事件"
        assert lm_events, "应有 lm_head 事件"
        lm_last_end = max(e.end for e in lm_events)
        bwd_first_start = min(e.start for e in bwd_compute)
        # 容差 1us 防浮点抖动
        assert bwd_first_start >= lm_last_end - 1e-6, (
            f"WWW: bwd compute 在 lm_head 完成前 fire (拓扑错!) "
            f"lm_head_last_end={lm_last_end*1e3:.2f}ms "
            f"bwd_first_start={bwd_first_start*1e3:.2f}ms"
        )
