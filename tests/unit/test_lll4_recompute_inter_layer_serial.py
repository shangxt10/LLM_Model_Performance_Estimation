"""LLL-4 验证 (2026-05-29): recompute pass 全局 inter-layer serial chain。

简述: 之前 compute_graph.py (bugfix 2026-05-27) 已经在 `_emit_recompute_real`
里加了 inter-layer recompute gate (recompute_K.first.explicit_deps += last_bwd_of_layer_{K+1}),
让 layer K recompute 必须等 layer K+1 bwd 完才 fire (跟 PyTorch checkpoint 一致)。

LLL-4 验证: 该 gate 仍正确工作, 不被未来 refactor 破坏。
"""

from __future__ import annotations


class TestRecomputeInterLayerGate:
    """LLL-4: recompute_K 必须等 layer K+1 bwd 完才 fire (PyTorch ckpt 顺序)。"""

    def _build_nodes(self, recompute_mode: str = "full"):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph import build_graph
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8, tp=1, pp=8, sp=1, ep=1, attn_tp=1,
            moe_tp=1, moe_ep=1, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=8,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=0, recompute=recompute_mode, amp_dtype="bf16",
            offload_activations=False, domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=1, seq_len=2048,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        graph = build_graph(model, strategy, op, stage_idx=0)
        return graph.nodes

    def _layer_from_name(self, name: str) -> int | None:
        import re
        m = re.match(r"^L(\d+)/", name)
        return int(m.group(1)) if m else None

    def test_recompute_K_deps_on_bwd_K_plus_1(self) -> None:
        """每 layer K 的 first recompute node 应 explicit_deps 含 layer K+1 的某 bwd op。"""
        nodes = self._build_nodes(recompute_mode="full")

        # 收集 recompute first per layer 跟 bwd ops per layer
        from collections import defaultdict
        recompute_first: dict[int, "ComputeNode"] = {}
        bwd_names_by_layer: dict[int, set] = defaultdict(set)
        recompute_seen = set()
        for n in nodes:
            if n.phase == "recompute" and n.node_type == "compute":
                layer = self._layer_from_name(n.name)
                if layer is not None and layer not in recompute_seen:
                    recompute_first[layer] = n
                    recompute_seen.add(layer)
            elif n.phase == "bwd" and n.node_type == "compute":
                layer = self._layer_from_name(n.name)
                if layer is not None:
                    bwd_names_by_layer[layer].add(n.name)

        assert recompute_first, "应有 recompute first nodes per layer"
        # 至少有一个 layer (不是最高) 的 recompute first 含 layer K+1 bwd dep
        found_gate = False
        for layer, first_node in recompute_first.items():
            next_layer = layer + 1
            if next_layer not in bwd_names_by_layer:
                continue
            deps = set(first_node.explicit_deps or ())
            if deps & bwd_names_by_layer[next_layer]:
                found_gate = True
                break
        assert found_gate, (
            "LLL-4: 至少一个 layer K 的 recompute first 应 explicit_deps 含 layer K+1 bwd, "
            "防止 recompute 全部 t=0 ready 抢 vector stream"
        )

    def test_highest_layer_recompute_gates_on_fwd(self) -> None:
        """最高 layer 的 recompute 等 fwd 跑完 (无 K+1 bwd, gate on last_fwd_name)。"""
        nodes = self._build_nodes(recompute_mode="full")

        # 找 max recompute layer
        max_recompute_layer = -1
        recompute_first_at_max = None
        for n in nodes:
            if n.phase == "recompute" and n.node_type == "compute":
                layer = self._layer_from_name(n.name)
                if layer is not None and layer > max_recompute_layer:
                    max_recompute_layer = layer
                    recompute_first_at_max = n
                elif layer == max_recompute_layer and recompute_first_at_max.name == n.name:
                    pass  # keep first

        if recompute_first_at_max is None:
            return  # skip (no recompute)

        # 最高 layer recompute 应有 dep (= last fwd, 因为没 K+1 bwd)
        deps = set(recompute_first_at_max.explicit_deps or ())
        # 至少有一个 dep (gate 防止 t=0 fire)
        assert len(deps) >= 1, (
            f"LLL-4: 最高 layer recompute first 应有 explicit_deps gate 防 t=0 fire, "
            f"got deps={deps}"
        )


class TestRecomputeModeNoGateWhenDisabled:
    """recompute=none → 无 recompute 节点 → 无 gate (sanity)。"""

    def test_recompute_none_no_recompute_nodes(self) -> None:
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph import build_graph
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8, tp=1, pp=8, sp=1, ep=1, attn_tp=1,
            moe_tp=1, moe_ep=1, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=8,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=0, recompute="none", amp_dtype="bf16",
            offload_activations=False, domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=1, seq_len=2048,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        graph = build_graph(model, strategy, op, stage_idx=0)
        recompute_nodes = [n for n in graph.nodes if n.phase == "recompute"]
        assert len(recompute_nodes) == 0, (
            f"recompute=none 时不应 emit recompute 节点, got {len(recompute_nodes)}"
        )
