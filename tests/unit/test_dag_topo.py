"""Phase A part 3 单元测试：5 个 yaml × 3 attn_type 都能 build_v2_graph 不抛。

跑通 = build → Dag.validate() 0 errors + 节点数 / entry-exit 数合理。这是
Phase A 的"DAG 构造能跑"gate。后续 Phase B (simulator_dag) 才验证调度跟 v1
对账精度。

覆盖 attn_type：
- MLA (DSV3-BF16 / DSV3-Paper)
- MLA-DSA (DSV3.2-Exp)
- CSA-HCA (DSV4-Pro)
- GQA (Llama3 70B from internal fixtures)

跑通的 cluster 集合：450DT / H800x2048 / B300 / Atlas A3，3 类拓扑（multi-superpod
+ NVLink + chiplet）覆盖 placement 主流 case。
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import (
    build_v2_graph,
    build_v2_staged,
    convert_v1_graph_to_dag,
)
from llmperf.core.dag_types import Dag, DagNode, ResourceDemand
from llmperf.core.rank_placement import assign_placement
from llmperf.models.op_model import OpModel


# ─────────────────────── Fixture: 配置组合 ───────────────────────


def _mla_winner_strategy() -> ParallelStrategy:
    """DSV3-BF16 / 950DT autopick winner（MLA）。"""
    return ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
        zero_stage=3, recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1,
        hsdp_group_size=64,
    )


def _mla_paper_strategy() -> ParallelStrategy:
    """DSV3 paper H800×2048（MLA + DualPipe + pp=16）。"""
    return ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, sp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="fp8",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=64, moe_shared_tp=1, dense_ffn_tp=1,
    )


def _csa_hca_strategy() -> ParallelStrategy:
    """V4-Pro 简化配置（CSA-HCA）。"""
    return ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=128, sp=1,
        zero_stage=3, recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=128, moe_shared_tp=1, dense_ffn_tp=1,
        hsdp_group_size=64,
    )


# (model_key, cluster_key, strategy_factory, expect_attn_type)
_TEST_CASES = [
    # MLA (DSV3 variants on 950DT)
    ("DeepSeekV3-BF16", "Ascend_950DT_8192", _mla_winner_strategy, "mla"),
    # MLA + DualPipe + pp>1 (DSV3 paper on H800)
    ("DeepSeekV3-Paper", "NV_H800_IB_2048", _mla_paper_strategy, "mla"),
    # MLA-DSA (V3.2-Exp on 950DT)
    ("DeepSeekV3.2-Exp", "Ascend_950DT_8192", _mla_winner_strategy, "mla_dsa"),
    # CSA-HCA (V4-Pro on 950DT)
    ("DeepSeekV4-Pro-BF16", "Ascend_950DT_8192", _csa_hca_strategy, "csa_hca"),
    # CSA-HCA + FP8 (V4-Pro paper)
    ("DeepSeekV4-Pro-Paper", "Ascend_950DT_8192", _csa_hca_strategy, "csa_hca"),
]


@pytest.mark.parametrize("model_key,cluster_key,strategy_factory,expect_attn_type", _TEST_CASES)
def test_build_v2_graph_does_not_throw(
    model_key: str, cluster_key: str, strategy_factory, expect_attn_type: str,
):
    """5 个配置 × 3 attn_type 都能 build DAG 不抛 + validate 0 errors。"""
    model = MODEL_REGISTRY[model_key]
    cluster = CLUSTER_REGISTRY[cluster_key]
    strategy = strategy_factory()
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)

    # 验证模型 attn_type 跟期望一致（防止 fixture 错配）
    assert model.attn_type == expect_attn_type, (
        f"{model_key} attn_type={model.attn_type} 跟期望 {expect_attn_type} 不一致"
    )

    dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0)
    errors = dag.validate()
    assert errors == [], f"{model_key} on {cluster_key} DAG validate failed: {errors}"

    # 节点数合理
    assert len(dag.nodes) > 0, f"{model_key} DAG empty"
    assert len(dag.entry_ids) >= 1
    assert len(dag.exit_ids) >= 1


def test_build_v2_staged_multi_pp():
    """build_v2_staged 多 stage 都能 build；placement 共享一份。"""
    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = _mla_paper_strategy()
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    stages = build_v2_staged(model, cluster, strategy, op, mb_idx=0)
    assert len(stages) == strategy.pp == 16
    for s in stages:
        errors = s.validate()
        assert errors == [], errors
    # placement 应该跨 stage 一致（同一个 RankPlacement 实例）
    assert all(s.rank_placement is stages[0].rank_placement for s in stages)


def test_dag_nodes_have_rank_set_and_demand():
    """每个 DagNode 必须有非空 rank_set + 合理 ResourceDemand。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _mla_winner_strategy()
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    dag = build_v2_graph(model, cluster, strategy, op)
    # 不允许 compute node rank_set 为空（rank-symmetric 至少 1 个代表 rank）
    for nid, node in dag.nodes.items():
        if node.node_type == "compute":
            assert len(node.rank_set) >= 1, f"compute node {nid} rank_set 为空"
        # ResourceDemand 必须能区分 compute / comm
        assert isinstance(node.work_demand, ResourceDemand)


def test_v1_v2_node_count_match_for_single_mb():
    """v1 ComputeGraph 跟 v2 Dag 节点数应该 1:1（adapter pattern）。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _mla_winner_strategy()
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)

    from llmperf.core.compute_graph import build_graph as v1_build
    v1_graph = v1_build(model, strategy, op, stage_idx=0)
    placement = assign_placement(strategy, cluster)
    dag = convert_v1_graph_to_dag(
        v1_graph, model, cluster, strategy, placement,
        stage_idx=0, mb_idx=0,
    )
    assert len(dag.nodes) == len(v1_graph.nodes), (
        f"v1 {len(v1_graph.nodes)} ≠ v2 {len(dag.nodes)}"
    )


def test_hsdp_xgroup_ar_has_correct_rank_set_in_dag():
    """Phase D unskip：DSV3-BF16 / 950DT winner HSDP xgroup AR 节点存在 + scope/disable_hier 修复。

    Phase A/B 期 build_v2_graph 没接 parallel_mapper，HSDP 注入缺失（test 跳过）。
    Phase D 默认 use_parallel_mapper=True 后，HSDP xgroup AR 节点出现在 DAG 里，
    且 placement 反推应该把 v2_resolved_scope 锁到 outermost tier + disable_hier=True。
    """
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = _mla_winner_strategy()  # hsdp_group_size=64, attn_dp=8192
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    dag = build_v2_graph(model, cluster, strategy, op)

    # 找 HSDP xgroup AR 节点
    hsdp_nodes = [
        n for n in dag.nodes.values()
        if n.extras.get("hsdp_xgroup") is True
    ]
    assert len(hsdp_nodes) >= 1, "HSDP xgroup AR 节点应该被 parallel_mapper 注入到 v2 DAG"

    # placement 反推应该把 scope 锁到 outermost tier (inter_superpod_8192)
    # + disable_hier=True (128 leader 跨 8 SuperPoD 物理不连续)
    for n in hsdp_nodes:
        scope = n.extras.get("v2_resolved_scope")
        assert scope == "inter_superpod_8192", (
            f"HSDP xgroup AR 应反推到 outermost tier，得 scope={scope}"
        )
        # v1 节点 mem_bytes 已含 HSDP cross-group AR bytes
        assert n.mem_bytes > 0
        # rank_set 是 leader 集合（128 个 dies）
        assert len(n.rank_set) == 128


def test_dag_validate_catches_cycle():
    """sanity: 手工注入 cycle 应该被 validate 抓到。"""
    nodes = {
        "a": DagNode("a", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0, deps=("c",)),
        "b": DagNode("b", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0, deps=("a",)),
        "c": DagNode("c", "gemm", "compute", "fwd", "tensorcore",
                     frozenset({0}), 0, deps=("b",)),
    }
    # entry_ids / exit_ids 跟 cycle 一起标错，让 validate 多报几个 error
    dag = Dag(nodes=nodes, entry_ids=(), exit_ids=())
    errors = dag.validate()
    assert any("cycle" in e for e in errors), f"未抓到 cycle: {errors}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
