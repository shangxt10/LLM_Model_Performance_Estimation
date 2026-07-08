"""II (2026-05) — bucket_count cap ≤ 256 防 simulator 主循环节点爆炸.

背景:
- fake-kimi-10T 10T param + pp=1 + zero=3 让 per_rank_iter_bytes = 20 TB,
  bucket_count = 20 TB / 25 MB = 800k+ (实际 ~12k); simulator emit 12k+ DagNode
  → 主循环 9-16 秒
- II 修在 `parallel_mapper.py` 2 处 (ZeRO-1/2 DP + HSDP xgroup) 加
  `min(..., MAX_BUCKETS=256)` cap
- 物理 `exposed = max(nominal_AR/N, single_bucket_time)`, N>~80 下界主导,
  cap=256 数学严格等价

测试:
1. 小模型 bucket_count < 256 (cap 不触发)
2. fake-kimi-10T pp=1 z=3 bucket_count == 256 (cap 触发)
3. DAG node 数 cap 后 ≤ 256 (一个 collective 拆出来)
4. MAX_BUCKETS module const 存在 + 值 256
"""
from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.parallel_mapper import MAX_BUCKETS, map_strategy
from llmperf.models.op_model import OpModel

# **III 修 (2026-05-28)**: fake-kimi-10T 在 secret/ 时跳过 cap 触发 case
# (小模型 cap 不触发 case 用 DSV3-Paper 仍跑)。
_skip_if_no_fake_kimi = pytest.mark.skipif(
    "fake-kimi-10T" not in MODEL_REGISTRY,
    reason="fake-kimi-10T 在 secret/ 目录, 公开 clone 跳过",
)


def _build_op_model(cluster):
    spec = cluster.nodes[0].gpu_specs
    return OpModel(gpu_spec=spec, gpu_type=cluster.nodes[0].gpu_type)


def test_max_buckets_const_is_256():
    """MAX_BUCKETS 模块级 const 存在 + 值 256 (II 修)."""
    assert MAX_BUCKETS == 256


def test_small_model_no_cap():
    """1B-class model + pp=4 → bucket_count 远 < 256 (cap 不触发).

    DSV3-BF16 671B, pp=8, attn_dp=1024, zero_stage=2: per-rank grad shard
    很小 (~1-10 MB), bucket_count ≤ 几十, cap 不影响。
    """
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    strategy = ParallelStrategy(
        pp=8, attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1, tp=1,
        attn_dp=1024, moe_ep=256, sp=1, zero_stage=2,
        recompute="none", offload_activations=False,
        micro_batch=1, num_microbatches=16, seq_len=4096,
        amp_dtype="bf16", domino_ep=False, domino_chunks=4,
        pp_schedule="1f1b", num_chunks=1,
    )
    sg = map_strategy(cluster, model, strategy, _build_op_model(cluster))
    # 找 grad AR collective node 看 bucket_count extras
    bucket_counts = []
    for stage in sg.stages:
        for n in stage.nodes:
            if n.op_class == "allreduce" and n.extras:
                bc = n.extras.get("bucket_count", 1) or 1
                if bc > 1:
                    bucket_counts.append(bc)
    if bucket_counts:
        max_bc = max(bucket_counts)
        # 小模型应远小于 256
        assert max_bc < 256, (
            f"DSV3-BF16 pp=8 bucket_count max = {max_bc}, 应 < 256 (cap 不该触发)"
        )


@_skip_if_no_fake_kimi
def test_fake_kimi_10t_pp1_z3_capped():
    """fake-kimi-10T pp=1 zero=3 hsdp_g=64 → HSDP bucket_count cap 触发 == 256.

    pp=1 让 per_stage_ar = 全 grad, hsdp xgroup AR 跨 8192/64=128 ranks,
    per_rank 持 156 GB grad / 25 MB = 6240+ buckets, cap 到 256。
    """
    model = MODEL_REGISTRY["fake-kimi-10T"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        pp=1, attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1, tp=1,
        attn_dp=8192, moe_ep=512, sp=1, zero_stage=3, hsdp_group_size=64,
        recompute="full", offload_activations=False,
        micro_batch=1, num_microbatches=4, seq_len=4096,
        amp_dtype="bf16", domino_ep=True, domino_chunks=4,
        pp_schedule="1f1b", num_chunks=1,
    )
    sg = map_strategy(cluster, model, strategy, _build_op_model(cluster))
    # 找 HSDP xgroup grad AR + 检查 bucket_count cap
    found_hsdp = False
    for stage in sg.stages:
        for n in stage.nodes:
            if n.extras and n.extras.get("hsdp_xgroup"):
                found_hsdp = True
                bc = n.extras.get("bucket_count", 1)
                assert bc <= MAX_BUCKETS, (
                    f"hsdp_xgroup bucket_count={bc}, 应 <= {MAX_BUCKETS} (cap)"
                )
                # fake-kimi-10T 这种大模型 cap 应该触发到上限
                assert bc == MAX_BUCKETS, (
                    f"hsdp_xgroup bucket_count={bc}, fake-kimi-10T pp=1 应触发 cap"
                    f" == {MAX_BUCKETS}"
                )
    assert found_hsdp, "fake-kimi-10T zero=3 hsdp_g=64 应 emit hsdp_xgroup_grad_allreduce"


@_skip_if_no_fake_kimi
def test_dag_v2_bucket_node_count_capped():
    """build_v2_graph 出 DAG 后, single hsdp_xgroup_grad_allreduce 拆 ≤ MAX_BUCKETS."""
    from llmperf.core.compute_graph_v2 import build_v2_graph
    model = MODEL_REGISTRY["fake-kimi-10T"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        pp=1, attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1, tp=1,
        attn_dp=8192, moe_ep=512, sp=1, zero_stage=3, hsdp_group_size=64,
        recompute="full", offload_activations=False,
        micro_batch=1, num_microbatches=4, seq_len=4096,
        amp_dtype="bf16", domino_ep=True, domino_chunks=4,
        pp_schedule="1f1b", num_chunks=1,
    )
    op_mdl = _build_op_model(cluster)
    dag = build_v2_graph(model, cluster, strategy, op_mdl, stage_idx=0)
    # 数 hsdp_xgroup_grad_allreduce 的 bucket DagNode 数
    hsdp_bucket_nodes = [
        n for n in dag.nodes.values()
        if "hsdp_xgroup_grad_allreduce" in n.node_id and "bucket" in n.node_id
    ]
    # 单个 collective 应拆 ≤ MAX_BUCKETS (跟用户截图 12671 截然不同)
    assert len(hsdp_bucket_nodes) <= MAX_BUCKETS, (
        f"hsdp_xgroup_grad_allreduce 拆出 {len(hsdp_bucket_nodes)} 个 bucket node, "
        f"应 ≤ {MAX_BUCKETS}"
    )
    # 验证 cap 触发 (而不是 1)
    assert len(hsdp_bucket_nodes) == MAX_BUCKETS, (
        f"fake-kimi-10T pp=1 应有 {MAX_BUCKETS} 个 bucket, 实际 {len(hsdp_bucket_nodes)}"
    )
