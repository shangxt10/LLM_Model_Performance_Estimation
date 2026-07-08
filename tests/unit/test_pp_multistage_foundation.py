"""Phase 0 地基测试 (真实多 stage DAG 仿真, doc plan v2-bug-plan-deep-wozniak.md)。

验证 3 件 Phase 0 地基, 它们是 Phase 3-5 真实多 stage/mb DAG 的硬前提:
  1. DagNode.stage_idx 字段被 converter 正确填充 (按 stage 路由显存/调度的基础)。
  2. obj_id mb+stage 命名空间 (namespace_activations flag): 多 mb 同 layer activation
     不撞 MemoryPool key; param/optim 不加前缀 (per-die 共享, 避免 N× double-count);
     默认 off = 零回归。
  3. parallel_mapper 补齐 4 向 PP p2p (pp_recv_fwd / pp_send_bwd), 默认仍 2 向。

外加 simulator_dag._instantiate_output 的 layer 解析对 mb/s 前缀 robust。
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.models.op_model import OpModel
from llmperf.core.compute_graph_v2 import (
    build_v2_graph,
    build_v2_pipeline_dag,
    convert_v1_graph_to_dag,
)
from llmperf.core.parallel_mapper import map_strategy
from llmperf.core.rank_placement import assign_placement
from llmperf.core.simulator_dag import run_dag


_MODEL = "DeepSeekV3-BF16"
_CLUSTER = "NV_H800_IB_2048"


def _strategy(pp: int = 4) -> ParallelStrategy:
    return ParallelStrategy(
        attn_dp=128, tp=1, pp=pp, ep=64, sp=1, num_microbatches=8,
        pp_schedule="dualpipe_v", zero_stage=1,
    )


def _op(cluster):
    return OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)


# ─────────────────────── 1. DagNode.stage_idx ───────────────────────


def test_dagnode_stage_idx_populated_per_stage():
    """每个 stage 的 DAG 节点 stage_idx 都等于该 stage 编号 (默认 0)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    for s in (0, 1, 2, 3):
        dag = build_v2_graph(model, cluster, strat, op, stage_idx=s, mb_idx=0)
        sids = {n.stage_idx for n in dag.nodes.values()}
        assert sids == {s}, f"stage {s}: expected all stage_idx=={s}, got {sids}"


def test_dagnode_stage_idx_default_zero_pp1():
    """pp=1 时 stage_idx 恒为 0 (向后兼容)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = ParallelStrategy(attn_dp=8, tp=1, pp=1, ep=8, sp=1, num_microbatches=1)
    op = _op(cluster)
    dag = build_v2_graph(model, cluster, strat, op, stage_idx=0, mb_idx=0)
    assert {n.stage_idx for n in dag.nodes.values()} == {0}


# ─────────────────────── 2. obj_id mb+stage 命名空间 ───────────────────────


def _all_objs(dag):
    objs = []
    for n in dag.nodes.values():
        objs.extend(n.inputs)
        objs.extend(n.outputs)
    return objs


def test_namespace_off_is_noop():
    """默认 (namespace_activations=False): obj_id 完全不带 mb/s 前缀 (零回归)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    placement = assign_placement(strat, cluster)
    staged = map_strategy(cluster, model, strat, op)
    dag = convert_v1_graph_to_dag(
        staged.stages[2], model, cluster, strat, placement,
        stage_idx=2, mb_idx=0,
    )
    objs = _all_objs(dag)
    assert objs, "stage should declare some obj IO"
    assert not any(o.startswith("mb") for o in objs), \
        "namespace OFF must not add any mb prefix"


def test_namespace_on_prefixes_activation_only():
    """namespace ON: act_*/grad_act_* 带 mb{i}/s{stage}/ 前缀; param/optim 不带。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    placement = assign_placement(strat, cluster)
    staged = map_strategy(cluster, model, strat, op)
    dag = convert_v1_graph_to_dag(
        staged.stages[2], model, cluster, strat, placement,
        stage_idx=2, mb_idx=0, namespace_activations=True,
    )
    objs = _all_objs(dag)
    acts = [o for o in objs if "/act_" in o or "/grad_act_" in o]
    params = [o for o in objs if "/param_" in o]
    assert acts, "should have activation objs"
    assert all(o.startswith("mb0/s2/") for o in acts), \
        f"all activations should get mb0/s2/ prefix; offenders={[o for o in acts if not o.startswith('mb0/s2/')][:3]}"
    assert params, "should have param objs"
    assert not any(o.startswith("mb") for o in params), \
        f"params must NOT be namespaced (per-die shared); offenders={[o for o in params if o.startswith('mb')][:3]}"


def test_namespace_multi_mb_activations_distinct_params_shared():
    """两个不同 mb: activation obj_id 互异 (不撞), param obj_id 相同 (共享单份)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    placement = assign_placement(strat, cluster)
    staged = map_strategy(cluster, model, strat, op)

    def objs_for_mb(mb):
        dag = convert_v1_graph_to_dag(
            staged.stages[2], model, cluster, strat, placement,
            stage_idx=2, mb_idx=mb, namespace_activations=True,
        )
        return set(_all_objs(dag))

    o0, o1 = objs_for_mb(0), objs_for_mb(1)
    acts0 = {o for o in o0 if "/act_" in o or "/grad_act_" in o}
    acts1 = {o for o in o1 if "/act_" in o or "/grad_act_" in o}
    # 不同 mb 的 activation 完全不相交 → 同 layer activation 不撞 MemoryPool key
    assert acts0 and acts1
    assert acts0.isdisjoint(acts1), \
        f"multi-mb activations must be distinct; overlap={list(acts0 & acts1)[:3]}"
    # param 完全相同 → per-die 单份共享, 不会 N× double-count
    params0 = {o for o in o0 if "/param_" in o}
    params1 = {o for o in o1 if "/param_" in o}
    assert params0 and params0 == params1, "params must be shared across mbs"


def test_namespace_stage_boundary_act_distinct_across_stages():
    """跨 stage 边界 activation (act_pp_recv_fwd, 无 layer 前缀) 加 stage 后跨 stage 不撞。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    placement = assign_placement(strat, cluster)
    staged = map_strategy(cluster, model, strat, op)

    def recv_fwd_objs(stage):
        dag = convert_v1_graph_to_dag(
            staged.stages[stage], model, cluster, strat, placement,
            stage_idx=stage, mb_idx=0, namespace_activations=True,
        )
        return {o for o in _all_objs(dag) if "act_pp_recv_fwd" in o}

    s1, s2 = recv_fwd_objs(1), recv_fwd_objs(2)
    assert s1 and s2, "stages 1/2 should both consume a pp_recv_fwd activation"
    # 不同 stage 的 stage-入口 activation 必须互异 (否则多 stage merge 撞 key)
    assert s1.isdisjoint(s2), f"stage-boundary acts collide across stages: {s1 & s2}"


# ─────────────────────── 3. PP p2p 4 向 ───────────────────────


def _p2p_names(staged):
    return [n.name for st in staged.stages for n in st.nodes if n.op_class == "p2p"]


def test_pp_p2p_default_two_directions():
    """默认 map_strategy 只 emit pp_send_fwd + pp_recv_grad (历史 2 向, 行为不变)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    names = _p2p_names(map_strategy(cluster, model, strat, op))
    assert any("pp_send_fwd" in n for n in names)
    assert any("pp_recv_grad" in n for n in names)
    assert not any("pp_recv_fwd" in n for n in names), "default must not emit pp_recv_fwd"
    assert not any("pp_send_bwd" in n for n in names), "default must not emit pp_send_bwd"


def test_pp_p2p_bidirectional_four_directions():
    """pp_bidirectional_p2p=True 补齐 pp_recv_fwd + pp_send_bwd (配齐 4 向供 Phase 3)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    names = _p2p_names(map_strategy(cluster, model, strat, op, pp_bidirectional_p2p=True))
    for kind in ("pp_send_fwd", "pp_recv_grad", "pp_recv_fwd", "pp_send_bwd"):
        assert any(kind in n for n in names), f"4-way p2p missing {kind}"


def test_pp_recv_fwd_phase_and_io():
    """pp_recv_fwd: fwd phase, out=recv buffer, in=(); pp_send_bwd: bwd phase, in=grad, out=()。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    staged = map_strategy(cluster, model, strat, op, pp_bidirectional_p2p=True)
    recv_fwd = [n for st in staged.stages for n in st.nodes if n.name.startswith("pp_recv_fwd_")]
    send_bwd = [n for st in staged.stages for n in st.nodes if n.name.startswith("pp_send_bwd_")]
    assert recv_fwd and send_bwd
    for n in recv_fwd:
        assert n.phase == "fwd" and n.inputs == () and len(n.outputs) == 1
    for n in send_bwd:
        assert n.phase == "bwd" and len(n.inputs) == 1 and n.outputs == ()
    # stage 0 不收 fwd (无上游), stage pp-1 不送 bwd 给更下游 — 只 stage>0 有这俩
    assert not any(n.name == "pp_recv_fwd_0" for n in recv_fwd)
    assert not any(n.name == "pp_send_bwd_0" for n in send_bwd)
    # **命名对齐 (Phase 3 拼接前提)**: recv_fwd 产 act_pp_recv_fwd (= compute_graph.py
    # stage>0 第一层消费的 obj_id), send_bwd 收 grad_act_pp_recv_fwd (该 act 的 grad)。
    for n in recv_fwd:
        assert n.outputs == ("act_pp_recv_fwd",), f"recv_fwd output={n.outputs} ≠ act_pp_recv_fwd"
    for n in send_bwd:
        assert n.inputs == ("grad_act_pp_recv_fwd",), f"send_bwd input={n.inputs} ≠ grad_act_pp_recv_fwd"


def test_pp_recv_fwd_output_matches_stage_input_consumer():
    """recv_fwd 产出的 namespaced obj 必须 == 该 stage 第一层 (rmsnorm1) 消费的 obj,
    否则 Phase 3 多 stage merge 时 lifecycle 找不到 producer。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    placement = assign_placement(strat, cluster)
    staged = map_strategy(cluster, model, strat, op, pp_bidirectional_p2p=True)
    # stage>0 才有 recv_fwd (stage 入口)
    dag = convert_v1_graph_to_dag(
        staged.stages[2], model, cluster, strat, placement,
        stage_idx=2, mb_idx=0, namespace_activations=True,
    )
    recv_out = {o for nid, n in dag.nodes.items() if "pp_recv_fwd" in nid for o in n.outputs}
    cons_in = {o for nid, n in dag.nodes.items() if "rmsnorm1_fwd" in nid
               for o in n.inputs if "pp_recv_fwd" in o}
    assert recv_out and cons_in, "missing recv_fwd producer or rmsnorm1 consumer"
    assert recv_out & cons_in, (
        f"recv_fwd output {recv_out} != rmsnorm1 input {cons_in} — Phase 3 lifecycle 会断链"
    )


# ─────────────────────── 4. layer 解析对 mb/s 前缀 robust ───────────────────────


def test_instantiate_output_parses_layer_with_namespace_prefix():
    """_instantiate_output 从带 mb/s 前缀的 obj_id 仍能解析出 layer_idx。"""
    from llmperf.core.simulator_dag import _instantiate_output
    from llmperf.core.dag_types import DagNode

    node = DagNode(
        node_id="mb0/s2/n00000/L15/rmsnorm1_fwd",
        op_class="rmsnorm", node_type="compute", phase="fwd",
        stream_kind="vector", rank_set=frozenset({0}), mb_idx=0, layer_idx=15,
        stage_idx=2, mem_bytes=1024.0,
        outputs=("mb0/s2/L15/act_rmsnorm1",),
    )
    obj = _instantiate_output("mb0/s2/L15/act_rmsnorm1", node)
    assert obj.layer_idx == 15, f"expected layer 15 parsed from namespaced obj_id, got {obj.layer_idx}"
    # 不带前缀仍能解析 (向后兼容)
    obj2 = _instantiate_output("L15/act_rmsnorm1", node)
    assert obj2.layer_idx == 15


# ─────────────────────── 5. Phase 3: build_v2_pipeline_dag ───────────────────


def _topo_count(dag) -> int:
    """迭代 Kahn 拓扑排序, 返回可排序节点数 (== len(nodes) 即无环)。"""
    from collections import deque
    indeg = {nid: 0 for nid in dag.nodes}
    for nid, n in dag.nodes.items():
        for d in n.deps:
            if d in indeg:
                indeg[nid] += 1
    q = deque(nid for nid, dg in indeg.items() if dg == 0)
    seen = 0
    while q:
        x = q.popleft()
        seen += 1
        for ch in dag.children_of(x):
            indeg[ch] -= 1
            if indeg[ch] == 0:
                q.append(ch)
    return seen


def test_pipeline_dag_acyclic_and_deps_resolve():
    """多 stage/mb merge 后 DAG 无环 + 所有 deps 都在 nodes 内 (validate 也不爆栈)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    dag = build_v2_pipeline_dag(model, cluster, strat, op, window=2)
    # deps 全 resolve
    unknown = [(nid, d) for nid, n in dag.nodes.items() for d in n.deps if d not in dag.nodes]
    assert not unknown, f"unknown deps: {unknown[:3]}"
    # 无环 (迭代 Kahn)
    assert _topo_count(dag) == len(dag.nodes), "pipeline DAG has a cycle"
    # validate() 现在迭代式, 不再 RecursionError, 且无错误
    assert dag.validate() == [], dag.validate()[:3]


def test_pipeline_dag_cross_stage_p2p_wiring():
    """跨 stage 4 向 p2p 串接正确: send_fwd→recv_fwd→rmsnorm1 (fwd) +
    send_bwd→recv_grad→residual_ffn_bwd (bwd)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    dag = build_v2_pipeline_dag(model, cluster, strat, op, window=2)
    N = dag.nodes
    # fwd: recv_fwd[s1] dep on send_fwd[s0]
    rf = [nid for nid in N if "pp_recv_fwd" in nid and nid.startswith("mb0/s1/")]
    assert rf and any("pp_send_fwd" in d and "/s0/" in d for d in N[rf[0]].deps)
    # send_fwd[s0] dep on 本 stage residual_ffn_fwd (产出 activation)
    sf = [nid for nid in N if "pp_send_fwd" in nid and nid.startswith("mb0/s0/")]
    assert sf and any("residual_ffn_fwd" in d for d in N[sf[0]].deps)
    # rmsnorm1[s1] dep on recv_fwd[s1]
    rms = sorted(nid for nid in N if "rmsnorm1_fwd" in nid and nid.startswith("mb0/s1/"))
    assert any("pp_recv_fwd" in d for d in N[rms[0]].deps)
    # bwd: recv_grad[s0] dep on send_bwd[s1]
    rg = [nid for nid in N if "pp_recv_grad" in nid and nid.startswith("mb0/s0/")]
    assert rg and any("pp_send_bwd" in d and "/s1/" in d for d in N[rg[0]].deps)


def test_pipeline_dag_multi_mb_distinct_activations():
    """W=2: 两个 mb 的 activation obj_id 不相交 (Phase 0 namespace 在 pipeline 里生效)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=2)
    op = _op(cluster)
    dag = build_v2_pipeline_dag(model, cluster, strat, op, window=2)
    acts0 = {o for n in dag.nodes.values() for o in (tuple(n.inputs) + tuple(n.outputs))
             if o.startswith("mb0/") and ("/act_" in o or "/grad_act_" in o)}
    acts1 = {o for n in dag.nodes.values() for o in (tuple(n.inputs) + tuple(n.outputs))
             if o.startswith("mb1/") and ("/act_" in o or "/grad_act_" in o)}
    assert acts0 and acts1
    assert acts0.isdisjoint(acts1)


def test_pipeline_dag_schedules_with_warmup_diagonal():
    """真实多 stage DAG 能被 run_dag 调度, 且 fwd 启动呈跨 stage warmup 对角
    (stage s 的 fwd 必须等上游 s-1, 流水真实涌现)。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=4)
    op = _op(cluster)
    dag = build_v2_pipeline_dag(model, cluster, strat, op, window=2)
    res = run_dag(dag)
    assert res.iter_time_p50 > 0 and len(res.timeline) == len(dag.nodes)

    def first_start(stage):
        xs = [e.start for e in res.timeline
              if e.name.startswith(f"mb0/s{stage}/") and "rmsnorm1_fwd" in e.name]
        return min(xs) if xs else None

    starts = [first_start(s) for s in range(4)]
    assert all(x is not None for x in starts)
    # warmup 对角: 每个 stage 的 fwd 起点严格晚于上游
    assert starts[0] < starts[1] < starts[2] < starts[3], f"non-monotonic warmup: {starts}"


def test_pipeline_dag_pp1_degenerate_no_cross_stage():
    """pp=1 退化: W 个 mb 的单 stage merge, 无 p2p, 无环, 可调度。"""
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = ParallelStrategy(attn_dp=8, tp=1, pp=1, ep=8, sp=1, num_microbatches=4)
    op = _op(cluster)
    dag = build_v2_pipeline_dag(model, cluster, strat, op, window=2)
    assert _topo_count(dag) == len(dag.nodes)
    assert not any("pp_recv_fwd" in nid or "pp_send_bwd" in nid for nid in dag.nodes)
    res = run_dag(dag)
    assert res.iter_time_p50 > 0


# ─────────────────────── 6. Phase 4: opt-in 真实多 stage 仿真接入 ─────────────


def test_pp_multistage_opt_in_vs_closed_form():
    """opt-in (enable_pp_multistage) 跑真实多 stage; 默认 (off) 跑闭式且不带
    pp_multistage 标记 (零回归); 两者 cluster total flops 同量级 (scaling 不 pp× double-count)。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = _strategy(pp=2)  # pp=2 keeps test fast
    r_cf = simulate_v2_pipelined(model, cluster, strat, opts=V2RunOptions())
    r_ms = simulate_v2_pipelined(model, cluster, strat,
                                 opts=V2RunOptions(enable_pp_multistage=True))
    # 默认闭式: 无 pp_multistage 标记
    assert "pp_multistage" not in r_cf.breakdown
    # opt-in: 有标记 + 正 iter + window
    assert r_ms.breakdown.get("pp_multistage") == 1.0
    assert r_ms.iter_time_p50 > 0
    assert r_ms.breakdown.get("pp_multistage_window", 0) >= 1
    # cluster total flops 同量级 (scaling = nmb/W 而非 pp·nmb → 不 double-count)
    ratio = r_ms.total_useful_flops / max(r_cf.total_useful_flops, 1.0)
    assert 0.5 < ratio < 2.0, f"flops total mismatch ms/cf={ratio:.2f} (double-count?)"


def test_pp_multistage_pp_gt_8_falls_back_to_closed_form():
    """pp>8 即使开 flag 也 fallback 闭式 (真实多 stage 仿真上限 pp≤8 安全垫)。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    # 手构造 pp=16 (绕过 autopick clamp); flag 开但 pp>8 → 不走多 stage
    # attn_dp=128 × pp=16 × tp=1 = 2048 dies (= paper 配置, 合法)
    strat = ParallelStrategy(attn_dp=128, tp=1, pp=16, ep=64, sp=1,
                             num_microbatches=32, pp_schedule="dualpipe_v", zero_stage=1)
    r = simulate_v2_pipelined(model, cluster, strat,
                              opts=V2RunOptions(enable_pp_multistage=True))
    assert "pp_multistage" not in r.breakdown, "pp>8 不应走真实多 stage"
    assert r.iter_time_p50 > 0


def test_pp_multistage_window_extrapolation_monotonic():
    """iter 随 nmb 单调增 (窗外推): 同 pp 同 W, nmb 大 → iter 大。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    opts = V2RunOptions(enable_pp_multistage=True, pp_multistage_window=2)
    s_small = _strategy(pp=2); s_small = s_small.model_copy(update={"num_microbatches": 4})
    s_big = _strategy(pp=2); s_big = s_big.model_copy(update={"num_microbatches": 16})
    r_small = simulate_v2_pipelined(model, cluster, s_small, opts=opts)
    r_big = simulate_v2_pipelined(model, cluster, s_big, opts=opts)
    assert r_big.iter_time_p50 > r_small.iter_time_p50, "更多 nmb 应外推出更长 iter"


# ─────────────────────── 7. Phase 5: 每 die HBM + host 显存 ───────────────────


def test_pp_multistage_per_die_memory_peaks():
    """真实多 stage + lifecycle → 每 die 独立 HBM/host peak (Phase 5)。
    用 zero=3+offload+full recompute 的可行配置, 4 个 die 都该有非零 peak 且 ≤ cap。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = ParallelStrategy(
        attn_dp=128, tp=1, pp=4, ep=64, sp=1, num_microbatches=8,
        pp_schedule="dualpipe_v", zero_stage=3,
        offload_activations=True, recompute="full",
    )
    opts = V2RunOptions(
        enable_pp_multistage=True, enable_memory_lifecycle=True,
        enable_hbm_contention=True, pp_multistage_window=2,
    )
    r = simulate_v2_pipelined(model, cluster, strat, opts=opts)
    bd = r.breakdown
    assert bd.get("pp_n_dies", 0) >= 2, f"multi-stage 应有多个 die, got {bd.get('pp_n_dies')}"
    die_peaks = [v for k, v in bd.items()
                 if k.startswith("pp_die") and k.endswith("hbm_peak_gb")]
    assert die_peaks and all(p > 0 for p in die_peaks), \
        f"每 die 应有非零 HBM peak: {die_peaks}"
    # 可行配置不超 HBM cap
    cap_gb = cluster.nodes[0].gpu_specs.memory_capacity / 1e9
    assert bd["pp_max_die_hbm_peak_gb"] <= cap_gb + 1e-6, \
        f"max die HBM {bd['pp_max_die_hbm_peak_gb']:.1f} > cap {cap_gb:.0f}"


def test_per_die_memory_pp1_single_pool():
    """pp=1 lifecycle: _PerDieMemory 退化单池 (1 个 die), 行为跟单 MemoryPool 一致。"""
    from llmperf.core.simulator_dag import _PerDieMemory
    from llmperf.core.dag_types import DagNode
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    pdm = _PerDieMemory(cluster)
    n0 = DagNode(node_id="mb0/s0/x", op_class="gemm", node_type="compute", phase="fwd",
                 stream_kind="tensorcore", rank_set=frozenset({0}), mb_idx=0, stage_idx=0)
    p = pdm.for_node(n0)
    assert pdm.for_node(n0) is p, "同 stage 应复用同一池"
    assert len(pdm.pools) == 1
    assert pdm.hbm_capacity == cluster.nodes[0].gpu_specs.memory_capacity
    # 不同 stage → 不同池
    n2 = DagNode(node_id="mb0/s2/x", op_class="gemm", node_type="compute", phase="fwd",
                 stream_kind="tensorcore", rank_set=frozenset({0}), mb_idx=0, stage_idx=2)
    assert pdm.for_node(n2) is not p and len(pdm.pools) == 2


# ─────────────────────── 8. Phase 6: 整-PP MFU ───────────────────────


def test_pp_multistage_whole_pp_mfu_le_100_and_per_stage():
    """整-PP MFU (含 bubble) ≤ 100% (scaling 不 pp× double-count); per_stage_mfu
    多 stage 返回 per-die MFU dict, 闭式路径返回 {}。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    from llmperf.metrics.mfu import compute_metrics, per_stage_mfu
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = ParallelStrategy(
        attn_dp=128, tp=1, pp=2, ep=64, sp=1, num_microbatches=8,
        pp_schedule="dualpipe_v", zero_stage=3,
        offload_activations=True, recompute="full",
    )
    opts_ms = V2RunOptions(
        enable_pp_multistage=True, enable_memory_lifecycle=True,
        enable_hbm_contention=True, pp_multistage_window=2,
    )
    r_ms = simulate_v2_pipelined(model, cluster, strat, opts=opts_ms)
    mt = compute_metrics(r_ms, model, cluster, strat)
    # 整-PP / 整集群口径, 含 bubble → 0 < MFU ≤ 100% (不 pp× double-count)
    assert 0 < mt.mfu <= 1.0, f"whole-PP MFU={mt.mfu} 违反 0<MFU<=1"
    # per-stage 诊断: 多 stage → ≥2 个 stage, 各 per-die MFU ∈ [0, 1]
    ps = per_stage_mfu(r_ms, cluster, strat)
    assert len(ps) >= 2, f"多 stage 应有 ≥2 per-stage MFU, got {ps}"
    assert all(0 <= v <= 1.0 + 1e-9 for v in ps.values()), f"per-stage MFU 越界: {ps}"
    # 闭式路径 (单代表 stage) → per_stage_mfu 返回 {}
    r_cf = simulate_v2_pipelined(
        model, cluster, strat,
        opts=V2RunOptions(enable_memory_lifecycle=True, enable_hbm_contention=True),
    )
    assert per_stage_mfu(r_cf, cluster, strat) == {}, "闭式路径 per_stage_mfu 应为空"


# ─────────────────────── 9. Phase 7: PP 流水总览 gantt ───────────────────────


def test_pp_pipeline_blocks_grouping_and_gantt():
    """_pp_pipeline_blocks 把 (stage,mb,phase) 聚合 (同组 start/end 取 min/max);
    _build_pp_pipeline_gantt 出 plotly Figure (fwd/bwd 两 trace)。"""
    from llmperf.core.sim_result import TimelineEntry
    from llmperf.dashboards.timeline import (
        _pp_pipeline_blocks, _build_pp_pipeline_gantt,
    )

    def ev(name, phase, t0, t1):
        return TimelineEntry(
            name=name, phase=phase, op_class="gemm", node_type="compute",
            stream="tensorcore", start=t0, end=t1,
            flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
        )

    tl = [
        ev("mb0/s0/L0/rmsnorm1_fwd", "fwd", 0.0, 1.0),
        ev("mb0/s0/L1/residual_ffn_fwd", "fwd", 1.0, 2.0),  # 同 (s0,mb0,fwd) → merge
        ev("mb0/s1/L2/rmsnorm1_fwd", "fwd", 2.5, 3.5),
        ev("mb1/s0/L0/rmsnorm1_fwd", "fwd", 1.5, 2.2),       # mb1 与 mb0 不同块
        ev("mb0/s0/L1/residual_ffn_bwd", "bwd", 5.0, 6.0),
        ev("mb0/s0/p2p/pp_send_fwd_0", "fwd", 2.0, 2.0),     # 非 compute (comm) → 不成块
    ]
    tl[-1] = TimelineEntry(
        name="mb0/s0/pp_send_fwd_0", phase="fwd", op_class="p2p",
        node_type="comm", stream="comm", start=2.0, end=2.1,
        flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
    )
    blocks = _pp_pipeline_blocks(tl, pp=2)
    by_key = {(b["stage"], b["mb"], b["phase"]): b for b in blocks}
    # (s0,mb0,fwd) 两 op merge → start=0 end=2
    assert by_key[(0, 0, "fwd")]["start"] == 0.0
    assert by_key[(0, 0, "fwd")]["end"] == 2.0
    # 各 (stage,mb,phase) 独立成块
    for key in [(0, 0, "fwd"), (1, 0, "fwd"), (0, 1, "fwd"), (0, 0, "bwd")]:
        assert key in by_key, f"缺块 {key}"
    # comm 节点不成块
    assert not any(b["phase"] not in ("fwd", "bwd") for b in blocks)
    # 图能 build (fwd+bwd 两 trace)
    fig = _build_pp_pipeline_gantt(tl, pp=2)
    assert fig is not None and len(fig.data) == 2
    # 空 timeline → 占位图 (不崩)
    empty = _build_pp_pipeline_gantt([], pp=4)
    assert empty is not None


def test_per_die_memory_bars_cap_coloring():
    """_build_per_die_memory_bars: 从 breakdown 出 per-die HBM/host 柱; 撞 cap 标红。"""
    from llmperf.dashboards.timeline import _build_per_die_memory_bars
    bd = {
        "pp_n_dies": 3.0,
        "pp_die0_hbm_peak_gb": 40.0, "pp_die0_host_peak_gb": 0.0,
        "pp_die1_hbm_peak_gb": 85.0, "pp_die1_host_peak_gb": 10.0,  # > 80 cap → 红
        "pp_die2_hbm_peak_gb": 50.0, "pp_die2_host_peak_gb": 5.0,
    }
    fig = _build_per_die_memory_bars(bd, hbm_cap_gb=80.0, host_cap_gb=192.0)
    assert fig is not None and len(fig.data) >= 1
    hbm_trace = fig.data[0]
    assert list(hbm_trace.y) == [40.0, 85.0, 50.0]
    # die1 撞 cap → 红; die0/2 蓝
    colors = list(hbm_trace.marker.color)
    assert colors[1] == "#d62728" and colors[0] != "#d62728" and colors[2] != "#d62728"
    # host trace 存在 (有非零 host)
    assert any(getattr(t, "name", "") and "host" in t.name for t in fig.data)
    # 空 breakdown → 占位图不崩
    assert _build_per_die_memory_bars({}, 80.0) is not None


def test_per_die_memory_lanes_timeseries():
    """_build_per_die_memory_lanes: per_die_memory_history → 每 die 一条 HBM 时序线;
    大序列降采样防卡。"""
    from llmperf.dashboards.timeline import _build_per_die_memory_lanes
    pdh = {
        0: [(0.0, 10e9, 0.0), (1.0, 20e9, 0.0), (2.0, 15e9, 0.0)],
        1: [(0.5, 30e9, 5e9), (1.5, 40e9, 5e9)],
    }
    fig = _build_per_die_memory_lanes(pdh, hbm_cap_gb=80.0)
    assert fig is not None and len(fig.data) == 2   # 2 die → 2 条线
    assert list(fig.data[0].y) == [10.0, 20.0, 15.0]  # GB
    # 空 → 占位不崩
    assert _build_per_die_memory_lanes({}, 80.0) is not None
    # 降采样: 5000 sample → ≤ max_points+1
    big = {0: [(float(i), float(i) * 1e9, 0.0) for i in range(5000)]}
    fig2 = _build_per_die_memory_lanes(big, 80.0, max_points=100)
    assert len(fig2.data[0].x) <= 102


# ─────────────────────── 10. Phase 5b: auto 选择性重计算 ───────────────────────


def test_auto_recompute_selector_is_sweet_spot():
    """auto recompute selector 介于 sublayer 与 full 之间: 重算便宜 vector op
    (norm/swiglu/rope/residual), 不碰昂贵 gemm/FA。"""
    from llmperf.core.compute_graph import _RECOMPUTE_SELECTORS
    auto = _RECOMPUTE_SELECTORS["auto"]
    sub = _RECOMPUTE_SELECTORS["sublayer"]
    full = _RECOMPUTE_SELECTORS["full"]
    assert sub < auto < full, f"auto={auto} 应严格 ⊃ sublayer 且 ⊂ full"
    assert {"rmsnorm", "swiglu", "rope", "residual_add"} <= auto
    assert not ({"gemm", "flash_attn", "mla_attn", "lm_head"} & auto), \
        "auto 不应重算昂贵 gemm/FA"


def test_auto_recompute_emits_between_sublayer_and_full():
    """建 DSV3 stage graph: recompute-phase 节点数 sublayer < auto ≤ full。"""
    from llmperf.core.compute_graph import build_graph
    from llmperf.models.op_model import OpModel
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)

    def n_recompute(mode):
        strat = ParallelStrategy(
            attn_dp=128, tp=1, pp=4, ep=64, sp=1, num_microbatches=8,
            pp_schedule="dualpipe_v", zero_stage=1, recompute=mode,
        )
        g = build_graph(model, strat, op, stage_idx=2)
        return sum(1 for nd in g.nodes if nd.phase == "recompute")

    n_sub, n_auto, n_full = n_recompute("sublayer"), n_recompute("auto"), n_recompute("full")
    assert n_sub < n_auto <= n_full, \
        f"recompute 节点数应 sublayer({n_sub}) < auto({n_auto}) ≤ full({n_full})"


# ─────────────────────── 11. Phase 7 C(b): per-die 显存时序 ───────────────────


def test_per_die_memory_history_populated_and_timeseries_chart():
    """真实多 stage + lifecycle → result.per_die_memory_history 每 die 一条时序;
    _build_per_die_memory_timeseries 出图。"""
    from llmperf.core.simulator_dag import V2RunOptions
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    from llmperf.dashboards.timeline import _build_per_die_memory_timeseries
    model = MODEL_REGISTRY[_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    strat = ParallelStrategy(
        attn_dp=128, tp=1, pp=4, ep=64, sp=1, num_microbatches=8,
        pp_schedule="dualpipe_v", zero_stage=3, offload_activations=True, recompute="auto",
    )
    r = simulate_v2_pipelined(model, cluster, strat, opts=V2RunOptions(
        enable_pp_multistage=True, enable_memory_lifecycle=True,
        enable_hbm_contention=True, pp_multistage_window=2,
    ))
    h = r.per_die_memory_history
    assert len(h) >= 2, f"多 stage 应有 ≥2 die 时序, got {list(h.keys())}"
    for s, samples in h.items():
        assert samples and all(len(rec) == 3 for rec in samples), f"die{s} 样本格式 (t,gpu,host)"
        assert max(g for _, g, _ in samples) > 0, f"die{s} GPU 占用应 >0"
    # 图能 build
    fig = _build_per_die_memory_timeseries(h[sorted(h)[0]], hbm_cap_gb=80.0, host_cap_gb=192.0)
    assert fig is not None and len(fig.data) >= 1


def test_per_die_memory_timeseries_builder():
    """_build_per_die_memory_timeseries: (t,gpu,host) 点采样 → HBM/host 曲线 (GB)。"""
    from llmperf.dashboards.timeline import _build_per_die_memory_timeseries
    samples = [(0.0, 10e9, 0.0), (0.001, 40e9, 5e9), (0.002, 20e9, 5e9)]
    fig = _build_per_die_memory_timeseries(samples, hbm_cap_gb=80.0, host_cap_gb=192.0)
    assert fig is not None and len(fig.data) >= 1
    assert list(fig.data[0].y) == [10.0, 40.0, 20.0]   # HBM GB
    assert _build_per_die_memory_timeseries([], 80.0) is not None   # 空不崩
