"""仿真器 dashboard —— 完整时间线 + phase 分解."""

from __future__ import annotations

from collections import defaultdict

import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.dashboards.common import (
    COLORS,
    _PP_CHOICES,
    cluster_default_index,
    fmt_bytes,
    fmt_time,
    get_shared_config,
    get_shared_model_overrides,
    model_default_index,
    seq_len_select_slider,
)


# ─────────────────────── Stream display naming + 静态 tooltips ──────────────
# 本项目里 stream 命名跟 GPU 行业有差异（沿用 Ascend 文档命名）：
#   - GPU 行业 "Tensor Core" → 本项目 **Cube**（Ascend AI Core 内 cube 单元）
#   - GPU 行业 "CUDA Core"   → 本项目 **Vector**（Ascend Vector 单元）
#   - "FlashAttention" 内核同时占 cube+vector，单独成一条 stream
#   - "Copy" 是 PCIe H2D/D2H 拷贝（activation_offload=True 时才有）
#   - "Other" 是综合：bubble + straggler + HBM 争抢 + kernel launch
# Dashboard 显示用下面的中性 + 简短名字，metric 标签 / 表头 / tooltip 都过这个 mapping。
_STREAM_DISPLAY = {
    "tensorcore": "Cube",
    "flash_attn": "FlashAttn",
    "vector": "Vector",
    "comm": "Comm",
    "copy": "Copy (PCIe)",
    "other": "Other",
}

_STREAM_HELP_BASE = {
    "tensorcore": (
        "**Cube**（GPU 行业叫 Tensor Core；Ascend 叫 Cube，本项目沿用 Ascend 命名）。\n\n"
        "跑矩阵乘类算子：`gemm` / `lm_head`。MFU 主要贡献来源。\n\n"
        "Cube 繁忙比 = cube_stream_dur / (pp × iter_time)。"
    ),
    "flash_attn": (
        "**FlashAttention 内核**（Q×K + softmax × V 一体）。\n\n"
        "Ascend 上 FA 占用 cube + vector + SRAM 全部资源，"
        "**block 同 mb 内 cube / vector 流**（FA-mutex 物理约束）。"
        "包含算子：`flash_attn`（GQA/MHA）、`mla_attn`（V3 MLA）。"
    ),
    "vector": (
        "**Vector**（GPU 行业叫 CUDA Core；Ascend 叫 Vector，本项目沿用 Ascend 命名）。\n\n"
        "跑 element-wise / reduction / streaming 算子："
        "`rmsnorm` `swiglu` `rope` `add` `mul` `embedding` "
        "`moe_router` `moe_dispatch` `moe_combine` `loss` `optimizer`。\n\n"
        "DSV3/V4 cube-heavy 架构下 Vector 占比通常 < 5%，因为大头是 MoE expert gemm。"
        "下面有 \"Vector 算子分项耗时\" 表格看每个 vector op 单独占比。"
    ),
    "comm": (
        "**Comm**（集合通信）：`allreduce` `allgather` `reducescatter` "
        "`alltoall` `p2p` `broadcast`。\n\n"
        "包括 TP-AR / DP grad AR / EP MoE a2a / PP P2P / ZeRO-3 AG/RS / HSDP cross-group AR。"
        "已扣除 overlap factor 后的 **exposed** 时长。"
    ),
    "copy": (
        "**Copy** = PCIe H2D / D2H 拷贝。\n\n"
        "**只在 `activation_offload=True` 时出现**——DeepSpeed / FSDP 风格的 CPU pinned-memory "
        "activation offload，fwd 时把每层激活拷到 CPU 省 HBM、bwd 时 prefetch 回。"
        "速度受 PCIe 5.0 x16（64 GB/s 双向）限制。\n\n"
        "**不是 vector op**——它是独立的 DMA 操作，跟 cube/vector/comm/FA 都不共享硬件。"
        "若 strategy 关 offload 这一项是 0。"
    ),
    "other": (
        "**Other**（综合损耗）：4 项 synthetic 事件求和\n"
        "  - 🌀 PP 气泡（warmup/cooldown 空泡）\n"
        "  - 🐢 Straggler tax（集群级慢卡惩罚）\n"
        "  - 💥 HBM 带宽争抢（comm/compute 并发抢 HBM）\n"
        "  - 🚀 Kernel launch overhead（host-side 串行下发）\n\n"
        "**MFU 贡献 = 0**（无 useful FLOPs，只占 wall clock）。"
    ),
}


def _display_stream(name: str) -> str:
    """Stream 内部名 → dashboard 显示名（Cube/Vector/etc.）"""
    return _STREAM_DISPLAY.get(name, name)


def render(key_prefix: str = "sim") -> None:
    st.subheader("仿真器 (simulator)")
    st.caption(
        "单 iter 完整分解：phase / 算子类别 / stream 占比。默认用 auto_pick 选策略，"
        "可手动覆写。"
    )

    # 优先用 sidebar 共享配置；fallback 到自带 widgets
    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, shared_rationale = shared
        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]
        rationale = shared_rationale
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
        cfg = {"model": model_name, "cluster": cluster_name,
               "strategy": strategy.model_dump(),
               "model_overrides": get_shared_model_overrides()}
        return _render_after_strategy(
            key_prefix, model_name, cluster_name, strategy, rationale, cfg,
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        models = list(MODEL_REGISTRY.keys())
        model_name = st.selectbox(
            "模型", models, index=model_default_index(models),
            key=f"{key_prefix}_model",
        )
    with c2:
        clusters = list(CLUSTER_REGISTRY.keys())
        cluster_name = st.selectbox(
            "集群", clusters, index=cluster_default_index(clusters),
            key=f"{key_prefix}_cluster",
        )
    with c3:
        seq_len = seq_len_select_slider("训练序列长度 seq_len", key=f"{key_prefix}_seq")
    with c4:
        # **Phase 1 (2026-05): PP 只留 DualPipe-V**。 其余 schedule 仅 manual YAML
        # 可填 (闭式 fallback), UI 不再列。
        pp_sched = st.selectbox(
            "PP 调度",
            ["dualpipe_v"],
            index=0, key=f"{key_prefix}_sched",
        )

    use_auto = st.checkbox("使用 auto_pick 策略", value=True, key=f"{key_prefix}_auto")
    if not use_auto:
        # ── DP 输入方式 (paper 风格 dp_data + ep vs legacy dp 含 ep) ──
        dp_mode_sim = st.radio(
            "DP 输入方式",
            options=["数据副本数 (paper 风格: dp_data × ep)",
                     "全 DP ranks (legacy: dp 含 ep)"],
            index=0, horizontal=True, key=f"{key_prefix}_dp_mode",
            help="paper 风格：dp 只表示数据副本数，最终 dp_legacy = dp_data × ep",
        )
        cs1, cs2, cs3, cs4, cs5, cs6, cs7, cs8 = st.columns(8)
        with cs1:
            if dp_mode_sim.startswith("数据"):
                dp_data = int(st.number_input(
                    "dp_data", min_value=1, max_value=8192, value=2, step=1,
                    key=f"{key_prefix}_dp_data",
                    help="DSV3 paper: dp_data=2",
                ))
            else:
                dp_input = int(st.number_input(
                    "dp", min_value=1, max_value=8192, value=1, step=1,
                    key=f"{key_prefix}_dp",
                ))
        with cs2:
            tp = st.slider("tp", 1, 16, 8, key=f"{key_prefix}_tp")
        with cs3:
            # **真实多 stage DAG 仿真 (2026-05) 上限 pp≤8**: pp 只选 {1,2,4,8}
            # (与 autopick_candidates.yaml / _PP_CHOICES 对齐)。 用 select_slider
            # 限离散值; snap 任何 stale session 值 (如 paper preset 的 pp=16) 到最近
            # 合法档, 避免 widget options 不含当前值时报错。
            _pp_key = f"{key_prefix}_pp"
            if st.session_state.get(_pp_key) not in _PP_CHOICES:
                _cur = int(st.session_state.get(_pp_key, 1) or 1)
                st.session_state[_pp_key] = min(_PP_CHOICES, key=lambda c: abs(c - _cur))
            pp = st.select_slider("pp", options=_PP_CHOICES, key=_pp_key)
        with cs4:
            ep = st.selectbox(
                "ep",
                # **Y 修 (2026-05)**: 加 512/768/1024 让大 expert 模型
                # (fake-kimi-10T 1024 expert / 未来 K3+) ep autopick 不被强制
                # snap, 避免 attn_dp = dp_data × ep 算错 ≠ cluster.total_dies。
                [None, 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024],
                index=0, key=f"{key_prefix}_ep",
                help="DSV3 有 256 routed experts; V4-Pro 384; K2.6 384; fake-kimi-10T 1024 (autopick ep=512)",
            )
        # 推导 legacy dp
        if dp_mode_sim.startswith("数据"):
            dp = dp_data * (ep or 1)
        else:
            dp = dp_input
        with cs5:
            n_mb = st.slider("microbatch 数", 1, 256, 1, key=f"{key_prefix}_nmb")
        # DP 转换 caption
        if dp_mode_sim.startswith("数据"):
            st.caption(
                f"⇒ dp = dp_data × ep = {dp_data} × {ep or 1} = **{dp}**, "
                f"总卡数 dp × tp × pp = {dp} × {tp} × {pp} = **{dp * tp * pp}**"
            )
        else:
            st.caption(
                f"⇒ dp_data = dp / ep = {dp} / {ep or 1} = **{dp // (ep or 1)}**, "
                f"总卡数 dp × tp × pp = {dp * tp * pp}"
            )
        with cs6:
            zero_stage = st.selectbox(
                "ZeRO stage", [1, 2, 3], index=1, key=f"{key_prefix}_zero",
                help="ZeRO-3 会逐层 AG/RS，通信代价显著",
            )
        with cs7:
            recompute_mode = st.selectbox(
                "重计算", ["none", "selective", "sublayer", "auto", "full"],
                index=2,        # sublayer (DSV3 paper §3.5)
                key=f"{key_prefix}_rec",
                help=("sublayer = DSV3 paper §3.5 (re-RMSNorm + re-preMoE + re-MoEGate)；"
                      "auto = 最优选择性 (省显存/加算力比值 sweet spot: 重算 norm/swiglu/"
                      "rope/residual, 不碰 gemm/FA, 介于 sublayer 与 full)；"
                      "full = 全量重算 (HFU 比 MFU 高 ~30pp)"),
            )
        with cs8:
            # HSDP 候选要支持大 SuperPoD 的 group：A5 SuperPoD 1024 die 整组
            # FSDP，或者 H800/A3 8 / 16 / 64 等。dp 整除约束在 model_validator。
            hsdp_choice = st.selectbox(
                "HSDP group",
                ["—", "8", "16", "32", "64", "128", "256", "512", "1024"],
                index=0, key=f"{key_prefix}_hsdp",
                help="Hybrid Sharded DP：仅 ZeRO-3 启用。group 内 FSDP，"
                     "跨 group DDP。典型: 8 (intra-node H800), 64-1024 "
                     "(intra-SuperPoD A5)。group 必须整除 dp",
            )
            hsdp_group_size = int(hsdp_choice) if hsdp_choice != "—" else None
        micro_batch = st.slider("micro_batch", 1, 4, 1, key=f"{key_prefix}_mb")
    else:
        # auto_pick 路径下也允许覆写 recompute
        recompute_override = st.selectbox(
            "重计算覆写（auto_pick 默认 sublayer for DSV3，selective 其它）",
            ["保持默认", "none", "selective", "sublayer", "auto", "full"],
            index=0, key=f"{key_prefix}_rec_auto",
        )

    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]

    if use_auto:
        auto = auto_pick(model, cluster, seq_len=seq_len, micro_batch=1)
        updates = {"pp_schedule": pp_sched}
        if recompute_override != "保持默认":
            updates["recompute"] = recompute_override
        strategy = auto.strategy.model_copy(update=updates)
        rationale = auto.rationale + (
            f" · recompute 覆写为 {recompute_override}"
            if recompute_override != "保持默认" else ""
        )
    else:
        # HSDP 仅 ZeRO-3 有意义；非 ZeRO-3 时强制 None
        hsdp_eff = hsdp_group_size if zero_stage == 3 else None
        # HSDP group 必须整除 dp
        if hsdp_eff is not None and dp % hsdp_eff != 0:
            hsdp_eff = None
        strategy = ParallelStrategy(
            attn_dp=dp, tp=tp, pp=pp, ep=ep, sp=1, num_microbatches=n_mb,
            zero_stage=zero_stage, hsdp_group_size=hsdp_eff,
            recompute=recompute_mode,
            amp_dtype="bf16",   # 全量训练锁 BF16；FP8 建模待校准
            pp_schedule=pp_sched, seq_len=seq_len, micro_batch=micro_batch,
        )
        rationale = (f"manual override (zero={zero_stage}, recompute={recompute_mode}"
                     + (f", hsdp={hsdp_eff}" if hsdp_eff else "") + ")")

    cfg = {"model": model_name, "cluster": cluster_name,
           "strategy": strategy.model_dump(),
           "model_overrides": get_shared_model_overrides()}
    return _render_after_strategy(
        key_prefix, model_name, cluster_name, strategy, rationale, cfg,
    )


def _render_after_strategy(
    key_prefix: str, model_name: str, cluster_name: str,
    strategy, rationale: str, cfg: dict,
) -> None:
    """Render everything after strategy is built. Shared between sidebar and
    standalone code paths."""
    st.markdown(f"**策略**：`{strategy.model_dump()}`  \n*({rationale})*")
    # Per-component 并行 table —— always visible，让用户一眼看清 attn/moe/dense FFN
    # 各自 TP/EP/SP/Replication
    st.markdown("**Per-component 并行**")
    from llmperf.dashboards.common import (
        render_component_table,
        render_gbs_metric,
    )
    render_component_table(strategy)
    render_gbs_metric(strategy)

    try:
        val, result, metrics = run_simulation(cfg)
    except SystemExit as e:
        st.error(str(e))
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("iter_time P50", fmt_time(metrics.iter_time))
    m2.metric(
        "MFU (BF16)",
        f"{metrics.mfu_bf16*100:.2f}%", f"6N {metrics.mfu_6N_bf16*100:.1f}%",
        help="MFU = useful FLOPs / (peak × iter_time)。重计算的 useful=0，不计入分子。",
    )
    # HFU 把重计算的硬件 FLOPs 也算进分子 → HFU - MFU = 重计算 overhead
    hfu_mfu_gap = metrics.hfu - metrics.mfu
    m3.metric(
        "HFU (硬件)",
        f"{metrics.hfu*100:.2f}%",
        f"+{hfu_mfu_gap*100:.1f}pp vs MFU" if hfu_mfu_gap > 0.001 else "≈ MFU（无 recompute）",
        delta_color="off",
        help="HFU 把重计算的硬件 FLOPs 也算进分子（包含冗余功）。"
             "**HFU - MFU 就是 recompute 把 MFU 拉低多少**。各 recompute mode "
             "的 fwd extra factor：none=0、selective=0（FA 假设下等价 none）、"
             "sublayer≈5%（paper §3.5）、full=100%、fine_grained=50%。",
    )
    delta_op = metrics.mfu_bf16 - metrics.mfu_op_predicted
    m4.metric(
        "MFU 算子推演 (上界)",
        f"{metrics.mfu_op_predicted*100:.2f}%",
        f"diff vs MFU = {delta_op*100:+.1f}pp" if abs(delta_op) > 0.005 else "≈ MFU",
        delta_color="inverse",
    )
    m5.metric("显存", fmt_bytes(val.memory.total), val.memory_status)
    st.caption(
        f"**busy frac** = {metrics.busy_fraction_sum:.2f}（单卡跨 stream 总繁忙比；> 1.0 表示多 stream 并发）。"
        " **MFU 算子推演** = Σ(op_busy × op_util)，是 MFU 的理论上界。"
        " 若 MFU > MFU 算子推演 → 计数有 bug。"
        " **HFU vs MFU 差距 ≈ 重计算 overhead**（recompute 设计上 useful FLOPs=0、hw FLOPs=fwd×factor）。"
    )

    # MFU 公式透明化（user-requested）— BF16-only
    from llmperf.dashboards.common import fmt_flops
    cluster_obj_for_mfu = CLUSTER_REGISTRY[cluster_name]
    n_dies = cluster_obj_for_mfu.total_dies
    spec = cluster_obj_for_mfu.nodes[0].gpu_specs
    peak_bf16 = spec.fp16_tflops * 1e12
    rank_mult = strategy.attn_dp * strategy.tp * max(strategy.sp, 1)
    cluster_useful = result.total_useful_flops * rank_mult

    with st.expander("📐 MFU 计算公式逐项展开（点开看怎么算的）"):
        st.markdown(
            f"""
**单卡峰值算力（per die，BF16）**：{fmt_flops(peak_bf16)}/s
**集群 die 数（total_dies）**：{n_dies}
**集群峰值（BF16）**：{fmt_flops(peak_bf16 * n_dies)}/s
**iter_time**：{metrics.iter_time*1000:.2f} ms

**simulator 单 rank useful FLOPs（fwd+bwd）**：{fmt_flops(result.total_useful_flops)}
**rank 倍乘（dp × tp × sp= {strategy.attn_dp} × {strategy.tp} × {max(strategy.sp,1)}）**：{rank_mult}
**集群 useful FLOPs（cluster_useful）**：{fmt_flops(cluster_useful)}

---

**MFU (BF16)**:
```
useful / (peak_bf16 × iter)
= {cluster_useful:.3e} / ({peak_bf16 * n_dies:.3e} × {metrics.iter_time:.4f})
= {cluster_useful:.3e} / {peak_bf16 * n_dies * metrics.iter_time:.3e}
= {metrics.mfu_bf16*100:.2f}%
```

---

**6N MFU**（论文常用近似口径，6 × P_active × tokens / peak / time）:
- active_params = {metrics.active_params/1e9:.2f}B
- tokens_per_iter = global_batch × seq_len = {strategy.global_batch} × {strategy.seq_len} = {strategy.global_batch * strategy.seq_len:,}
- 6N FLOPs = 6 × {metrics.active_params/1e9:.2f}B × {strategy.global_batch * strategy.seq_len:,} = {fmt_flops(6 * metrics.active_params * strategy.global_batch * strategy.seq_len)}
- 6N (BF16) = {metrics.mfu_6N_bf16*100:.2f}%

> 注：FP8 建模目前未校准（util / scaling overhead 待 follow-up），全量训练锁 BF16。
"""
        )

    # Phase bar：给 recompute 单独颜色（橙），让重计算开销一眼可见。
    # 其它 compute phase 蓝色；bubble / straggler / hbm 灰色（"空转/损耗"）。
    _PHASE_COLOR = {
        "recompute": "#FF6F00",                  # 橙：重计算 overhead
        "bubble": "#9E9E9E",                     # 灰：PP 气泡
        "straggler": "#9E9E9E",
        "hbm_contention": "#9E9E9E",
    }
    # **过滤掉非时间字段**：breakdown 里有些 key 存的是 count/byte/字符串而不是秒
    # —— 不能跟时间字段一起 plot 到 ms 轴，否则会出现"巨柱"把其它真实 phase 压
    # 到底（图就废了）。这里显式列名单：
    # - `kernel_launch_n_events`: compute 事件计数 ~百万级
    # - `outer_loop_pp` / `outer_loop_nmb`: v2 outer-schedule 的 pp / nmb 计数
    #   （如 pp=8 会显示成 "8.000 s"，误导）
    # - `v2_outer_flops_scale`: v2 outer-loop 用的 flops 乘子 = pp × nmb
    #   (如 256, 会显示成 "256 s = 256k ms" 的巨柱)
    # - `outer_loop_fallback_reason`: 异常 fallback 时存的字符串（plot 会 crash）
    _NON_TIME_BREAKDOWN_KEYS = {
        "kernel_launch_n_events",
        "outer_loop_pp",
        "outer_loop_nmb",
        "v2_outer_flops_scale",
        "outer_loop_fallback_reason",
    }
    phase_keys = [
        k for k in result.breakdown.keys() if k not in _NON_TIME_BREAKDOWN_KEYS
    ]
    phase_vals = [result.breakdown[k] for k in phase_keys]
    phase_colors = [
        _PHASE_COLOR.get(k, COLORS["tensorcore"]) for k in phase_keys
    ]
    fig = go.Figure(go.Bar(
        x=phase_keys,
        y=[v * 1e3 for v in phase_vals],
        text=[fmt_time(v) for v in phase_vals],
        textposition="outside",
        marker_color=phase_colors,
    ))
    fig.update_layout(
        title=f"phase 时间分解 —— 瓶颈 **{result.bottleneck_class}**",
        yaxis_title="ms", height=320,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_phase")

    # 重计算专项摘要（仅当 timeline 里有 recompute 事件时显示）
    rec_total_s = result.breakdown.get("recompute", 0.0)
    if rec_total_s > 0:
        fwd_s = result.breakdown.get("fwd", 0.0)
        bwd_s = result.breakdown.get("bwd", 0.0)
        iter_s = max(metrics.iter_time, 1e-9)
        # 重计算的 flops_useful 被设计置 0（不计入 MFU；它是冗余 fwd），但
        # flops_hw 反映实际硬件做的功（计入 HFU）
        rec_flops_hw = sum(
            e.flops_hw for e in result.timeline if e.phase == "recompute"
        )
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric(
            "重计算总耗时",
            fmt_time(rec_total_s),
            f"占 iter {rec_total_s/iter_s*100:.1f}%",
        )
        rc2.metric(
            "vs (fwd + bwd)",
            f"{rec_total_s/max(fwd_s+bwd_s, 1e-9)*100:.1f}%",
            help="重计算 / (fwd + bwd) —— 重计算给原 compute 加了多少额外开销",
        )
        rc3.metric(
            "重计算 HW FLOPs / rank",
            f"{rec_flops_hw/1e12:.1f} T",
            help="单 rank 重新跑 fwd 的硬件 FLOPs（计入 HFU）。重计算的 "
                 "useful FLOPs 设计为 0（冗余功，不计入 MFU 分子）—— HFU vs "
                 "MFU 的差距很大程度上就来自这块。",
        )
        rc4.metric(
            "事件数",
            f"{sum(1 for e in result.timeline if e.phase == 'recompute')}",
            help="timeline 里 phase=recompute 的 op 节点数（每 stage × "
                 "microbatch × layer 一份）",
        )
        st.caption(
            "**重计算（activation recompute）**：bwd 前重跑 fwd 算子链以省激活。"
            "`full` 重 ~85% 激活但加 ~30% compute；`sublayer`（DSV3 paper §3.5）"
            "只重 RMSNorm / MLA up-proj / MoE gate，加 ~3-5% compute 省 ~40% 激活。"
            "`selective` 在 FA 假设下等价于 `none`（不触发额外算子）。"
            "*注：上面的「占 iter %」可能 > 100% —— breakdown 是单 rank 跨"
            "全 microbatch 的总功，iter_time 已经被 PP overlap 折叠。*"
        )

    op_dur: dict[str, float] = defaultdict(float)
    stream_dur: dict[str, float] = defaultdict(float)
    for entry in result.timeline:
        dur = max(entry.end - entry.start, 0)
        # 重计算的算子跟 fwd/bwd 的 gemm 同类，但拆桶展示能让用户一眼看出 overhead
        bucket = (
            f"{entry.op_class} (重计算)"
            if entry.phase == "recompute"
            else entry.op_class
        )
        op_dur[bucket] += dur
        stream_dur[entry.stream] += dur

    # 高亮重计算桶：用 pull 把 recompute 切片拉出来
    op_labels = list(op_dur.keys())
    op_values = list(op_dur.values())
    op_pulls = [0.08 if "重计算" in lab else 0.0 for lab in op_labels]
    op_colors = [
        "#FF6F00" if "重计算" in lab else None for lab in op_labels
    ]

    # 按 op_class 聚合 useful FLOPs（recompute useful=0 自动不计入），用来算
    # 每个 op 实际贡献到 MFU 的百分点 ── 跟"时长 mix"对比能直接看出"为什么
    # gemm 时间占 38% 但 MFU 才 28%"。
    op_useful: dict[str, float] = defaultdict(float)
    for entry in result.timeline:
        if entry.flops_useful > 0:
            op_useful[entry.op_class] += entry.flops_useful
    peak_bf16_cluster = (
        CLUSTER_REGISTRY[cluster_name].nodes[0].gpu_specs.fp16_tflops * 1e12
        * CLUSTER_REGISTRY[cluster_name].total_dies
    )
    rank_mult_for_mfu = strategy.attn_dp * strategy.tp * max(strategy.sp, 1)
    iter_s = max(metrics.iter_time, 1e-9)
    # MFU 贡献 = cluster_useful_of_op / (peak × iter)
    mfu_contrib: dict[str, float] = {
        op: (flops * rank_mult_for_mfu) / (peak_bf16_cluster * iter_s)
        for op, flops in op_useful.items()
    }
    # idle / 未利用部分：1 - Σ contrib
    idle_contrib = max(0.0, 1.0 - sum(mfu_contrib.values()))

    col1, col2, col3 = st.columns(3)
    with col1:
        fig2 = go.Figure(go.Pie(
            labels=op_labels, values=op_values, hole=0.4,
            pull=op_pulls,
            marker=dict(colors=op_colors) if any(op_colors) else None,
        ))
        fig2.update_layout(
            title="按算子类别（时长 mix）", height=320,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig2, width="stretch", key=f"{key_prefix}_pie_op")
        st.caption(
            "**时长 mix** —— event 时长累加，**多 stream 并发会重复计入**。"
            f"busy_frac={metrics.busy_fraction_sum:.2f}（跨 stream 总繁忙比）。"
        )
    with col2:
        # MFU 贡献饼：包含一块"未利用 (1 - busy + util gap + comm idle)"
        contrib_labels = list(mfu_contrib.keys()) + ["未利用 (idle/comm/util gap)"]
        contrib_values = list(mfu_contrib.values()) + [idle_contrib]
        # idle 切片用浅灰
        contrib_colors = [None] * len(mfu_contrib) + ["#E0E0E0"]
        fig_mfu = go.Figure(go.Pie(
            labels=contrib_labels,
            values=contrib_values,
            hole=0.4,
            marker=dict(colors=contrib_colors),
            sort=False,
        ))
        fig_mfu.update_layout(
            title=f"MFU 贡献分解 (Σ算子 = {metrics.mfu_bf16*100:.1f}%)",
            height=320,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_mfu, width="stretch", key=f"{key_prefix}_pie_mfu")
        st.caption(
            "**MFU 贡献** —— 每个 op 的 useful FLOPs / (peak × iter)。"
            "Σ = MFU。**只算有 useful FLOPs 的 op**（comm / recompute / "
            "bubble 落入「未利用」灰色）。"
        )
    with col3:
        fig3 = go.Figure(go.Pie(
            labels=list(stream_dur.keys()), values=list(stream_dur.values()), hole=0.4,
        ))
        fig3.update_layout(
            title="按 stream（时长 mix）", height=320,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig3, width="stretch", key=f"{key_prefix}_pie_stream")
        st.caption("**按 stream 时长** —— 跟左侧时长 mix 一样会被并发 stream 重复计入。")

    # ─── 单算子内禀利用率（在自己跑的那段时间内 useful FLOPs / peak）──────
    # 用来回答"matmul / FA 自身效率怎样"——这是 op_model.util 的实测验证。
    # MFU 总值低不一定是 op 跑得慢，可能是 op 占 wall clock 比例小，或被 comm
    # 摊薄。把单算子 util 单独展示让用户分清这两类瓶颈。
    op_busy_compute: dict[str, float] = defaultdict(float)
    op_useful_compute: dict[str, float] = defaultdict(float)
    for e in result.timeline:
        if e.node_type != "compute":
            continue
        if e.flops_useful <= 0:
            continue
        dur = max(e.end - e.start, 0)
        if dur <= 0:
            continue
        op_busy_compute[e.op_class] += dur
        op_useful_compute[e.op_class] += e.flops_useful

    # 每个 op 在它对应的物理单元上 peak FLOPs：cube/FA 用 fp16_tflops，
    # vector 单元的算子（rmsnorm/swiglu/optimizer）用 fp32_tflops。
    spec_for_peak = CLUSTER_REGISTRY[cluster_name].nodes[0].gpu_specs
    cube_peak = spec_for_peak.fp16_tflops * 1e12
    vec_peak = spec_for_peak.fp32_tflops * 1e12
    # op_class → 它跑在哪个 stream → 哪个 peak
    _VECTOR_OPS = {"rmsnorm", "swiglu", "optimizer", "moe_router"}

    # ─── 单 die 每 stream wall-clock 繁忙比（每个 ≤ 1 的正常物理量）──────
    # 解释：timeline 上 stream_dur 跨 pp×m 累加，"按 stream 时长 mix" pie 不能
    # 直接读作"该 stream 占 wall clock 的百分比"。真正可读的单 die 量是：
    #   per_die_busy_frac = stream_dur / (pp × iter_time)
    # 因为 timeline 跨 pp 个 stage 累加，每个 die 只是一个 stage。
    pp_factor = max(strategy.pp, 1)
    if stream_dur:
        st.markdown(
            "### 单 die wall-clock 繁忙比 + MFU 贡献（每 stream）",
            help=(
                "**命名约定**：GPU 行业 \"Tensor Core\" / \"CUDA Core\" → "
                "本项目沿用 Ascend 命名 \"**Cube**\" / \"**Vector**\"。"
                "每个 metric 鼠标悬停看详细解释（包含 op 列表和口径推导）。"
            ),
        )
        stream_wc_frac = {
            s: dur / (pp_factor * iter_s)
            for s, dur in stream_dur.items()
        }
        # 每 stream 的 MFU 贡献 = Σ(该 stream 的 useful FLOPs) × rank_mult /
        #                       (peak × iter)，跟前面 op-level contribution 同口径
        stream_useful: dict[str, float] = defaultdict(float)
        for entry in result.timeline:
            if entry.flops_useful > 0:
                stream_useful[entry.stream] += entry.flops_useful
        stream_mfu_contrib = {
            s: useful * rank_mult_for_mfu / (peak_bf16_cluster * iter_s)
            for s, useful in stream_useful.items()
        }
        # 给 "other" stream 准备详细拆解（bubble / straggler / HBM 抢占 / 算子下发）
        # 这 4 个值在 simulator._fill_other_lane 里被塞成 synthetic event 进 other
        # stream；耗时分别从 result.bubble_time + result.breakdown 取。
        # 跟上面 stream_wc_frac 同口径 = 除以 (pp × iter)，四项相加 ≈ other 繁忙比。
        per_die_iter = max(pp_factor * iter_s, 1e-12)
        other_bubble_s = getattr(result, "bubble_time", 0.0) or 0.0
        other_straggler_s = float(result.breakdown.get("straggler", 0.0) or 0.0)
        other_hbm_s = float(result.breakdown.get("hbm_contention", 0.0) or 0.0)
        other_launch_s = float(result.breakdown.get("kernel_launch", 0.0) or 0.0)
        other_launch_n = int(result.breakdown.get("kernel_launch_n_events", 0) or 0)
        other_total_s = (
            other_bubble_s + other_straggler_s + other_hbm_s + other_launch_s
        )
        # 每算子下发耗时（per-event 平均）
        launch_per_op_us = (
            other_launch_s / other_launch_n * 1e6 if other_launch_n > 0 else 0.0
        )

        def _per_die_pct(sec: float) -> str:
            """per-die wall-clock 占 iter 的 %（跟 'other 繁忙' 同口径，四项相加 ≈ other 繁忙比）"""
            return f"{sec / per_die_iter * 100:.2f}%"

        def _share(sec: float) -> str:
            """占 other 自己的 %"""
            if other_total_s <= 1e-12:
                return "—"
            return f"{sec / other_total_s * 100:.0f}%"

        other_help = (
            f"per-die wall clock busy = other_dur / (pp × iter)。≤ 100% 物理上界。\n\n"
            f"**MFU 贡献** = 0（无 useful FLOPs，只占 wall clock）。\n\n"
            f"**拆解**（per-die wall-clock 占比，四项相加 ≈ 上面 other 繁忙比；"
            f"括号是占 other 自身的份额）：\n"
            f"- 🌀 **PP 气泡 (bubble)**：{_per_die_pct(other_bubble_s)} "
            f"（占 other {_share(other_bubble_s)}）"
            f" — PP 流水线 warmup/cooldown 空泡；`pp=1` 时为 0\n"
            f"- 🐢 **Straggler tax**：{_per_die_pct(other_straggler_s)} "
            f"（占 other {_share(other_straggler_s)}）"
            f" — 集群级慢卡惩罚，公式 `3% + log10(n_gpus)·1.5%`（8 卡 ~4.4%，8192 卡 ~9%）\n"
            f"- 💥 **HBM 带宽争抢**：{_per_die_pct(other_hbm_s)} "
            f"（占 other {_share(other_hbm_s)}）"
            f" — comm 跟 compute 并发抢 HBM 带宽的 stall\n"
            f"- 🚀 **Kernel launch overhead**：{_per_die_pct(other_launch_s)} "
            f"（占 other {_share(other_launch_s)}）"
            f" — host-side CUDA/CANN 下发是 serialized 的，每个 kernel 约 "
            f"{launch_per_op_us:.1f} μs；本 iter `{other_launch_n}` 个 compute "
            f"算子累计 {other_launch_s*1e3:.1f} ms。CUDA Graph / torch.compile "
            f"可压到 ~0.5 μs/op (10× 改善方向)"
        )

        # 列数按 stream 数量定（最多 6 列：Cube / FA / Vector / Comm / Copy / Other）
        sw_cols = st.columns(min(len(stream_wc_frac), 6))
        for col, (stream_name, frac) in zip(
            sw_cols, sorted(stream_wc_frac.items(), key=lambda kv: -kv[1])
        ):
            contrib = stream_mfu_contrib.get(stream_name, 0.0)
            contrib_str = (
                f"MFU 贡献 {contrib*100:.2f}pp"
                if contrib > 1e-4 else "MFU 贡献 0（无 useful FLOPs）"
            )
            # tooltip 用静态详细说明 + 共通的口径解释
            base_help = _STREAM_HELP_BASE.get(stream_name, "")
            if stream_name == "other":
                # other 有动态数据（bubble/straggler/HBM/launch 细分）：用 dynamic 版本
                help_text = other_help
            else:
                help_text = (
                    f"{base_help}\n\n"
                    f"---\n\n"
                    f"**口径**：per-die wall clock busy = "
                    f"`{stream_name}_dur / (pp × iter)`。≤ 100% 物理上界。\n\n"
                    f"**MFU 贡献** = 该 stream 上 useful FLOPs / (peak × iter) "
                    f"≈ 繁忙比 × 平均 util。comm / copy / other 无 useful FLOPs，贡献 = 0。"
                )
            col.metric(
                f"{_display_stream(stream_name)} 繁忙",
                f"{frac*100:.1f}%",
                contrib_str,
                delta_color="off",
                help=help_text,
            )
        st.caption(
            "**这是 wall-clock 量**（已除以 pp 校正「timeline 跨 pp stage 累加」）。"
            "**正确推 MFU 的简化算法**："
            "Cube_busy × matmul_util + FlashAttn_busy × FA_util ≈ MFU 来自计算的部分。"
            "**这才是「× util ≈ MFU」可以直接套的口径**。"
            "上面 pie 的「时长 mix」% 不是 wall-clock 量，不能直接套。"
            "**MFU 贡献列** 是该公式直接代入的结果：Σ 各 stream 贡献 = MFU。"
        )

        # ── Vector 算子分项耗时表 ──────────────────────────────────
        # 把 vector stream 拆成每个 op（rmsnorm/swiglu/rope/add/mul/embedding/
        # moe_router/moe_dispatch/moe_combine/loss/optimizer）单独显示，回答
        # "vector 这 X% 到底花在哪个算子" 的问题。DSV3/V4 cube-heavy 架构下
        # vector 总占比通常 <5%，但内部 moe_combine + moe_dispatch (top_k 放大
        # IO) 是大头（~50% of vector），rmsnorm/rope 反而很小。
        _vec_op_dur: dict[str, float] = defaultdict(float)
        _vec_op_count: dict[str, int] = defaultdict(int)
        for e in result.timeline:
            if e.stream != "vector":
                continue
            _vec_op_dur[e.op_class] += (e.end - e.start)
            _vec_op_count[e.op_class] += 1
        if _vec_op_dur:
            st.markdown(
                "#### Vector 算子分项耗时",
                help=(
                    "把上面 \"Vector 繁忙\" 这一列按 op_class 拆开。\n\n"
                    "**口径**：per-die wall-clock 占比 = `op_dur / (pp × iter)`，"
                    "跟 \"Vector 繁忙\" 同口径，**全列求和 ≈ Vector 繁忙比**。\n\n"
                    "**何时关注**：vector 占比 > 5% 时大概率被 small kernel 拖累，"
                    "可考虑 kernel fusion（如 fused RMSNorm+gate / SwiGLU+down 等）。"
                ),
            )
            _vec_total_s = sum(_vec_op_dur.values())
            _vec_rows = []
            for op_cls in sorted(_vec_op_dur, key=lambda x: -_vec_op_dur[x]):
                dur_s = _vec_op_dur[op_cls]
                cnt = _vec_op_count[op_cls]
                per_evt_us = dur_s / max(cnt, 1) * 1e6
                _vec_rows.append({
                    "op_class": op_cls,
                    "事件数": f"{cnt:,}",
                    "per-event": f"{per_evt_us:.1f} µs",
                    "总耗时": fmt_time(dur_s),
                    "wall %": f"{dur_s / per_die_iter * 100:.2f}%",
                    "占 Vector %": (
                        f"{dur_s / _vec_total_s * 100:.0f}%"
                        if _vec_total_s > 0 else "—"
                    ),
                })
            st.dataframe(_vec_rows, width="stretch", hide_index=True)
            st.caption(
                f"**Vector 合计** = {fmt_time(_vec_total_s)}，"
                f"占 per-die wall clock {_vec_total_s / per_die_iter * 100:.2f}%。"
                f"（注：copy stream 是 PCIe H2D/D2H 拷贝，不在 Vector 里——"
                f"它是独立 DMA 操作。）"
            )

    if op_busy_compute:
        st.markdown("### 单算子内禀利用率")
        st.caption(
            "**这是 op 本身在它的物理单元上跑的效率**（useful FLOPs / (peak × "
            "自己 busy 时长)），跟整体 MFU 不同：MFU 还要除以整个 wall-clock "
            "iter，会被多 stream 并发 / comm idle / PP bubble 稀释。"
            "**单算子 util 高 + MFU 低 → 瓶颈在 comm/scheduling 不在 compute**。"
        )
        rows = []
        for op in sorted(op_busy_compute.keys(),
                         key=lambda k: -op_useful_compute[k]):
            busy = op_busy_compute[op]
            useful = op_useful_compute[op]
            peak = vec_peak if op in _VECTOR_OPS else cube_peak
            util = useful / (peak * busy)
            unit = "Vector(FP32)" if op in _VECTOR_OPS else "Cube/FA(BF16)"
            rows.append({
                "算子": op,
                "运行单元": unit,
                "busy (ms)": round(busy * 1e3, 2),
                "useful FLOPs": f"{useful/1e12:.1f} T",
                "Util": f"{util*100:.1f}%",
                "MFU 贡献": f"{op_useful_compute[op]*rank_mult_for_mfu / (peak_bf16_cluster * iter_s) * 100:.2f}pp",
            })
        # 也展示个聚合 "matmul" + "FA" metric
        gemm_util = (
            op_useful_compute.get("gemm", 0)
            / max(op_busy_compute.get("gemm", 1e-12) * cube_peak, 1e-12)
        )
        fa_useful = sum(
            op_useful_compute.get(k, 0) for k in ("mla_attn", "flash_attn")
        )
        fa_busy = sum(
            op_busy_compute.get(k, 0) for k in ("mla_attn", "flash_attn")
        )
        fa_util = fa_useful / max(fa_busy * cube_peak, 1e-12) if fa_busy > 0 else 0.0
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(
            "matmul (gemm) util",
            f"{gemm_util*100:.1f}%",
            help="gemm 算子在 cube 上跑时的有效 FLOPs / cube peak。"
                 "典型 H800/A100 0.65-0.85，Ascend 920/950 0.55-0.75。",
        )
        mc2.metric(
            "FA util",
            f"{fa_util*100:.1f}%",
            help="mla_attn / flash_attn 在 FA 单元跑时的有效 FLOPs / peak。"
                 "FA 的 softmax/scaling 让 util 通常低于 gemm。",
        )
        mc3.metric(
            "cube peak / die",
            f"{cube_peak/1e12:.0f} TFLOPS",
            help="集群单 die BF16 cube 峰值（来自 GPUSpec.fp16_tflops）。",
        )
        mc4.metric(
            "vector peak / die",
            f"{vec_peak/1e12:.0f} TFLOPS",
            help="vector / CUDA-core FP32 峰值，rmsnorm/swiglu/optimizer 用它做分母。",
        )

        st.dataframe(rows, width="stretch",
                     height=min(36 * (len(rows) + 1) + 10, 360))

    st.markdown(
        f"**有效 FLOPs**：{result.total_useful_flops/1e15:.2f} P  •  "
        f"**硬件 FLOPs**：{result.total_hw_flops/1e15:.2f} P  •  "
        f"**总通信耗时**：{fmt_time(result.total_comm_time)}  •  "
        f"**气泡**：{fmt_time(result.bubble_time)}  •  "
        f"**P95**：{fmt_time(result.iter_time_p95)}  •  "
        f"**置信度**：{result.confidence}"
    )

    st.markdown("### 通信分项耗时")
    comm_by_subclass: dict[str, float] = defaultdict(float)
    comm_count: dict[str, int] = defaultdict(int)
    for e in result.timeline:
        if e.node_type != "comm":
            continue
        if e.extras.get("zero3"):
            if e.op_class == "allgather":
                key = "ZeRO-3 layer AG (params)"
            elif e.op_class == "reducescatter":
                key = "ZeRO-3 layer RS (grads)"
            else:
                key = f"ZeRO-3 {e.op_class}"
        elif e.extras.get("hsdp_xgroup"):
            key = "HSDP 跨 group AR (DDP grad sync)"
        elif e.extras.get("zero2_grad"):
            key = "ZeRO-2 grad RS (ReduceScatter)"
        elif e.extras.get("zero2_param"):
            key = "ZeRO-2 param AG (AllGather, optim 后)"
        elif "dp_grad_allreduce" in e.name:
            key = "ZeRO-1 grad sync (AllReduce)"
        elif "tp_allreduce" in e.name or (e.op_class == "allreduce" and "L" in e.name):
            key = "TP AllReduce (per-layer)"
        elif e.op_class == "alltoall":
            key = "EP AllToAll (MoE)"
        elif e.op_class == "p2p":
            key = "PP P2P (stage 边界)"
        elif e.op_class in ("allgather", "reducescatter", "broadcast"):
            key = f"{e.op_class} (其他)"
        else:
            key = e.op_class
        comm_by_subclass[key] += max(e.end - e.start, 0)
        comm_count[key] += 1
    iter_ms = max(metrics.iter_time * 1e3, 1.0)
    if comm_by_subclass:
        comm_rows = []
        for k in sorted(comm_by_subclass.keys(), key=lambda x: -comm_by_subclass[x]):
            comm_rows.append({
                "通信类别": k,
                "总耗时 (ms)": round(comm_by_subclass[k] * 1e3, 1),
                "占 iter": f"{comm_by_subclass[k]*1e3 / iter_ms * 100:.1f}%",
                "事件数": comm_count[k],
                "平均单事件 (ms)": round(comm_by_subclass[k] * 1e3 / comm_count[k], 3),
            })
        st.dataframe(comm_rows, width="stretch", height=min(36 * (len(comm_rows) + 1) + 10, 280))
        st.caption(
            "通信总耗时是 timeline 上 comm stream 的事件累加（同一卡上 comm stream 已"
            "考虑 overlap 折扣）。\n"
            "- **ZeRO-1 grad sync (AllReduce)**：grads 不分片，单次 AR\n"
            "- **ZeRO-2 grad RS / param AG**：grads 分片 → bwd 后 ReduceScatter；"
            "  optim 本地更新 1/dp 分片 → AllGather 还原 BF16 working params。"
            "  两者 bytes 总量 ≈ ZeRO-1 AR 的 ring 拆解\n"
            "- **ZeRO-3 layer AG/RS**：仅在 zero_stage=3 时出现；ZeRO-3 字节按 m 个"
            "  microbatch 摊平计入（per-mb graph × m → 总通信量等于真实每 iter 一次 AG/RS）"
        )
    else:
        st.caption("当前策略没有通信事件（attn_dp=tp=pp=ep=sp=1）。")

    st.markdown("### 耗时 Top 20 事件")
    events_sorted = sorted(
        result.timeline, key=lambda e: e.end - e.start, reverse=True
    )[:20]
    st.dataframe([
        {
            "事件名": e.name[:60], "phase": e.phase, "算子": e.op_class,
            "stream": e.stream,
            "start_ms": round(e.start * 1e3, 3),
            "耗时 (ms)": round((e.end - e.start) * 1e3, 3),
            "FLOPs": f"{e.flops_useful/1e9:.2f}G" if e.flops_useful else "-",
        }
        for e in events_sorted
    ], width="stretch", height=420)


if __name__ == "__main__":
    st.set_page_config(page_title="仿真器", layout="wide")
    st.title("仿真器")
    render()
