"""显存建模 dashboard —— doc/dashboards/module_dashboards.md §4."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.dashboards.common import (
    COLORS,
    cluster_default_index,
    fmt_bytes,
    get_shared_config,
    model_default_index,
    seq_len_select_slider,
)
from llmperf.models.memory_model import MemoryModel


def render(key_prefix: str = "mem") -> None:
    st.subheader("显存建模 (memory_model)")
    st.caption(
        "单卡显存分解 —— 参数 / 梯度 / 优化器 / master / 激活 / 通信 / PP / 碎片。"
        "**默认 DSV3 paper 配置 (H800×2048, dp_data=2 ep=64 pp=16 m=32 selective)**。"
        "设计文档：parallel_strategy.md §3。"
    )

    # 优先用 sidebar 共享配置；shared==None 时走自带 widgets
    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, _rationale = shared
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
        _render_memory_after_strategy(key_prefix, model_name, cluster_name, strategy)
        return

    c1, c2 = st.columns(2)
    with c1:
        models = list(MODEL_REGISTRY.keys())
        model_name = st.selectbox(
            "模型", models,
            index=model_default_index(models),       # DeepSeekV3
            key=f"{key_prefix}_model",
        )
    with c2:
        clusters = list(CLUSTER_REGISTRY.keys())
        cluster_name = st.selectbox(
            "集群", clusters,
            index=cluster_default_index(clusters),   # NV_H800_IB_2048
            key=f"{key_prefix}_cluster",
        )

    # ── DP 输入方式：paper 风格 (dp_data + ep) 还是 legacy (dp 含 ep) ──
    # 默认 paper 风格，匹配 DSV3 论文 §3.3 (DP=2, EP=64, PP=16)
    dp_mode = st.radio(
        "DP 输入方式",
        options=["数据副本数 (paper 风格: dp_data × ep)",
                 "全 DP ranks (legacy: dp 含 ep)"],
        index=0,
        horizontal=True,
        key=f"{key_prefix}_dp_mode",
        help="paper 风格：dp 只表示数据副本数，ep 单独写。最终 dp_legacy = dp_data × ep。",
    )

    cs1, cs2, cs3, cs4 = st.columns(4)
    with cs1:
        if dp_mode.startswith("数据"):
            dp_data = int(st.number_input(
                "dp_data (数据副本)", min_value=1, max_value=8192, value=2, step=1,
                key=f"{key_prefix}_dp_data",
                help="DSV3 paper: dp_data=2, ep=64",
            ))
        else:
            dp_input = int(st.number_input(
                "dp (含 ep)", min_value=1, max_value=8192, value=8, step=1,
                key=f"{key_prefix}_dp",
            ))
    with cs2:
        tp = st.slider("tp", 1, 16, 1, step=1, key=f"{key_prefix}_tp")
    with cs3:
        pp = st.slider("pp", 1, 32, 16, step=1, key=f"{key_prefix}_pp")
    with cs4:
        ep = st.selectbox(
            "ep（仅 MoE）",
            # **Y 修 (2026-05)**: 加 384/512/768/1024 让大 expert 模型可选
            [None, 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024],
            index=7,    # 默认 64 (paper)
            key=f"{key_prefix}_ep",
        )

    # 计算 legacy dp = dp_data × ep
    if dp_mode.startswith("数据"):
        dp = dp_data * (ep or 1)
        st.caption(
            f"⇒ 集群拓扑：dp = dp_data × ep = {dp_data} × {ep or 1} = **{dp}** "
            f"(总卡数 dp × tp × pp = {dp} × {tp} × {pp} = **{dp * tp * pp}**)"
        )
    else:
        dp = dp_input
        st.caption(
            f"⇒ dp_data = dp / ep = {dp} / {ep or 1} = **{dp // (ep or 1)}** "
            f"(总卡数 dp × tp × pp = {dp * tp * pp})"
        )

    cs5, cs6, cs7, cs8 = st.columns(4)
    with cs5:
        # DSV3 paper §3.5 明文用 ZeRO-1（仅 optim state 分片）
        zero = st.selectbox("ZeRO 阶段", [0, 1, 2, 3], index=1, key=f"{key_prefix}_zero")
    with cs6:
        # DSV3 paper §3.5 用 sublayer (re-RMSNorm + re-preMoE + re-MoEGate)，
        # 默认它跟 paper 配置对齐
        recompute = st.selectbox(
            "重计算策略",
            ["none", "selective", "sublayer", "full", "fine_grained"],
            index=2,            # sublayer (paper §3.5)
            key=f"{key_prefix}_rec",
            help=(
                "Megatron paper §4 公式实际等价表：\n"
                "  none/selective: bsd × 34 per layer (FA universal 让两者等价)\n"
                "  sublayer: × 0.6 (paper §3.5 重算 RMSNorm + pre-MoE + Gating)\n"
                "  full:     × 0.15 (仅留 IO)"
            ),
        )
    with cs7:
        amp = st.selectbox(
            "训练精度", ["bf16", "fp8", "fp16", "fp32"], index=0, key=f"{key_prefix}_amp"
        )
    with cs8:
        seq_len = seq_len_select_slider("训练序列长度 seq_len", key=f"{key_prefix}_seq")

    cs9, cs10 = st.columns(2)
    with cs9:
        micro_batch = st.slider("micro_batch", 1, 8, 1, key=f"{key_prefix}_mb")
    with cs10:
        # 关键：之前没暴露 num_microbatches → 默认 1 → inflight=1 → 激活漏算 16×
        # paper m=32, PP=16 → inflight=16，激活 ~80 GB（recompute=none 时 OOM 显然）
        num_microbatches = int(st.number_input(
            "num_microbatches", min_value=1, max_value=256, value=32, step=1,
            key=f"{key_prefix}_nmb",
            help="DSV3 paper m=32。inflight = min(pp, m) 决定 1F1B/DualPipe 激活峰值",
        ))

    # PP schedule 控制（影响 per-stage inflight 公式）。paper 用 dualpipe
    cs11, cs12 = st.columns([3, 1])
    with cs11:
        # **PP 只留 DualPipe-V (2026-05-29, 用户要求)**: 只提供 dualpipe_v;
        # 其余 schedule 闭式公式仍在 (手动 YAML 可选), 但 UI 不再列。
        pp_schedule = st.radio(
            "PP schedule",
            ["dualpipe_v"],
            index=0,
            horizontal=True,
            key=f"{key_prefix}_pp_schedule",
            help=(
                "DualPipe-V (cut-in-half): 单 stage activation (≈(d+1)/2 mb 在飞),\n"
                "  比 DualPipe 显存减半; PP p2p 流量加倍。 其余 schedule 已收起\n"
                "  (autopick / UI 只用 dualpipe_v; 手动 YAML 仍可填别的走闭式公式)。"
            ),
        )
    with cs12:
        num_chunks_in = int(st.number_input(
            "num_chunks (v)", min_value=1, max_value=16, value=1, step=1,
            key=f"{key_prefix}_nchunks",
            help="仅 interleaved_1f1b 有效；每 stage 切 v chunks，激活 ≈ 1F1B × (1 + (v-1)/v)",
            disabled=(pp_schedule != "interleaved_1f1b"),
        ))

    strategy = ParallelStrategy(
        attn_dp=dp, tp=tp, pp=pp, ep=ep, zero_stage=zero, recompute=recompute,
        amp_dtype=amp, seq_len=seq_len, micro_batch=micro_batch,
        num_microbatches=num_microbatches,
        pp_schedule=pp_schedule,
        num_chunks=num_chunks_in,
    )
    _render_memory_after_strategy(key_prefix, model_name, cluster_name, strategy)


def _render_memory_after_strategy(
    key_prefix: str, model_name: str, cluster_name: str, strategy,
) -> None:
    """Render memory analysis given a built strategy. Shared between sidebar
    and standalone code paths."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]

    # 把 strategy 字段铺平给后面的代码用（原 widgets 路径用的就是这些局部名）
    pp = strategy.pp
    pp_schedule = strategy.pp_schedule
    num_microbatches = strategy.num_microbatches
    recompute = strategy.recompute

    mm = MemoryModel(cluster)
    try:
        breakdown = mm.estimate(model, strategy)
        err = None
    except Exception as e:
        breakdown = None
        err = str(e)

    cap_bytes = cluster.nodes[0].gpu_specs.memory_capacity

    if err or breakdown is None:
        st.error(err or "显存模型估算失败")
        return

    total = breakdown.total
    pct = total / cap_bytes * 100
    if pct <= 85:
        status_zh = "安全"
        color = COLORS["high"]
    elif pct <= 100:
        status_zh = "swap"
        color = COLORS["medium"]
    else:
        status_zh = "OOM"
        color = COLORS["low"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("单卡总占用", fmt_bytes(total), f"{pct:.1f}%")
    m2.metric(
        "静态部分（小）",
        fmt_bytes(breakdown.static_total),
        "参数 + 梯度 + 优化器 + master",
    )
    m3.metric(
        "运行时峰值",
        fmt_bytes(breakdown.runtime_total),
        "激活 + 通信 / PP 缓冲",
    )
    m4.markdown(
        f"**容量**：{fmt_bytes(cap_bytes)}  \n"
        f"**状态**：<span style='color:{color}'>{status_zh}</span>",
        unsafe_allow_html=True,
    )

    # Per-component 并行 table (always visible) + GBS 指标
    st.markdown("**Per-component 并行**")
    from llmperf.dashboards.common import (
        render_component_table,
        render_gbs_metric,
    )
    render_component_table(strategy)
    render_gbs_metric(strategy)

    # ── 顶部图：按组件分组堆叠 ─────────────────────────────────────────────
    # 4 列（attention / dense FFN / MoE expert+router / embed+norm），每列堆叠
    # [param + grad + optim + master + activation]。column label 加显式 TP 让
    # 用户一眼看清这一列对应哪个 component 的 TP/EP 切法。
    components = [
        (f"Attention (TP={strategy.attn_tp})",
         breakdown.param_attention_bytes,
         breakdown.activation_attention_bytes),
        (f"Dense FFN (TP={strategy.dense_ffn_tp})",
         breakdown.param_dense_ffn_bytes,
         breakdown.activation_ffn_bytes),
        (f"MoE Expert+Router (TP={strategy.moe_tp}×EP={strategy.moe_ep})",
         breakdown.param_moe_expert_bytes + breakdown.param_router_bytes,
         0.0),  # MoE expert 激活已归入 ffn 那一列（公式不分 MoE/dense）
        ("Embed+Head+Norm",
         breakdown.param_embed_lm_head_bytes + breakdown.param_norm_bytes,
         0.0),
    ]
    # param_total 占比 → 给每组件按比例分摊 grad/optim/master（避免重复算 ZeRO 路径）
    param_total = sum(p for _, p, _ in components) or 1.0
    fig_comp = go.Figure()
    cats_x = [name for name, _, _ in components]
    # 堆叠 5 层
    fig_comp.add_trace(go.Bar(
        name="Param", x=cats_x,
        y=[p / 1e9 for _, p, _ in components],
        marker_color="#1565C0",
        text=[fmt_bytes(p) for _, p, _ in components],
        textposition="inside",
    ))
    fig_comp.add_trace(go.Bar(
        name="Grad", x=cats_x,
        y=[breakdown.grad_bytes * (p / param_total) / 1e9
           for _, p, _ in components],
        marker_color="#EF6C00",
    ))
    fig_comp.add_trace(go.Bar(
        name="Optim", x=cats_x,
        y=[breakdown.optim_bytes * (p / param_total) / 1e9
           for _, p, _ in components],
        marker_color="#6A1B9A",
    ))
    fig_comp.add_trace(go.Bar(
        name="Master", x=cats_x,
        y=[breakdown.master_bytes * (p / param_total) / 1e9
           for _, p, _ in components],
        marker_color="#00838F",
    ))
    fig_comp.add_trace(go.Bar(
        name="Activation", x=cats_x,
        y=[a / 1e9 for _, _, a in components],
        marker_color="#2E7D32",
        text=[fmt_bytes(a) if a > 0 else "" for _, _, a in components],
        textposition="inside",
    ))
    fig_comp.update_layout(
        title="按组件分组堆叠（参数 / 梯度 / 优化器 / Master / 激活）",
        barmode="stack",
        yaxis_title="GB",
        height=420,
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig_comp, width="stretch", key=f"{key_prefix}_comp")
    st.caption(
        "组件分组解读：Attention 包含 QKV/O/MLA-LoRA；Dense FFN 仅非 MoE 层；"
        "MoE Expert+Router 含 routed + shared 专家 FFN（ EP 分片）+ router 矩阵；"
        "Embed+Head+Norm 含词嵌入 + LM head + 全部 RMSNorm。激活按 Megatron "
        "Selective Activation Recomputation 公式拆 attn (5+10/tp) vs ffn (5+14/tp)，"
        "MoE 与 Dense FFN 共享同一 ffn 列。Grad/Optim/Master 按 Param 占比分摊。"
    )

    # ── PP 在飞激活分布 —— 显式展示 PP 如何决定激活显存 ────────────────────
    # 仅 PP > 1 时显示（单 stage 没有 stage 间差异）。
    # 用 getattr 兜底：streamlit hot-reload 可能拿到旧 MemoryBreakdown bytecode
    # （dataclass 加字段时这种情况偶发），与其崩 tab 不如静默跳过该 section。
    per_stage_total = getattr(breakdown, "per_stage_activation_bytes", None) or []
    per_stage_inflight = getattr(breakdown, "per_stage_inflight", None) or []
    per_stage_attn = getattr(breakdown, "per_stage_attn_bytes", None) or []
    per_stage_ffn = getattr(breakdown, "per_stage_ffn_bytes", None) or []
    per_stage_layers_list = getattr(breakdown, "per_stage_layers", None) or []
    pp_schedule_used = getattr(breakdown, "pp_schedule_used", pp_schedule)
    if pp > 1 and per_stage_total and per_stage_inflight:
        st.markdown("**PP 在飞激活分布（per-stage）**")
        bottleneck_idx = max(
            range(len(per_stage_total)), key=lambda i: per_stage_total[i],
        )
        bottleneck_idx = max(
            range(len(per_stage_total)), key=lambda i: per_stage_total[i],
        )

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(
            "最重 stage inflight",
            f"{max(per_stage_inflight)}",
            f"stage {per_stage_inflight.index(max(per_stage_inflight))}",
        )
        pm2.metric(
            "最轻 stage inflight",
            f"{min(per_stage_inflight)}",
            f"stage {per_stage_inflight.index(min(per_stage_inflight))}",
        )
        pm3.metric(
            "bottleneck stage",
            f"stage {bottleneck_idx}",
            fmt_bytes(per_stage_total[bottleneck_idx]),
        )
        pm4.metric(
            "schedule",
            pp_schedule_used,
            f"v={strategy.num_chunks}" if pp_schedule == "interleaved_1f1b" else "",
        )

        stages_x = list(range(len(per_stage_total)))
        attn_gb = [b / 1e9 for b in per_stage_attn]
        ffn_gb = [b / 1e9 for b in per_stage_ffn]
        fig_pp = go.Figure()
        fig_pp.add_trace(go.Bar(
            name="Attention",
            x=stages_x,
            y=attn_gb,
            marker_color=COLORS["tensorcore"],
            customdata=list(zip(
                per_stage_layers_list,
                per_stage_inflight,
            )),
            hovertemplate=(
                "Stage %{x}<br>"
                "Attention %{y:.2f} GB<br>"
                "layers=%{customdata[0]}, inflight=%{customdata[1]}"
                "<extra></extra>"
            ),
        ))
        fig_pp.add_trace(go.Bar(
            name="FFN",
            x=stages_x,
            y=ffn_gb,
            marker_color="#1565C0",                     # 深一档同家族蓝
            customdata=list(zip(
                per_stage_layers_list,
                per_stage_inflight,
            )),
            hovertemplate=(
                "Stage %{x}<br>"
                "FFN %{y:.2f} GB<br>"
                "layers=%{customdata[0]}, inflight=%{customdata[1]}"
                "<extra></extra>"
            ),
        ))
        max_total_gb = per_stage_total[bottleneck_idx] / 1e9
        fig_pp.add_hline(
            y=max_total_gb,
            line_dash="dash",
            line_color="red",
            annotation_text=f"bottleneck (stage {bottleneck_idx}, {fmt_bytes(per_stage_total[bottleneck_idx])})",
            annotation_position="top right",
        )
        title_extra = (
            f", chunks={strategy.num_chunks}"
            if pp_schedule == "interleaved_1f1b" else ""
        )
        fig_pp.update_layout(
            title=(
                f"PP 在飞激活分布 — schedule={pp_schedule_used}, "
                f"m={num_microbatches}, pp={pp}{title_extra}"
            ),
            barmode="stack",
            xaxis_title="PP stage index",
            yaxis_title="激活 (GB)",
            height=420,
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_pp, width="stretch", key=f"{key_prefix}_pp_act")

        # Stage 0 公式具象化（最重 stage 的乘积链）
        if (
            bottleneck_idx < len(per_stage_inflight)
            and bottleneck_idx < len(per_stage_layers_list)
        ):
            n0 = per_stage_inflight[bottleneck_idx]
            l0 = per_stage_layers_list[bottleneck_idx]
            r0 = breakdown.recompute_factor_used or 1.0
            st.caption(
                f"**Stage {bottleneck_idx} (bottleneck) 激活公式**："
                f"约 {fmt_bytes(breakdown.activation_per_layer_per_mb_bytes)} / layer "
                f"× {l0} 层 × inflight={n0} × recompute={r0:.2f} "
                f"= {fmt_bytes(per_stage_total[bottleneck_idx])}。"
                f"切换上方 schedule 看 inflight 阶梯如何变化（DualPipe 2× 1F1B，"
                f"Interleaved × (1+(v-1)/v)，GPipe 全 m）。"
            )

    # ── 中部图：保留原八项分解（高层视图）────────────────────────────────
    cats = [
        ("参数 Param", breakdown.param_bytes),
        ("梯度 Grad", breakdown.grad_bytes),
        ("优化器状态", breakdown.optim_bytes),
        ("master copy", breakdown.master_bytes),
        ("激活", breakdown.activation_bytes),
        ("通信 buffer", breakdown.comm_buffer_bytes),
        ("PP buffer", breakdown.pp_buffer_bytes),
        ("碎片化损耗", breakdown.fragmentation_extra),
    ]
    fig = go.Figure(go.Bar(
        x=[v / 1e9 for _, v in cats],
        y=[k for k, _ in cats],
        orientation="h",
        text=[fmt_bytes(v) for _, v in cats],
        textposition="outside",
        marker_color=COLORS["tensorcore"],
    ))
    fig.add_vline(x=cap_bytes / 1e9, line_dash="dash", line_color="red",
                  annotation_text="容量上限")
    fig.add_vline(x=cap_bytes * 0.85 / 1e9, line_dash="dot", line_color="orange",
                  annotation_text="0.85 安全线")
    fig.update_layout(
        title="单卡显存八项分解",
        xaxis_title="GB",
        height=420,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_bar")

    # ── 底部 caption：透明度信息 ──────────────────────────────────────────
    rec_factor = breakdown.recompute_factor_used or 1.0
    if rec_factor < 1.0:
        savings = breakdown.activation_bytes * (1.0 / rec_factor - 1.0)
        st.info(
            f"**重计算节省**：当前 recompute={recompute}（factor={rec_factor:.2f}），"
            f"若关闭重计算激活将增加 ~{fmt_bytes(savings)}。"
        )
    st.caption(
        f"**激活公式**：单层单 mb 约 {fmt_bytes(breakdown.activation_per_layer_per_mb_bytes)} "
        f"× {breakdown.layers_per_stage} 层 × {breakdown.inflight_microbatches} 个在飞 mb "
        f"× recompute={rec_factor:.2f} = {fmt_bytes(breakdown.activation_bytes)}"
    )
    if pp > 1:
        st.caption(
            f"**PP buffer 拆解**：send {fmt_bytes(breakdown.pp_send_bytes)} + "
            f"recv {fmt_bytes(breakdown.pp_recv_bytes)} = "
            f"{fmt_bytes(breakdown.pp_buffer_bytes)} (中间 stage 双 buffer)"
        )


if __name__ == "__main__":
    st.set_page_config(page_title="显存建模", layout="wide")
    st.title("显存建模")
    render()
