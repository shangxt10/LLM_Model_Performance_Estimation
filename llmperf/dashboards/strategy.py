"""策略矩阵 dashboard —— 一个 (模型, 集群) 上 tp × pp 的合法性 / MFU 热图."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.dashboards.common import (
    cluster_default_index,
    get_shared_model_overrides,
    model_default_index,
    sensible_pp_candidates,
    sensible_tp_candidates,
    seq_len_select_slider,
)


@st.cache_data(show_spinner="正在扫 (tp × pp) ...")
def _sweep(
    model_name: str, cluster_name: str, tps: tuple[int, ...], pps: tuple[int, ...],
    seq_len: int, sched: str, zero: int, recompute: str,
    target_global_batch: int,
) -> list[dict]:
    """对每个 (tp, pp) 组合仿真。global_batch 锁 target，
    num_microbatches = target / dp，所有策略处理同等 tokens。"""
    rows: list[dict] = []
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    # 全量训练锁 BF16（与 auto_pick / sweep 一致）
    amp = "bf16"

    for tp in tps:
        for pp in pps:
            denom = tp * pp
            if denom == 0 or cluster.total_dies % denom != 0:
                continue
            dp = cluster.total_dies // denom
            # global_batch 锁 target → m = target / dp
            if target_global_batch % dp != 0:
                rows.append({
                    "tp": tp, "pp": pp, "attn_dp": dp, "ep": None,
                    "legal": False,
                    "error": f"global_batch {target_global_batch} 不能被 dp {dp} 整除",
                })
                continue
            n_mb = target_global_batch // dp
            if pp > 1 and n_mb < pp:
                rows.append({
                    "tp": tp, "pp": pp, "attn_dp": dp, "ep": None,
                    "legal": False,
                    "error": f"m={n_mb} < pp={pp} (warmup 不够)",
                })
                continue
            ep = None
            if model.is_moe and model.num_routed_experts:
                cand = min(model.num_routed_experts, dp)
                while dp % cand != 0 and cand > 1:
                    cand -= 1
                ep = cand if cand > 1 else None
            try:
                strategy = ParallelStrategy(
                    attn_dp=dp, tp=tp, pp=pp, ep=ep, sp=1,
                    zero_stage=zero, recompute=recompute, amp_dtype=amp,
                    pp_schedule=sched, num_microbatches=n_mb,
                    seq_len=seq_len, micro_batch=1,
                )
            except Exception:  # noqa: BLE001
                continue
            cfg = {"model": model_name, "cluster": cluster_name,
                   "strategy": strategy.model_dump(),
                   "model_overrides": get_shared_model_overrides()}
            try:
                val, result, metrics = run_simulation(cfg)
                # 单卡 per-iter recompute 耗时 = breakdown["recompute"] / pp
                # （breakdown 累加了所有 stage 的 recompute；单卡只跑一个 stage）
                rc_per_rank_ms = result.breakdown.get("recompute", 0.0) / max(pp, 1) * 1e3
                rows.append({
                    "tp": tp, "pp": pp, "attn_dp": dp, "ep": ep, "m": n_mb,
                    "mfu": metrics.mfu_bf16 * 100,
                    "hfu": metrics.hfu * 100,
                    "iter_ms": metrics.iter_time * 1e3,
                    "recompute_ms": rc_per_rank_ms,
                    "recompute_pct": rc_per_rank_ms / max(metrics.iter_time * 1e3, 1.0) * 100,
                    "mem_gb": val.memory.total / 1e9,
                    "status": val.memory_status,
                    "legal": True,
                })
            except SystemExit as e:
                rows.append({
                    "tp": tp, "pp": pp, "attn_dp": dp, "ep": ep, "m": n_mb,
                    "legal": False, "error": str(e),
                })
    return rows


_MEM_STATUS_ZH = {"safe": "安全", "swap": "swap", "oom": "OOM"}

# 跟 overview.py / common.py 一致的 sidebar key_prefix
_SHARED_PREFIX = "shared"


def _build_overrides_for_strategy_row(
    model_name: str, cluster_name: str, row: dict, seq_len: int,
    pp_sched: str, zero: int, recompute: str,
) -> dict:
    """构造策略矩阵 Top 10 行对应的 sidebar overrides dict（widget key → value）。

    返回的 dict 由 common.render_apply_link_button 序列化进 cfg query
    param；新窗口打开 app.py 时 sidebar 在 widget 实例化前 consume 它。
    """
    moe_ep_val = row.get("ep")
    moe_ep_val = moe_ep_val if isinstance(moe_ep_val, int) and moe_ep_val > 1 else None
    dp_total = row.get("attn_dp", 1)
    dp_data_val = max(1, dp_total // max(moe_ep_val or 1, 1))

    seq_options = [1024, 2048, 4096, 8192, 16384, 32768]
    seq_val = seq_len if seq_len in seq_options else min(
        seq_options, key=lambda x: abs(x - seq_len),
    )

    overrides: dict = {
        f"{_SHARED_PREFIX}_preset": "（自由配置）",
        f"{_SHARED_PREFIX}_preset_applied": None,
        f"{_SHARED_PREFIX}_model": model_name,
        f"{_SHARED_PREFIX}_cluster": cluster_name,
        f"{_SHARED_PREFIX}_seq": seq_val,
        f"{_SHARED_PREFIX}_auto": False,
        f"{_SHARED_PREFIX}_dp_mode": "dp_data × ep（paper 风格）",
        f"{_SHARED_PREFIX}_dp_data": dp_data_val,
        f"{_SHARED_PREFIX}_ep": moe_ep_val,
        f"{_SHARED_PREFIX}_tp": row["tp"],
        f"{_SHARED_PREFIX}_pp": row["pp"],
        f"{_SHARED_PREFIX}_mb": 1,
        f"{_SHARED_PREFIX}_nmb_manual": row.get("m", 1),
        f"{_SHARED_PREFIX}_zero": zero,
        f"{_SHARED_PREFIX}_amp": "bf16",
        f"{_SHARED_PREFIX}_rec_manual": recompute,
        f"{_SHARED_PREFIX}_pp_sched_manual": pp_sched,
        f"{_SHARED_PREFIX}_nchunks_manual": 1,
        # 显式重置 offload + HSDP，避免之前从 Overview 应用的状态泄漏（策略矩阵
        # 扫描默认不带这些字段，应当走 "无 offload + 纯 FSDP"）。
        f"{_SHARED_PREFIX}_offload_manual": False,
        f"{_SHARED_PREFIX}_hsdp_group_manual": None,
    }
    return overrides


def render(key_prefix: str = "strat") -> None:
    st.subheader("策略矩阵")
    st.caption(
        "对一个（模型, 集群）扫描 tp × pp 组合，按 MFU (BF16-norm) / iter_time / "
        "显存上色显示热图。"
    )

    c1, c2 = st.columns(2)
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

    cs1, cs2, cs3, cs4, cs5, cs6 = st.columns(6)
    with cs1:
        seq_len = seq_len_select_slider("训练序列长度 seq_len", key=f"{key_prefix}_seq")
    with cs2:
        pp_sched = st.selectbox(
            "PP 调度",
            ["1f1b", "dualpipe", "zb1p", "gpipe", "interleaved_1f1b"],
            index=0, key=f"{key_prefix}_sched",
        )
    with cs3:
        zero = st.selectbox(
            "ZeRO 阶段", [1, 2, 3], index=1, key=f"{key_prefix}_zero"
        )
    with cs4:
        recompute = st.selectbox(
            "重计算", ["none", "selective", "full"], index=1, key=f"{key_prefix}_rec"
        )
    with cs5:
        target_gb_log2 = st.slider(
            "global_batch (log2)", 6, 14, 11,
            key=f"{key_prefix}_gb",
            help=(
                "所有策略锁同一 GBS（global batch size），"
                "m = global_batch/dp。\n\n"
                "GBS = MBS × num_microbatches × DP × GAS\n"
                "      (本扫描固定 MBS=1, GAS=1，每 cell 的 num_mb 由 dp 推算)"
            ),
        )
        target_global_batch = 2 ** target_gb_log2
        st.caption(
            f"GBS = **{target_global_batch}** sequences  "
            f"(= 1 × m × dp × 1，m 随 cell dp 变化)"
        )
    with cs6:
        color_by_label = st.selectbox(
            "上色维度",
            ["MFU % (BF16)", "iter 耗时 (ms)", "显存 (GB)"],
            key=f"{key_prefix}_color",
        )

    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    total_dies = cluster.total_dies
    gpus_per_node = cluster.nodes[0].gpus_per_node * cluster.nodes[0].gpu_specs.dies_per_package

    # 只保留 production-realistic 的 TP（power-of-2 且能整除 attn heads + kv heads）
    # 和 PP（整除 num_layers 或 2 的幂，避免 pp=7/14 这种"理论合法但实际 NCCL/HCCL
    # 不支持"的奇异 shape）。
    tps = [tp for tp in sensible_tp_candidates(model, max_tp=gpus_per_node)
           if total_dies % tp == 0]
    pps = [pp for pp in sensible_pp_candidates(model, max_pp_target=max(1, model.num_layers // 2))
           if total_dies % pp == 0]

    rows = _sweep(
        model_name, cluster_name, tuple(tps), tuple(pps),
        seq_len, pp_sched, zero, recompute, target_global_batch,
    )

    if not rows:
        st.warning("没有可评估的 (tp, pp) 组合。")
        return

    grid = np.full((len(pps), len(tps)), np.nan)
    text_grid = [["" for _ in tps] for _ in pps]
    for r in rows:
        j = tps.index(r["tp"])
        i = pps.index(r["pp"])
        if r.get("legal"):
            if color_by_label.startswith("MFU"):
                grid[i, j] = r["mfu"]
                text_grid[i][j] = f"{r['mfu']:.1f}%\n{r['status'][0]}"
            elif color_by_label.startswith("iter"):
                grid[i, j] = r["iter_ms"]
                text_grid[i][j] = f"{r['iter_ms']:.0f}ms"
            else:
                grid[i, j] = r["mem_gb"]
                text_grid[i][j] = f"{r['mem_gb']:.0f}GB\n{r['status'][0]}"
        else:
            text_grid[i][j] = "OOM"

    fig = go.Figure(data=go.Heatmap(
        z=grid,
        x=[f"tp={t}" for t in tps],
        y=[f"pp={p}" for p in pps],
        colorscale="Viridis",
        text=text_grid,
        texttemplate="%{text}",
        textfont={"size": 11},
        hoverongaps=False,
    ))
    fig.update_layout(
        title=f"{model_name} 在 {cluster_name} 上 —— {color_by_label}",
        xaxis_title="TP", yaxis_title="PP", height=560,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_heatmap")

    legal_rows = [r for r in rows if r.get("legal")]
    if color_by_label.startswith("MFU"):
        legal_rows.sort(key=lambda r: -r["mfu"])
    elif color_by_label.startswith("iter"):
        legal_rows.sort(key=lambda r: r["iter_ms"])
    else:
        legal_rows.sort(key=lambda r: r["mem_gb"])

    st.markdown(f"### Top 10 策略 —— 按 {color_by_label} 排序")
    top10 = legal_rows[:10]
    # 全部 str 避免 pyarrow ArrowTypeError (混合 None/int/float 列)
    table_data = [
        {
            "tp": str(r["tp"]), "pp": str(r["pp"]), "attn_dp": str(r["attn_dp"]),
            "ep": str(r["ep"]) if r["ep"] is not None else "—",
            "m": str(r["m"]) if "m" in r else "—",
            "MFU % (BF16)": f"{r['mfu']:.2f}",
            "HFU %": f"{r.get('hfu', 0.0):.2f}",
            "iter (ms)": f"{r['iter_ms']:.1f}",
            "recompute (ms)": f"{r.get('recompute_ms', 0.0):.1f}",
            "recompute % iter": f"{r.get('recompute_pct', 0.0):.1f}",
            "显存 (GB)": f"{r['mem_gb']:.1f}",
            "显存状态": str(_MEM_STATUS_ZH.get(r["status"], r["status"])),
        }
        for r in top10
    ]
    # 行可选 —— 选中后下面会出现"应用到 sidebar"按钮
    event = st.dataframe(
        table_data, width="stretch",
        selection_mode="single-row",
        on_select="rerun",
        key=f"{key_prefix}_top10_table",
    )
    selected_idxs = (
        event.selection.rows if event and hasattr(event, "selection") else []
    )
    if selected_idxs and selected_idxs[0] < len(top10):
        sel_row = top10[selected_idxs[0]]
        ac1, ac2 = st.columns([3, 1])
        with ac1:
            ep_str = f" ep={sel_row['ep']}" if sel_row.get('ep') else ""
            st.success(
                f"✅ 已选中 **tp={sel_row['tp']} × pp={sel_row['pp']} "
                f"× attn_dp={sel_row['attn_dp']}{ep_str}, m={sel_row['m']}**"
                f"（MFU {sel_row['mfu']:.1f}%，iter {sel_row['iter_ms']:.0f}ms，"
                f"显存 {sel_row['mem_gb']:.0f}GB）。"
                f"点右侧按钮在新窗口打开 **Timeline** 看 GPU profiler 视图，"
                f"sidebar / 仿真器 / 显存分解 也自动同步这套策略。"
            )
        with ac2:
            from llmperf.dashboards.common import render_apply_link_button
            _overrides = _build_overrides_for_strategy_row(
                model_name, cluster_name, sel_row, seq_len,
                pp_sched, zero, recompute,
            )
            render_apply_link_button(_overrides)   # 默认 label "⚡ 打开此 模型x集群", tab="tl"
    st.caption(
        "**recompute (ms)** = 单卡每 iter 花在重计算上的耗时（HFU - MFU 的物理来源）。"
        "选 `recompute=full` 时这一列会显著增大；`none` 时为 0。"
        "**选中任一行** 可一键在新窗口打开 Timeline 看 GPU profiler 视图。"
    )


if __name__ == "__main__":
    st.set_page_config(page_title="策略矩阵", layout="wide")
    st.title("策略矩阵")
    render()
