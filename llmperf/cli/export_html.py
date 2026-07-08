"""把全部可视化结果导出成静态 HTML 目录（不依赖 Streamlit）。

输出 `output/html/` 目录，包含每个 model × cluster 组合的 overview /
simulator / timeline / strategy / sweep / memory / pp 页面，加上每个集群
的 comm 和每个 GPU 类型的 op roofline。Plotly 默认走 CDN 链接（每文件
~50KB）；`--offline` 切到内联（每文件 ~3.5MB，完全离线）。

Usage:
    uv run llmperf-export-html
    uv run llmperf-export-html --output my_report --offline
"""

from __future__ import annotations

import argparse
import html
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, ClusterConfig
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.models.comm_model import CommModel, _tier_to_link
from llmperf.models.memory_model import MemoryModel
from llmperf.models.op_model import OpModel

PLOTLY_VERSION = "2.35.2"
PLOTLY_CDN_URL = f"https://cdn.plot.ly/plotly-{PLOTLY_VERSION}.min.js"


# ─────────────────────────── HTML scaffolding ───────────────────────────

_BASE_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
  color: #1a1a1a;
  background: #fafafa;
  line-height: 1.5;
}
header {
  background: linear-gradient(135deg, #1565C0, #0D47A1);
  color: white;
  padding: 18px 32px;
  position: sticky;
  top: 0;
  z-index: 100;
  box-shadow: 0 2px 6px rgba(0,0,0,0.08);
}
header h1 { margin: 0; font-size: 20px; }
header .crumb { font-size: 13px; opacity: 0.85; margin-top: 4px; }
header .crumb a { color: #BBDEFB; text-decoration: none; }
header .crumb a:hover { text-decoration: underline; }
main { padding: 24px 32px; max-width: 1400px; margin: 0 auto; }
h2 { font-size: 18px; margin-top: 32px; margin-bottom: 8px; color: #0D47A1; }
h3 { font-size: 15px; margin-top: 18px; color: #424242; }
table {
  width: 100%;
  border-collapse: collapse;
  background: white;
  font-size: 13px;
  margin: 8px 0 16px 0;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
th, td {
  padding: 8px 12px;
  text-align: left;
  border-bottom: 1px solid #eee;
}
th {
  background: #f5f7fa;
  font-weight: 600;
  color: #424242;
}
tr:hover td { background: #f9fafb; }
.metric-row {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
  margin: 12px 0;
}
.metric-card {
  background: white;
  padding: 12px 18px;
  border-radius: 8px;
  border-left: 4px solid #1565C0;
  min-width: 180px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.metric-card .label { font-size: 12px; color: #757575; }
.metric-card .value { font-size: 22px; font-weight: 600; color: #0D47A1; margin-top: 2px; }
.metric-card .delta { font-size: 11px; color: #757575; margin-top: 2px; }
.caption {
  font-size: 12px;
  color: #757575;
  background: #f5f7fa;
  padding: 8px 12px;
  border-radius: 6px;
  margin: 8px 0;
}
.warn { background: #FFF3E0; border-left: 4px solid #F57C00; padding: 10px 14px; margin: 12px 0; border-radius: 4px; font-size: 13px; }
.error { background: #FFEBEE; border-left: 4px solid #C62828; padding: 10px 14px; margin: 12px 0; border-radius: 4px; font-size: 13px; }
.fig-wrap { margin: 12px 0; background: white; border-radius: 6px; padding: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.nav-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 12px;
  margin: 16px 0;
}
.nav-card {
  background: white;
  border-radius: 8px;
  padding: 14px 18px;
  text-decoration: none;
  color: #1a1a1a;
  border: 1px solid #e0e0e0;
  transition: all 0.15s;
}
.nav-card:hover { border-color: #1565C0; box-shadow: 0 2px 8px rgba(21,101,192,0.15); transform: translateY(-1px); }
.nav-card .label { font-size: 12px; color: #757575; }
.nav-card .title { font-size: 15px; font-weight: 600; margin-top: 2px; }
.nav-card .meta { font-size: 11px; color: #999; margin-top: 4px; }
ul.section-list { padding-left: 20px; }
ul.section-list li { margin: 4px 0; }
ul.section-list a { color: #1565C0; text-decoration: none; }
ul.section-list a:hover { text-decoration: underline; }
.kvp { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; background: #f5f7fa; padding: 2px 6px; border-radius: 3px; }
"""


def _plotly_script(offline: bool) -> str:
    """Return either CDN <script> tag or inline plotly.min.js."""
    if offline:
        try:
            import plotly.offline as po
            return f"<script>{po.get_plotlyjs()}</script>"
        except Exception:
            pass
    return f'<script src="{PLOTLY_CDN_URL}"></script>'


def wrap_page(
    title: str,
    body_html: str,
    breadcrumb: list[tuple[str, str]],
    plotly_script: str,
) -> str:
    """Wrap content in standard HTML envelope."""
    crumb_html = " / ".join(
        f'<a href="{href}">{html.escape(label)}</a>' if href else html.escape(label)
        for label, href in breadcrumb
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} · llmperf</title>
  <style>{_BASE_CSS}</style>
  {plotly_script}
</head>
<body>
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="crumb">{crumb_html}</div>
  </header>
  <main>
    {body_html}
  </main>
</body>
</html>
"""


def fig_div(fig: go.Figure, div_id: str | None = None) -> str:
    """Return Plotly figure as HTML <div> (no full envelope, no inline JS)."""
    return f'<div class="fig-wrap">{fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id)}</div>'


def render_table(rows: list[dict[str, Any]], headers: list[str] | None = None) -> str:
    """Tiny HTML table renderer."""
    if not rows:
        return "<p>—</p>"
    if headers is None:
        headers = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = ""
    for r in rows:
        cells = "".join(f"<td>{html.escape(str(r.get(h, '—')))}</td>" for h in headers)
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_metric_cards(cards: list[tuple[str, str, str | None]]) -> str:
    """cards = [(label, value, delta_or_None), ...]"""
    parts = []
    for label, value, delta in cards:
        delta_html = f'<div class="delta">{html.escape(delta)}</div>' if delta else ""
        parts.append(
            f'<div class="metric-card"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>{delta_html}</div>'
        )
    return f'<div class="metric-row">{"".join(parts)}</div>'


# ─────────────────────────── Helpers ───────────────────────────


def _gpu_type_for(cluster: ClusterConfig) -> str:
    return cluster.nodes[0].gpu_type


def _safe_run(cfg: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    """Run simulation; return None on OOM / invalid."""
    try:
        return run_simulation(cfg)
    except SystemExit:
        return None
    except Exception:
        return None


def _model_safe(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


# ─────────────────────────── Tab generators ───────────────────────────


def gen_overview(model_name: str, plotly_script: str, link_for) -> str | None:
    """Per-model overview: this model on every cluster."""
    rows_data = []
    legal_rows = []
    for cluster_name in CLUSTER_REGISTRY:
        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]
        try:
            auto = auto_pick(model, cluster)
        except Exception as e:  # noqa: BLE001
            rows_data.append({"集群": cluster_name, "GPU 数": cluster.total_gpus,
                              "iter (ms)": "—", "MFU (BF16) %": "—",
                              "HFU %": "—", "tokens/gpu/s": "—",
                              "显存 GB": "—", "显存状态": f"无效: {str(e)[:30]}"})
            continue
        cfg = {"model": model_name, "cluster": cluster_name,
               "strategy": auto.strategy.model_dump()}
        result = _safe_run(cfg)
        if result is None:
            rows_data.append({"集群": cluster_name, "GPU 数": cluster.total_gpus,
                              "iter (ms)": "—", "MFU (BF16) %": "—",
                              "HFU %": "—", "tokens/gpu/s": "—",
                              "显存 GB": "—", "显存状态": "OOM / invalid"})
            continue
        val, sim_result, metrics = result
        row = {
            "集群": cluster_name,
            "GPU 数": cluster.total_gpus,
            "iter (ms)": f"{metrics.iter_time*1e3:.0f}",
            "MFU (BF16) %": f"{metrics.mfu_bf16*100:.2f}",
            "HFU %": f"{metrics.hfu*100:.2f}",
            "tokens/gpu/s": f"{metrics.tokens_per_sec_per_gpu:,.0f}",
            "显存 GB": f"{val.memory.total/1e9:.1f}",
            "显存状态": val.memory_status,
        }
        rows_data.append(row)
        legal_rows.append((cluster_name, metrics.mfu_bf16 * 100,
                           metrics.tokens_per_sec_per_gpu, metrics.iter_time * 1e3))

    body = f"<h2>{html.escape(model_name)} 模型 × 集群总览</h2>"
    body += render_table(rows_data)

    if legal_rows:
        # MFU bar chart
        fig_mfu = go.Figure(go.Bar(
            x=[r[0] for r in legal_rows], y=[r[1] for r in legal_rows],
            text=[f"{r[1]:.1f}%" for r in legal_rows], textposition="outside",
            marker_color="#1565C0",
        ))
        fig_mfu.update_layout(title=f"MFU (BF16) — {model_name}", yaxis_title="%", height=360)
        body += fig_div(fig_mfu, div_id=f"ov_mfu_{_model_safe(model_name)}")

        fig_thr = go.Figure(go.Bar(
            x=[r[0] for r in legal_rows], y=[r[2] for r in legal_rows],
            text=[f"{r[2]:,.0f}" for r in legal_rows], textposition="outside",
            marker_color="#00838F",
        ))
        fig_thr.update_layout(title=f"tokens/gpu/s — {model_name}", height=320)
        body += fig_div(fig_thr, div_id=f"ov_thr_{_model_safe(model_name)}")

    # Sub-page links
    sub_links = []
    for cluster_name in CLUSTER_REGISTRY:
        link_html = ""
        for kind, label in [("simulator", "🧮 仿真器"), ("timeline", "🕐 Timeline"),
                            ("strategy", "🎯 策略矩阵"), ("sweep", "🔎 策略扫描"),
                            ("memory", "💾 显存"), ("pp", "🚂 PP 调度")]:
            url = link_for(kind, model_name, cluster_name)
            if url:
                link_html += f'<a href="{url}">{label}</a> '
        if link_html:
            sub_links.append(f"<li><b>{cluster_name}</b>: {link_html}</li>")
    if sub_links:
        body += "<h3>该模型的子页面（按集群）</h3>"
        body += '<ul class="section-list">' + "\n".join(sub_links) + "</ul>"

    return wrap_page(
        f"{model_name} 总览",
        body,
        [("🏠 首页", "../index.html"), (f"{model_name} 总览", "")],
        plotly_script,
    )


def gen_simulator(model_name: str, cluster_name: str, plotly_script: str) -> str | None:
    """Per (model, cluster) simulator detail page."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    try:
        auto = auto_pick(model, cluster)
    except Exception:
        return None
    strategy = auto.strategy
    cfg = {"model": model_name, "cluster": cluster_name,
           "strategy": strategy.model_dump()}
    result = _safe_run(cfg)
    if result is None:
        body = f'<div class="error">策略不合法或 OOM。auto_pick: <span class="kvp">{html.escape(str(strategy.model_dump()))}</span></div>'
        return wrap_page(
            f"{model_name} / {cluster_name} 仿真器",
            body,
            [("🏠 首页", "../index.html"), ("仿真器", "")],
            plotly_script,
        )
    val, sim_result, metrics = result

    body = f"<h2>{html.escape(model_name)} 在 {html.escape(cluster_name)} — 仿真器</h2>"
    body += f'<div class="caption">策略: <span class="kvp">{html.escape(str(strategy.model_dump()))}</span><br>{html.escape(auto.rationale)}</div>'

    # Metric cards
    cards = [
        ("iter_time P50", f"{metrics.iter_time*1e3:.1f} ms", None),
        ("MFU (BF16)", f"{metrics.mfu_bf16*100:.2f}%", f"6N {metrics.mfu_6N_bf16*100:.1f}%"),
        ("MFU 算子推演 上界", f"{metrics.mfu_op_predicted*100:.2f}%", "理论上界"),
        ("HFU %", f"{metrics.hfu*100:.2f}%", None),
        ("显存", f"{val.memory.total/1e9:.1f} GB", val.memory_status),
    ]
    body += render_metric_cards(cards)

    # Phase breakdown
    if sim_result.breakdown:
        bk = sim_result.breakdown
        fig_phase = go.Figure(go.Bar(
            x=list(bk.keys()), y=[v * 1e3 for v in bk.values()],
            text=[f"{v*1e3:.1f}" for v in bk.values()], textposition="outside",
            marker_color="#1565C0",
        ))
        fig_phase.update_layout(title=f"Phase 分解 — 瓶颈 {sim_result.bottleneck_class}",
                                yaxis_title="ms", height=320)
        body += fig_div(fig_phase)

    # Stream / op donut
    op_dur: dict[str, float] = defaultdict(float)
    stream_dur: dict[str, float] = defaultdict(float)
    for entry in sim_result.timeline:
        d = max(entry.end - entry.start, 0)
        op_dur[entry.op_class] += d
        stream_dur[entry.stream] += d

    fig_op = go.Figure(go.Pie(labels=list(op_dur.keys()), values=list(op_dur.values()), hole=0.4))
    fig_op.update_layout(title="按算子类别", height=340)
    body += fig_div(fig_op)

    fig_stream = go.Figure(go.Pie(labels=list(stream_dur.keys()), values=list(stream_dur.values()), hole=0.4))
    fig_stream.update_layout(title="按 stream", height=340)
    body += fig_div(fig_stream)

    # Comm sub-class breakdown
    comm_by: dict[str, float] = defaultdict(float)
    comm_count: dict[str, int] = defaultdict(int)
    for e in sim_result.timeline:
        if e.node_type != "comm":
            continue
        if e.extras.get("zero3"):
            key = f"ZeRO-3 {e.op_class}"
        elif "dp_grad_allreduce" in e.name:
            key = "DP grad sync"
        elif e.op_class == "allreduce":
            key = "TP AR"
        elif e.op_class == "alltoall":
            key = "EP a2a"
        elif e.op_class == "p2p":
            key = "PP P2P"
        else:
            key = e.op_class
        comm_by[key] += max(e.end - e.start, 0)
        comm_count[key] += 1
    if comm_by:
        body += "<h3>通信分项</h3>"
        comm_rows = []
        iter_ms = max(metrics.iter_time * 1e3, 1.0)
        for k in sorted(comm_by, key=lambda x: -comm_by[x]):
            comm_rows.append({
                "通信类别": k,
                "总耗时 (ms)": f"{comm_by[k]*1e3:.1f}",
                "占 iter": f"{comm_by[k]*1e3/iter_ms*100:.1f}%",
                "事件数": comm_count[k],
            })
        body += render_table(comm_rows)

    # Top 20 events
    events_sorted = sorted(sim_result.timeline, key=lambda e: e.end - e.start, reverse=True)[:20]
    body += "<h3>耗时 Top 20 事件</h3>"
    top_rows = []
    for e in events_sorted:
        top_rows.append({
            "事件名": e.name[:60],
            "phase": e.phase,
            "op": e.op_class,
            "stream": e.stream,
            "start (ms)": f"{e.start*1e3:.2f}",
            "耗时 (ms)": f"{(e.end-e.start)*1e3:.3f}",
        })
    body += render_table(top_rows)

    return wrap_page(
        f"{model_name} / {cluster_name} 仿真器",
        body,
        [("🏠 首页", "../index.html"), ("仿真器", "")],
        plotly_script,
    )


def gen_timeline(model_name: str, cluster_name: str, schedule: str, plotly_script: str) -> str | None:
    """Per (model, cluster, schedule) timeline page (single rank, middle stage)."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    try:
        auto = auto_pick(model, cluster)
    except Exception:
        return None
    strategy = auto.strategy.model_copy(update={"pp_schedule": schedule})
    cfg = {"model": model_name, "cluster": cluster_name,
           "strategy": strategy.model_dump()}
    result = _safe_run(cfg)
    if result is None:
        return None
    val, sim_result, metrics = result

    pp = strategy.pp
    stage_idx = pp // 2 if pp > 1 else 0
    # Filter events to this stage + Other (cross-stage events stay)
    stage_events = []
    for e in sim_result.timeline:
        if e.stream == "other":
            stage_events.append(e)
            continue
        s = e.extras.get("stage_idx")
        if s is None or s == stage_idx:
            stage_events.append(e)

    # Build Gantt (5 lanes)
    lane_order = ["tensorcore", "flash_attn", "vector", "comm", "other"]
    lane_labels = ["Cube/TensorCore", "FlashAttention", "Vector/CUDA", "Comm", "Other"]
    lane_color = {"tensorcore": "#1565C0", "flash_attn": "#6A1B9A",
                  "vector": "#2E7D32", "comm": "#C62828", "other": "#757575"}
    comm_color = {"dp_grad_ar": "#C62828", "tp_ar": "#AD1457", "ep_a2a": "#FF6F00",
                  "pp_p2p": "#6A1B9A", "zero3_ag": "#00838F", "zero3_rs": "#558B2F"}

    def color_for(e):
        if e.stream == "comm":
            if e.extras.get("zero3"):
                if e.op_class == "allgather":
                    return comm_color["zero3_ag"]
                if e.op_class == "reducescatter":
                    return comm_color["zero3_rs"]
            if "dp_grad_allreduce" in e.name:
                return comm_color["dp_grad_ar"]
            if e.op_class == "allreduce":
                return comm_color["tp_ar"]
            if e.op_class == "alltoall":
                return comm_color["ep_a2a"]
            if e.op_class == "p2p":
                return comm_color["pp_p2p"]
        return lane_color.get(e.stream, "#999")

    fig = go.Figure()
    lane_y = {ln: i for i, ln in enumerate(lane_order)}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for e in stage_events:
        groups[(color_for(e), e.phase)].append(e)
    for (color, phase), evts in groups.items():
        if not evts:
            continue
        fig.add_trace(go.Bar(
            x=[(e.end - e.start) * 1e3 for e in evts],
            base=[e.start * 1e3 for e in evts],
            y=[lane_y.get(e.stream, 0) for e in evts],
            orientation="h",
            marker=dict(color=color, line=dict(width=0)),
            name=phase, showlegend=False,
            hovertext=[
                f"{e.name[:80]}<br>{e.op_class} / {e.phase}<br>"
                f"{e.start*1e3:.2f}→{e.end*1e3:.2f}ms ({(e.end-e.start)*1e3:.3f}ms)"
                for e in evts
            ],
            hoverinfo="text", width=0.8,
        ))
    fig.update_layout(
        title=f"Timeline (stage {stage_idx}/{pp-1}) — {model_name} / {cluster_name} / {schedule}",
        xaxis_title="时间 (ms)",
        yaxis=dict(tickmode="array", tickvals=list(range(len(lane_order))),
                   ticktext=lane_labels, range=[-0.5, len(lane_order) - 0.5]),
        height=460, barmode="overlay", margin=dict(l=160, r=20, t=60, b=50),
    )

    body = f"<h2>{html.escape(model_name)} / {html.escape(cluster_name)} Timeline</h2>"
    body += f'<div class="caption">PP={pp}, schedule={schedule}, stage_idx={stage_idx} (中段). 策略: <span class="kvp">{html.escape(str(strategy.model_dump()))}</span></div>'
    cards = [
        ("iter", f"{metrics.iter_time*1e3:.1f} ms", None),
        ("MFU (BF16)", f"{metrics.mfu_bf16*100:.2f}%", None),
        ("总事件数", f"{len(sim_result.timeline)}", f"该 stage {len(stage_events)}"),
    ]
    body += render_metric_cards(cards)
    body += fig_div(fig)

    return wrap_page(
        f"{model_name} / {cluster_name} Timeline",
        body,
        [("🏠 首页", "../index.html"), ("Timeline", "")],
        plotly_script,
    )


def gen_strategy_matrix(model_name: str, cluster_name: str, plotly_script: str,
                        target_global_batch: int = 2048) -> str | None:
    """Per (model, cluster) tp×pp heatmap."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    total = cluster.total_dies
    gpus_per_node = cluster.nodes[0].gpus_per_node * cluster.nodes[0].gpu_specs.dies_per_package

    def divisors(n, cap=32):
        return [d for d in range(1, min(n, cap) + 1) if n % d == 0]

    tps = [t for t in divisors(total, gpus_per_node) if t <= min(8, model.num_attention_heads)]
    pps = [p for p in divisors(total) if p <= max(1, model.num_layers // 2)]
    if not tps or not pps:
        return None

    grid = np.full((len(pps), len(tps)), np.nan)
    text_grid = [["" for _ in tps] for _ in pps]
    for tp in tps:
        for pp in pps:
            denom = tp * pp
            if total % denom != 0:
                continue
            dp = total // denom
            if target_global_batch % dp != 0:
                continue
            n_mb = target_global_batch // dp
            if pp > 1 and n_mb < pp:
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
                    zero_stage=2, recompute="selective", amp_dtype="bf16",
                    pp_schedule="dualpipe", num_microbatches=n_mb,
                    seq_len=4096, micro_batch=1,
                )
            except Exception:  # noqa: BLE001
                continue
            cfg = {"model": model_name, "cluster": cluster_name,
                   "strategy": strategy.model_dump()}
            r = _safe_run(cfg)
            if r is None:
                text_grid[pps.index(pp)][tps.index(tp)] = "OOM"
                continue
            _, _, m = r
            grid[pps.index(pp), tps.index(tp)] = m.mfu_bf16 * 100
            text_grid[pps.index(pp)][tps.index(tp)] = f"{m.mfu_bf16*100:.0f}%"

    fig = go.Figure(go.Heatmap(
        z=grid, x=[f"tp={t}" for t in tps], y=[f"pp={p}" for p in pps],
        colorscale="Viridis", text=text_grid, texttemplate="%{text}",
        textfont={"size": 11},
    ))
    fig.update_layout(title=f"MFU (BF16) — {model_name} / {cluster_name} (global_batch={target_global_batch})",
                      xaxis_title="TP", yaxis_title="PP", height=520)

    body = f"<h2>{html.escape(model_name)} / {html.escape(cluster_name)} 策略矩阵</h2>"
    body += f'<div class="caption">global_batch={target_global_batch}, m=global_batch/dp，所有策略处理同等 tokens 公平比较。BF16, ZeRO-2, selective recompute, DualPipe.</div>'
    body += fig_div(fig)
    return wrap_page(
        f"{model_name} / {cluster_name} 策略矩阵",
        body,
        [("🏠 首页", "../index.html"), ("策略矩阵", "")],
        plotly_script,
    )


def gen_sweep(model_name: str, cluster_name: str, plotly_script: str,
              target_global_batch: int = 2048, top_n: int = 10) -> str | None:
    """Per (model, cluster) top-N strategy sweep."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    total = cluster.total_dies
    gpus_per_node = cluster.nodes[0].gpus_per_node * cluster.nodes[0].gpu_specs.dies_per_package
    tp_cap = (model.num_attention_heads if model.attn_type in ("mla", "mla_dsa")
              else (model.num_kv_heads or model.num_attention_heads))
    schedules = ["dualpipe", "1f1b"] if model.is_moe else ["dualpipe", "1f1b"]

    rows = []
    for tp in [t for t in range(1, total + 1) if total % t == 0
               and t <= min(gpus_per_node, tp_cap, 8)]:
        for pp in [p for p in range(1, total + 1) if total % p == 0
                   and p <= max(1, model.num_layers // 2)]:
            denom = tp * pp
            if total % denom != 0:
                continue
            dp = total // denom
            if target_global_batch % dp != 0:
                continue
            n_mb = target_global_batch // dp
            if pp > 1 and n_mb < pp:
                continue
            ep_options: list[int | None] = [None]
            if model.is_moe and model.num_routed_experts:
                for c in (8, 32, 64, 128, 256, model.num_routed_experts):
                    if dp % c == 0 and c <= dp and c <= model.num_routed_experts:
                        ep_options.append(c)
            for ep in ep_options:
                for sched in schedules:
                    for zero in [2, 1]:
                        try:
                            strategy = ParallelStrategy(
                                attn_dp=dp, tp=tp, pp=pp, ep=ep, sp=1,
                                zero_stage=zero, recompute="selective", amp_dtype="bf16",
                                pp_schedule=sched, num_microbatches=n_mb,
                                seq_len=4096, micro_batch=1,
                            )
                        except Exception:  # noqa: BLE001
                            continue
                        cfg = {"model": model_name, "cluster": cluster_name,
                               "strategy": strategy.model_dump()}
                        r = _safe_run(cfg)
                        if r is None:
                            continue
                        val, _, m = r
                        if val.memory_status == "oom" or m.mfu_bf16 > 1.0:
                            continue
                        rows.append({
                            "tp": tp, "pp": pp, "attn_dp": dp, "ep": ep, "m": n_mb,
                            "zero": zero, "调度": sched,
                            "MFU (BF16)": f"{m.mfu_bf16*100:.2f}",
                            "iter (ms)": f"{m.iter_time*1e3:.0f}",
                            "tokens/gpu/s": f"{m.tokens_per_sec_per_gpu:,.0f}",
                            "显存 GB": f"{val.memory.total/1e9:.0f}",
                            "_mfu": m.mfu_bf16,
                        })
                        break
    if not rows:
        return None
    rows.sort(key=lambda r: -r["_mfu"])
    top = rows[:top_n]
    for r in top:
        del r["_mfu"]

    body = f"<h2>{html.escape(model_name)} / {html.escape(cluster_name)} 策略扫描 Top {top_n}</h2>"
    body += f'<div class="caption">global_batch={target_global_batch}, BF16, selective recompute. OOM / MFU>100% 已过滤。</div>'
    body += render_table(top)
    return wrap_page(
        f"{model_name} / {cluster_name} 策略扫描",
        body,
        [("🏠 首页", "../index.html"), ("策略扫描", "")],
        plotly_script,
    )


def gen_memory(model_name: str, cluster_name: str, plotly_script: str) -> str | None:
    """Per (model, cluster) memory breakdown."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    try:
        auto = auto_pick(model, cluster)
    except Exception:
        return None
    strategy = auto.strategy
    mm = MemoryModel(cluster)
    try:
        mb = mm.estimate(model, strategy)
    except Exception:  # noqa: BLE001
        return None

    cards = [
        ("总显存", f"{mb.total/1e9:.1f} GB", None),
        ("静态部分", f"{mb.static_total/1e9:.1f} GB", "params + grads + optim + master"),
        ("运行时", f"{mb.runtime_total/1e9:.1f} GB", "activations + comm + PP buffer"),
    ]
    body = f"<h2>{html.escape(model_name)} / {html.escape(cluster_name)} 显存分解</h2>"
    body += f'<div class="caption">策略: <span class="kvp">{html.escape(str(strategy.model_dump()))}</span></div>'
    body += render_metric_cards(cards)

    parts = [
        ("params", mb.param_bytes),
        ("grads", mb.grad_bytes),
        ("optim", mb.optim_bytes),
        ("master (FP32)", mb.master_bytes),
        ("activations", mb.activation_bytes),
        ("comm buffer", mb.comm_buffer_bytes),
        ("PP buffer", mb.pp_buffer_bytes),
        ("fragmentation", mb.fragmentation_extra),
    ]
    fig = go.Figure(go.Bar(
        x=[p[0] for p in parts], y=[p[1] / 1e9 for p in parts],
        text=[f"{p[1]/1e9:.1f}GB" for p in parts], textposition="outside",
        marker_color="#5E35B1",
    ))
    fig.update_layout(title="显存细分", yaxis_title="GB", height=380)
    body += fig_div(fig)
    return wrap_page(
        f"{model_name} / {cluster_name} 显存",
        body,
        [("🏠 首页", "../index.html"), ("显存", "")],
        plotly_script,
    )


def gen_pp(model_name: str, cluster_name: str, plotly_script: str) -> str | None:
    """Per (model, cluster) PP schedule comparison."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    try:
        auto = auto_pick(model, cluster)
    except Exception:
        return None
    if auto.strategy.pp <= 1:
        # PP=1, no comparison meaningful
        return None
    schedules = ["1f1b", "gpipe", "interleaved_1f1b", "zb1p", "zb2p", "dualpipe"]
    rows = []
    for sched in schedules:
        s = auto.strategy.model_copy(update={"pp_schedule": sched})
        cfg = {"model": model_name, "cluster": cluster_name, "strategy": s.model_dump()}
        r = _safe_run(cfg)
        if r is None:
            rows.append({"调度": sched, "iter (ms)": "—",
                         "MFU (BF16) %": "—", "气泡 (ms)": "—"})
            continue
        _, sim_r, mt = r
        rows.append({
            "调度": sched,
            "iter (ms)": f"{mt.iter_time*1e3:.1f}",
            "MFU (BF16) %": f"{mt.mfu_bf16*100:.2f}",
            "气泡 (ms)": f"{sim_r.bubble_time*1e3:.1f}",
            "_iter": mt.iter_time * 1e3,
            "_mfu": mt.mfu_bf16 * 100,
        })

    legal = [r for r in rows if r.get("_iter")]
    body = f"<h2>{html.escape(model_name)} / {html.escape(cluster_name)} PP 调度对比</h2>"
    body += f'<div class="caption">PP={auto.strategy.pp}, m={auto.strategy.num_microbatches}. 策略其他维度由 auto_pick 选定。</div>'
    body += render_table([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])

    if legal:
        fig = go.Figure(go.Bar(
            x=[r["调度"] for r in legal], y=[r["_iter"] for r in legal],
            text=[f"{r['_iter']:.0f}" for r in legal], textposition="outside",
            marker_color="#1565C0",
        ))
        fig.update_layout(title="iter_time 对比", yaxis_title="ms", height=320)
        body += fig_div(fig)
    return wrap_page(
        f"{model_name} / {cluster_name} PP 调度",
        body,
        [("🏠 首页", "../index.html"), ("PP 调度", "")],
        plotly_script,
    )


def gen_comm(cluster_name: str, plotly_script: str) -> str | None:
    """Per cluster: AllReduce algorithm comparison curves."""
    cluster = CLUSTER_REGISTRY[cluster_name]
    cm = CommModel(cluster)
    inter = cm.inter
    n_ranks = min(cluster.total_dies, 1024)
    xs = np.logspace(3, 12, 60)
    rows = {
        "ring": [cm._ring_allreduce(n_ranks, x, inter) for x in xs],
        "rhd": [cm._rhd_allreduce(n_ranks, x, inter) for x in xs],
        "dbt": [cm._dbt_allreduce(n_ranks, x, inter) for x in xs],
    }
    nvls_vals = [cm._nvls_allreduce(n_ranks, x, inter) for x in xs]
    rows["nvls"] = [v if v != float("inf") else None for v in nvls_vals]
    # Hier candidates
    for t in cm.tiers:
        if t.name == "intra_package" or t.domain_size >= n_ranks:
            continue
        if n_ranks % t.domain_size != 0:
            continue
        rows[f"hier_{t.name}"] = [
            cm._hierarchical_allreduce(n_ranks, x, t.domain_size, _tier_to_link(t), inter)
            for x in xs
        ]
        rows[f"hier_{t.name}"] = [v if v != float("inf") else None for v in rows[f"hier_{t.name}"]]

    fig = go.Figure()
    for algo, ys in rows.items():
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=algo))
    fig.update_xaxes(type="log", title="消息大小（字节）")
    fig.update_yaxes(type="log", title="耗时（秒）")
    fig.update_layout(title=f"AllReduce 算法对比 — {cluster_name} (n_ranks={n_ranks}, inter_node 链路)",
                      height=480)

    body = f"<h2>{html.escape(cluster_name)} 通信建模</h2>"
    body += f'<div class="caption">inter_node BW = {inter.beta/1e9:.0f} GB/s, latency = {inter.alpha*1e6:.1f} µs. n_ranks = {n_ranks}.</div>'
    body += fig_div(fig)

    # Tier table
    tier_rows = []
    for t in cm.tiers:
        tier_rows.append({
            "tier": t.name,
            "domain size": t.domain_size,
            "BW (GB/s)": f"{t.bandwidth/1e9:.0f}",
            "latency (µs)": f"{t.latency*1e6:.2f}",
            "in-network reduce": "✓" if t.supports_in_network_reduce else "✗",
            "tech": t.technology,
        })
    body += "<h3>集群拓扑层级</h3>" + render_table(tier_rows)
    return wrap_page(
        f"{cluster_name} 通信",
        body,
        [("🏠 首页", "../index.html"), ("通信", "")],
        plotly_script,
    )


def gen_op(gpu_type: str, plotly_script: str) -> str | None:
    """Per gpu_type: roofline curves for common ops."""
    # Find a cluster with this gpu_type
    cluster = None
    for c in CLUSTER_REGISTRY.values():
        if c.nodes[0].gpu_type == gpu_type:
            cluster = c
            break
    if cluster is None:
        return None
    spec = cluster.nodes[0].gpu_specs
    op = OpModel(spec, gpu_type=gpu_type)

    # GEMM at varying problem sizes
    sizes = [1024, 2048, 4096, 8192, 16384]
    gemm_rows = []
    for s in sizes:
        est = op.gemm(s, s, s, dtype="bf16")
        peak = spec.fp16_tflops * 1e12
        achieved = est.flops / max(est.duration - op.t_launch, 1e-12)
        gemm_rows.append({
            "size (M=N=K)": s,
            "FLOPs": f"{est.flops/1e9:.1f} G",
            "duration (ms)": f"{est.duration*1e3:.3f}",
            "util": f"{est.util:.2f}",
            "achieved TFLOPS": f"{achieved/1e12:.0f}",
            "% peak": f"{achieved/peak*100:.1f}",
        })

    body = f"<h2>{html.escape(gpu_type)} 算子建模</h2>"
    body += f'<div class="caption">peak BF16: {spec.fp16_tflops:.0f} TFLOPS · HBM BW: {spec.memory_bandwidth/1e12:.2f} TB/s · HBM 容量: {spec.memory_capacity/1e9:.0f} GB</div>'
    body += "<h3>GEMM (M=N=K, BF16) roofline</h3>"
    body += render_table(gemm_rows)

    # FA roofline
    fa_rows = []
    for seq in [2048, 4096, 8192, 16384, 32768]:
        try:
            est = op.flash_attn(1, 64, seq, 128, causal=True, dtype="bf16")
            fa_rows.append({
                "seq_len": seq,
                "FLOPs": f"{est.flops/1e9:.1f} G",
                "duration (ms)": f"{est.duration*1e3:.3f}",
                "util": f"{est.util:.2f}",
            })
        except Exception:  # noqa: BLE001
            pass
    if fa_rows:
        body += "<h3>FlashAttention (BF16, h=64, dim=128, causal) roofline</h3>"
        body += render_table(fa_rows)

    return wrap_page(
        f"{gpu_type} 算子建模",
        body,
        [("🏠 首页", "../index.html"), ("算子", "")],
        plotly_script,
    )


# ─────────────────────────── Main orchestrator ───────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Export llmperf dashboards to static HTML.")
    parser.add_argument("--output", "-o", default="output/html", type=Path,
                        help="Output directory (default: output/html)")
    parser.add_argument("--offline", action="store_true",
                        help="Inline plotly.js (~3.5MB per page); default uses CDN")
    parser.add_argument("--models", default=None,
                        help="Comma-separated model names (default: all)")
    parser.add_argument("--clusters", default=None,
                        help="Comma-separated cluster names (default: all)")
    parser.add_argument("--target-global-batch", type=int, default=2048,
                        help="global_batch for sweeps (default 2048)")
    args = parser.parse_args()

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    plotly_script = _plotly_script(args.offline)

    models_to_export = (
        args.models.split(",") if args.models else list(MODEL_REGISTRY.keys())
    )
    clusters_to_export = (
        args.clusters.split(",") if args.clusters else list(CLUSTER_REGISTRY.keys())
    )

    nav: list[dict[str, Any]] = []  # for index page

    def link_for(kind: str, model_name: str | None, cluster_name: str | None) -> str | None:
        """URL relative to overview/<model>.html (since that page lives in subdir)."""
        # All pages go in `<kind>/<model>__<cluster>.html` (or <kind>/<single>.html)
        if kind == "overview":
            return f"../overview/{_model_safe(model_name)}.html"
        if kind in ("simulator", "timeline", "strategy", "sweep", "memory", "pp"):
            f = f"../{kind}/{_model_safe(model_name)}__{cluster_name}.html"
            return f
        if kind == "comm":
            return f"../comm/{cluster_name}.html"
        if kind == "op":
            return f"../op/{cluster_name}.html"  # actually gpu_type
        return None

    def write(subdir: str, basename: str, content: str | None) -> Path | None:
        if content is None:
            return None
        d = out_dir / subdir
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{basename}.html"
        p.write_text(content, encoding="utf-8")
        return p

    t0 = time.time()
    print(f"Output: {out_dir.resolve()}")
    print(f"Plotly: {'offline (inline)' if args.offline else 'CDN'}")
    print(f"Models: {len(models_to_export)} · Clusters: {len(clusters_to_export)}")

    # 1. Overview per model
    for mn in models_to_export:
        c = gen_overview(mn, plotly_script, link_for)
        p = write("overview", _model_safe(mn), c)
        if p:
            nav.append({"section": "总览", "model": mn, "cluster": None, "path": p.relative_to(out_dir)})
            print(f"  overview/{_model_safe(mn)}.html")

    # 2. Per (model, cluster) pages
    total_combos = len(models_to_export) * len(clusters_to_export)
    done = 0
    for mn, cn in product(models_to_export, clusters_to_export):
        done += 1
        prefix = f"[{done}/{total_combos}] {mn} / {cn}"
        # Use default-arg trick to bind loop vars at lambda creation time.
        gens: list[tuple[str, Any]] = [
            ("simulator", lambda mn=mn, cn=cn: gen_simulator(mn, cn, plotly_script)),
            ("timeline", lambda mn=mn, cn=cn: gen_timeline(mn, cn, "dualpipe", plotly_script)),
            ("strategy", lambda mn=mn, cn=cn: gen_strategy_matrix(
                mn, cn, plotly_script, args.target_global_batch)),
            ("sweep", lambda mn=mn, cn=cn: gen_sweep(
                mn, cn, plotly_script, args.target_global_batch, top_n=10)),
            ("memory", lambda mn=mn, cn=cn: gen_memory(mn, cn, plotly_script)),
            ("pp", lambda mn=mn, cn=cn: gen_pp(mn, cn, plotly_script)),
        ]
        for kind, gen in gens:
            try:
                content = gen()
            except Exception as e:  # noqa: BLE001
                print(f"  {prefix} · {kind} FAILED: {e}")
                continue
            p = write(kind, f"{_model_safe(mn)}__{cn}", content)
            if p:
                nav.append({
                    "section": kind, "model": mn, "cluster": cn,
                    "path": p.relative_to(out_dir),
                })
        print(f"  {prefix} · done")

    # 3. Per cluster: comm
    for cn in clusters_to_export:
        try:
            content = gen_comm(cn, plotly_script)
        except Exception as e:  # noqa: BLE001
            print(f"  comm/{cn} FAILED: {e}")
            continue
        p = write("comm", cn, content)
        if p:
            nav.append({"section": "comm", "model": None, "cluster": cn,
                        "path": p.relative_to(out_dir)})

    # 4. Per gpu_type: op
    gpu_types_seen: set[str] = set()
    for c in CLUSTER_REGISTRY.values():
        gpu_types_seen.add(c.nodes[0].gpu_type)
    for gt in sorted(gpu_types_seen):
        try:
            content = gen_op(gt, plotly_script)
        except Exception as e:  # noqa: BLE001
            print(f"  op/{gt} FAILED: {e}")
            continue
        p = write("op", gt, content)
        if p:
            nav.append({"section": "op", "model": None, "cluster": gt,
                        "path": p.relative_to(out_dir)})

    # 5. Index page
    index_html = _build_index(nav, plotly_script,
                              models=models_to_export, clusters=clusters_to_export)
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")
    print("  index.html")

    elapsed = time.time() - t0
    print(f"\n完成: {len(nav)} 个 HTML 页面，{elapsed:.1f} 秒")
    print(f"打开 {(out_dir / 'index.html').resolve()} 查看报告")


def _build_index(nav: list[dict[str, Any]], plotly_script: str,
                 models: list[str], clusters: list[str]) -> str:
    """Top-level index with section / model / cluster navigation."""
    sections: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in nav:
        sections[entry["section"]].append(entry)

    body = "<h2>llmperf 静态报告</h2>"
    body += '<div class="caption">'
    body += f"模型 ({len(models)}): {', '.join(html.escape(m) for m in models)}<br>"
    body += f"集群 ({len(clusters)}): {', '.join(html.escape(c) for c in clusters)}<br>"
    body += "每页独立 HTML，Plotly 图通过 CDN 加载。"
    body += "</div>"

    section_titles = {
        "总览": "🏆 模型 × 集群总览（每个模型一张）",
        "simulator": "🧮 仿真器（per model × cluster）",
        "timeline": "🕐 Timeline profiler（per model × cluster）",
        "strategy": "🎯 策略矩阵（per model × cluster）",
        "sweep": "🔎 策略扫描 Top-10（per model × cluster）",
        "memory": "💾 显存分解（per model × cluster）",
        "pp": "🚂 PP 调度对比（per model × cluster, pp>1）",
        "comm": "🔴 通信建模（per cluster）",
        "op": "🟦 算子 roofline（per gpu_type）",
    }

    for section_key, title in section_titles.items():
        entries = sections.get(section_key, [])
        if not entries:
            continue
        body += f"<h2>{html.escape(title)}</h2>"
        body += '<div class="nav-grid">'
        for e in entries:
            label = e.get("model") or ""
            sub = e.get("cluster") or ""
            display = f"{label} / {sub}" if (label and sub) else (label or sub)
            body += (
                f'<a class="nav-card" href="{e["path"].as_posix()}">'
                f'<div class="label">{html.escape(section_key)}</div>'
                f'<div class="title">{html.escape(display)}</div>'
                f"</a>"
            )
        body += "</div>"

    return wrap_page(
        "llmperf 静态报告",
        body,
        [("llmperf", "")],
        plotly_script,
    )


if __name__ == "__main__":
    main()
