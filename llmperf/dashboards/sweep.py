"""策略扫描 dashboard —— 暴力枚举找 Top-N."""

from __future__ import annotations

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


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


@st.cache_data(show_spinner="正在枚举 + 仿真所有策略...")
def _sweep(
    model_name: str, cluster_name: str, seq_len: int,
    target_global_batch: int,
) -> list[dict]:
    """枚举所有策略并仿真。**所有策略锁定相同的 target_global_batch**（即同等
    工作量），num_microbatches = target_global_batch / dp。这样 iter 越短
    MFU 越高，比较才公平。"""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    total = cluster.total_dies
    gpus_per_node = cluster.nodes[0].gpus_per_node * cluster.nodes[0].gpu_specs.dies_per_package
    tp_cap = (model.num_attention_heads if model.attn_type in ("mla", "mla_dsa")
              else (model.num_kv_heads or model.num_attention_heads))

    # 全量训练锁 BF16（与 auto_pick / yaml 保持一致；FP8 建模待校准）
    amp = "bf16"

    schedules = ["1f1b", "dualpipe", "zb1p"] if model.is_moe else ["1f1b", "dualpipe"]
    # MoE / 60+ 层模型 BF16 显存压力大，要枚举 zero=1 / zero=2
    zero_options = [2, 1] if (model.is_moe or model.num_layers >= 60) else [1, 2]
    rows: list[dict] = []

    # 只枚举 production-realistic TP / PP（见 common.sensible_*_candidates 注释）：
    # TP 必须是 2 的幂且整除 attn heads + kv heads；PP 必须整除 num_layers 或
    # 是 2 的幂。避免 tp=63/56 这种"理论合法但 NCCL 不支持"的奇异 shape。
    tp_max = min(gpus_per_node, tp_cap, 8)
    tps_sensible = [t for t in sensible_tp_candidates(model, max_tp=tp_max) if total % t == 0]
    pps_sensible = [p for p in sensible_pp_candidates(model, max_pp_target=max(1, model.num_layers // 2))
                    if total % p == 0]
    for tp in tps_sensible:
        for pp in pps_sensible:
            denom = tp * pp
            if denom == 0 or total % denom != 0:
                continue
            dp = total // denom
            if dp < 1:
                continue
            # num_microbatches 锁住 global_batch = target
            # 要求 dp 整除 target 且 m × dp == target
            if target_global_batch % dp != 0:
                continue
            n_mb = target_global_batch // dp
            # PP 流水要求 m >= pp（warmup + steady + cooldown 各 ≥ 1 mb）
            if pp > 1 and n_mb < pp:
                continue
            if n_mb < 1:
                continue
            ep_options: list[int | None] = [None]
            if model.is_moe and model.num_routed_experts:
                for c in (2, 4, 8, 16, 32, 64, 128, 256, model.num_routed_experts):
                    if dp % c == 0 and c <= dp and c <= model.num_routed_experts:
                        ep_options.append(c)
            for ep in ep_options:
                for sched in schedules:
                    for recompute in ("none", "selective"):
                        for zero in zero_options:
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
                            except SystemExit:
                                continue
                            # 跳过 OOM；非 OOM 但 mfu_bf16 > 1.0 表示模型/util
                            # 校准异常，过滤掉避免误导
                            if val.memory_status == "oom":
                                continue
                            if metrics.mfu_bf16 > 1.0:
                                continue
                            # 单卡每 iter recompute 耗时
                            rc_per_rank_ms = (
                                result.breakdown.get("recompute", 0.0)
                                / max(pp, 1) * 1e3
                            )
                            rows.append({
                                "tp": tp, "pp": pp, "attn_dp": dp, "ep": ep, "zero": zero,
                                "m": n_mb,
                                "schedule": sched, "recompute": recompute,
                                "mfu": metrics.mfu_bf16 * 100,
                                "hfu": metrics.hfu * 100,
                                "iter_ms": metrics.iter_time * 1e3,
                                "recompute_ms": rc_per_rank_ms,
                                "recompute_pct": rc_per_rank_ms / max(metrics.iter_time * 1e3, 1.0) * 100,
                                "mem_gb": val.memory.total / 1e9,
                                "tokens_gpu_s": metrics.tokens_per_sec_per_gpu,
                                "status": val.memory_status,
                            })
                            break  # 同一 (tp,pp,ep,sched,recompute) 选第一个 OK 的 zero
    return rows


_MEM_STATUS_ZH = {"safe": "安全", "swap": "swap", "oom": "OOM"}
_OBJ_LABELS = {"MFU 最高": "max MFU", "iter 最快": "min iter_time", "显存最小": "min memory"}


def render(key_prefix: str = "sweep") -> None:
    st.subheader("策略扫描")
    st.caption(
        "对一个（模型, 集群）暴力枚举 (tp × pp × ep × schedule × recompute × zero) "
        "所有组合，按 MFU / iter / 显存 排序。**所有策略锁住相同的 global_batch**，"
        "处理同等 tokens，因此 iter 越短 MFU 越高，比较公平。"
    )

    c1, c2, c3 = st.columns(3)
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

    c4, c5, c6 = st.columns(3)
    with c4:
        target_gb_log2 = st.slider(
            "target global_batch (log2)", 6, 14, 11,
            key=f"{key_prefix}_gb",
            help=(
                "所有策略锁同一 GBS（global batch size），"
                "num_microbatches = target / dp。\n\n"
                "GBS = MBS × num_microbatches × DP × GAS\n"
                "      (本扫描固定 MBS=1, GAS=1，每行的 num_mb 随 dp 变化)"
            ),
        )
        target_global_batch = 2 ** target_gb_log2
        st.caption(
            f"GBS = **{target_global_batch}** sequences, "
            f"tokens/iter = {target_global_batch * seq_len:,} (= GBS × seq_len)"
        )
    with c5:
        objective_zh = st.selectbox(
            "排序目标",
            list(_OBJ_LABELS.keys()),
            key=f"{key_prefix}_obj",
        )
    with c6:
        top_n = st.slider("Top N", 5, 30, 10, key=f"{key_prefix}_topn")
    objective = _OBJ_LABELS[objective_zh]

    rows = _sweep(model_name, cluster_name, seq_len, target_global_batch)
    if not rows:
        st.warning("没有合法的策略可评估。")
        return

    if objective == "max MFU":
        rows.sort(key=lambda r: -r["mfu"])
    elif objective == "min iter_time":
        rows.sort(key=lambda r: r["iter_ms"])
    else:
        rows.sort(key=lambda r: r["mem_gb"])

    st.markdown(f"### Top {top_n} 策略 —— 按「{objective_zh}」排序")
    # 全部 cell 转 str 避免 pyarrow 在混合 int/None/"—" 时炸 ArrowTypeError
    st.dataframe([
        {
            "排名": str(i + 1),
            "tp": str(r["tp"]), "pp": str(r["pp"]),
            "attn_dp": str(r["attn_dp"]),
            "ep": str(r["ep"]) if r["ep"] is not None else "—",
            "m": str(r["m"]) if "m" in r else "—",
            "zero": str(r["zero"]) if "zero" in r else "—",
            "调度": str(r["schedule"]), "重计算": str(r["recompute"]),
            "MFU % (BF16)": f"{r['mfu']:.2f}",
            "HFU %": f"{r.get('hfu', 0.0):.2f}",
            "iter (ms)": f"{r['iter_ms']:.1f}",
            "recompute (ms)": f"{r.get('recompute_ms', 0.0):.1f}",
            "recompute %iter": f"{r.get('recompute_pct', 0.0):.1f}",
            "tokens/gpu/s": str(int(r["tokens_gpu_s"])),
            "显存 (GB)": f"{r['mem_gb']:.1f}",
            "显存状态": str(_MEM_STATUS_ZH.get(r["status"], r["status"])),
        }
        for i, r in enumerate(rows[:top_n])
    ], width="stretch", height=420)
    st.caption(
        "**recompute (ms)** = 单卡每 iter 花在重计算上的耗时；recompute=none 时 0，"
        "selective 一般 < 5% iter，full 可能 20-30%。HFU - MFU ≈ 这一项的占比。"
    )

    top = rows[:top_n]
    fig = go.Figure(data=go.Parcoords(
        line=dict(color=[r["mfu"] for r in top], colorscale="Viridis", showscale=True),
        dimensions=[
            dict(label="tp", values=[r["tp"] for r in top]),
            dict(label="pp", values=[r["pp"] for r in top]),
            dict(label="dp", values=[r["attn_dp"] for r in top]),
            dict(label="MFU % (BF16)", values=[r["mfu"] for r in top]),
            dict(label="iter (ms)", values=[r["iter_ms"] for r in top]),
            dict(label="显存 (GB)", values=[r["mem_gb"] for r in top]),
        ],
    ))
    fig.update_layout(
        title=f"Top {top_n} 策略 —— 平行坐标图", height=460,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_par")

    st.markdown(
        f"**合法策略总数**：{len(rows)} ⋅ "
        f"**最佳**：{rows[0]['schedule']}, recompute={rows[0]['recompute']}, "
        f"tp={rows[0]['tp']}/pp={rows[0]['pp']}/attn_dp={rows[0]['attn_dp']}/ep={rows[0]['ep']} → "
        f"MFU={rows[0]['mfu']:.1f}%"
    )


if __name__ == "__main__":
    st.set_page_config(page_title="策略扫描", layout="wide")
    st.title("策略扫描")
    render()
