"""模型 × 集群 总览 dashboard.

选定一个模型，对每个集群用自动选择的策略跑仿真，并排展示
iter_time / MFU / 显存。
"""

from __future__ import annotations

import os
import sys
import time as _time

import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation

# ── DEBUG: per-candidate timing log (LLMPERF_PROFILE=1) ──
# 跟 app.py 的 _plog 同 pattern: 仅当环境变量 LLMPERF_PROFILE=1 时输出。
# 帮诊断 "某 candidate 卡住" — 终端会看到 "[Tc+X.Xs] [cluster] candidate
# pp=N z=N: build+sim Xms" 行。
_PROFILE = os.environ.get("LLMPERF_PROFILE", "") == "1"
def _cplog(msg: str) -> None:
    if _PROFILE:
        print(f"[overview] {msg}", file=sys.stderr, flush=True)
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.core.strategy_validator import validate_strategy
from llmperf.dashboards.common import (
    COLORS,
    fmt_time,
    get_shared_model_overrides,
    model_default_index,
    seq_len_select_slider,
)


# **FFFF 修 (2026-05-28)**: recompute/offload 列可读性 helper, 取代老的 "rc=sub +off"
# 难读格式, 改用 emoji + 中文短标签让用户一眼看懂当前 activation 节省策略。
_RC_LABEL = {
    "none":         ("⚪", "无重算"),
    "selective":    ("🔄", "selective"),
    "sublayer":     ("🔄", "sublayer"),
    "full":         ("🔄", "full ckpt"),
    "fine_grained": ("🔄", "fine_grained"),
}


def _format_rc_offload(strategy_dict: dict) -> str:
    """格式化 recompute + offload 组合标签 (display only).

    例:
    - rc=none, offload=False     → "⚪ 无重算 · 无 offload"
    - rc=sublayer, offload=True  → "🔄 sublayer · 💾 offload"
    - rc=full, offload=False     → "🔄 full ckpt · 无 offload"
    - 解析失败                    → "—"
    """
    try:
        rc_mode = (strategy_dict.get("recompute") or "none").lower()
        offload = bool(strategy_dict.get("offload_activations", False))
        rc_emoji, rc_text = _RC_LABEL.get(rc_mode, ("🔄", rc_mode))
        off_part = "💾 offload" if offload else "无 offload"
        return f"{rc_emoji} {rc_text} · {off_part}"
    except Exception:  # noqa: BLE001
        return "—"


def _pick_list_allows_auto(auto_value, picks: tuple) -> bool:
    """Return whether auto_value is allowed by an explicit YAML pick list."""
    if not picks:
        return True
    for raw in picks:
        if isinstance(raw, str) and raw == "auto_pick":
            return True
        try:
            if int(raw) == int(auto_value):
                return True
        except (TypeError, ValueError):
            if raw == auto_value:
                return True
    return False


def _should_run_auto_base(
    auto_pp: int,
    pp_picks: tuple,
    auto_mb: int | None = None,
    mb_picks: tuple = (),
    auto_nmb: int | None = None,
    nmb_picks: tuple = (),
) -> bool:
    """Auto base candidate (`auto_pick` 原样, 含 auto_pp) 是否应进 candidates 列表。

    规则: 用户在 YAML 显式限制 `pp: [...]` 且不含 auto_pp 时, **不跑** auto base ——
    否则 H800 等大集群 auto.pp=8 仍出现在 candidates, _rank() 按 MFU 最高选 →
    winner 仍可能是 pp=8, 违反用户限制 (2026-05 bug 二修)。

    `nmb_picks` 同理：用户显式 `nmb: [32]` 时, auto base 的 nmb=16 不应
    进入候选集, 否则结果表仍会出现被用户排除的 nmb。
    """
    if not _pick_list_allows_auto(auto_pp, pp_picks):
        return False
    if auto_mb is not None and not _pick_list_allows_auto(auto_mb, mb_picks):
        return False
    if auto_nmb is None:
        return True
    return _pick_list_allows_auto(auto_nmb, nmb_picks)


def _model_tp_cap(model) -> int:
    """模型层面的 TP 上限：MLA / MLA-DSA / CSA-HCA 允许 num_heads 切；
    其它 (GQA/MQA/MHA) 受 num_kv_heads 约束。

    DSV4 用 csa_hca 但 num_kv_heads=1（CSA 共享 KV），所以即使列在白名单
    fallback 仍然 cap=1。但 strategy_validator 端先按 num_kv_heads 切，
    所以这里用同样语义保持一致：mla / mla_dsa 走 num_heads，csa_hca 跟
    validator 一致走 num_kv_heads。
    """
    attn_type = getattr(model, "attn_type", "")
    if attn_type in ("mla", "mla_dsa"):
        return model.num_attention_heads
    # csa_hca / GQA / MQA / MHA 都按 num_kv_heads (validator 实际生效约束)
    return getattr(model, "num_kv_heads", None) or model.num_attention_heads


def _rebalance_to_pp(
    strategy_dict: dict, target_pp: int, micro_batch: int,
    *, model=None, cluster=None,
    token_budget: int = 64 * 1024 * 1024,
) -> dict | None:
    """把 strategy rebalance 到 target_pp（dp 同步反向调整，保 total_dies 不变）。

    `target_pp == 1` 时跟原来 `_rebalance_to_pp1` 行为一致：pp 释放的 ranks 给 dp，
    num_microbatches=1, MBS 在 {512..1} 范围找 memory-safe 最大。

    `target_pp > 1` 时反向：dp 缩小 (old_pp / target_pp) 倍给 pp，num_microbatches
    设 max(1, 4*target_pp) 然后受 token_budget 上限封顶，MBS=1（1F1B 公平约定）。

    返回 None 如果不可行（整除失败、dp<ep、dp<1 等）。
    """
    sd = dict(strategy_dict)
    old_pp = sd.get("pp", 1)
    if old_pp == target_pp:
        return sd  # no-op，原样返回

    # dies = dp × tp × pp × sp 守恒（保 tp/sp 不变 → 改 dp）
    # new_dp = old_dp * old_pp / target_pp
    old_dp = sd.get("attn_dp", 1)
    if (old_dp * old_pp) % target_pp != 0:
        return None  # 整除失败 → infeasible
    new_dp = (old_dp * old_pp) // target_pp
    if new_dp < 1:
        return None

    # MoE: ep 必须 ≤ new_dp 且整除
    moe_ep = max(sd.get("moe_ep") or 1, 1)
    if model is not None and getattr(model, "is_moe", False):
        if new_dp < moe_ep:
            return None
        if new_dp % moe_ep != 0:
            return None

    sd["attn_dp"] = new_dp
    sd["pp"] = target_pp
    sd["moe_dp"] = max(1, new_dp // moe_ep)

    if target_pp == 1:
        sd["num_microbatches"] = 1
        sd["pp_schedule"] = "1f1b"
    else:
        # pp > 1: m 目标 4×pp，token_budget cap 收缩
        sd["num_microbatches"] = max(1, 4 * target_pp)
        # **PP 只留 DualPipe-V (2026-05-29, 用户要求)**: pp>1 一律 dualpipe_v
        # (其余 schedule 闭式公式仍在, 但 overview/autopick 不再选)。
        sd["pp_schedule"] = "dualpipe_v"

    # HSDP group_size 跟新 dp 校对（pp=1 → dp 放大，pp>1 → dp 缩小）
    g = sd.get("hsdp_group_size")
    if g is not None and new_dp % g != 0:
        sd["hsdp_group_size"] = None

    # MBS 搜索（只对 pp=1 跑，pp>1 keeps MBS=1 公约）
    if target_pp == 1:
        sd["micro_batch"] = max(1, micro_batch)
        if model is not None and cluster is not None:
            from llmperf.configs.parallel_configs import ParallelStrategy
            from llmperf.core.strategy_validator import validate_strategy
            seq_len = sd.get("seq_len", 4096)
            max_seqs = max(1, token_budget // max(seq_len, 1))
            dp_data = max(1, new_dp // moe_ep)
            for mbs_try in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
                if mbs_try * dp_data > max_seqs:
                    continue
                sd_try = dict(sd)
                sd_try["micro_batch"] = mbs_try
                try:
                    trial = ParallelStrategy(**{
                        k: v for k, v in sd_try.items()
                        if k in ParallelStrategy.model_fields
                    })
                    vr = validate_strategy(model, cluster, trial)
                    if vr.memory_status == "safe":
                        sd["micro_batch"] = mbs_try
                        break
                except Exception:
                    continue
    else:
        sd["micro_batch"] = 1
        # token_budget 也封顶 num_microbatches，避免 pp=8 跑 m=32 一下子超 64M
        if model is not None and cluster is not None:
            seq_len = sd.get("seq_len", 4096)
            max_seqs = max(1, token_budget // max(seq_len, 1))
            dp_data = max(1, new_dp // moe_ep)
            n_mb_cap = max(1, max_seqs // dp_data)
            sd["num_microbatches"] = max(1, min(sd["num_microbatches"], n_mb_cap))

    return sd


def _apply_tp(sd: dict, target_tp: int, model) -> dict | None:
    """改 strategy_dict 的 tp 到 target_tp（dp 反向同步），不可行返回 None。

    总 die 数守恒 = dp × tp × pp × sp，tp 变 k 倍 → dp 变 1/k。
    """
    sd = dict(sd)
    old_tp = sd.get("tp", 1)
    if old_tp == target_tp:
        return sd

    old_dp = sd.get("attn_dp", 1)
    if (old_dp * old_tp) % target_tp != 0:
        return None
    new_dp = (old_dp * old_tp) // target_tp
    if new_dp < 1:
        return None

    sd["attn_dp"] = new_dp
    sd["tp"] = target_tp
    sd["attn_tp"] = target_tp
    sd["dense_ffn_tp"] = target_tp
    # moe_tp 保持 1（DSV3/V4 paper convention）
    moe_ep = max(sd.get("moe_ep") or 1, 1)
    if moe_ep > new_dp:
        moe_ep = new_dp
    while moe_ep >= 2 and new_dp % moe_ep != 0:
        moe_ep -= 1
    sd["moe_ep"] = max(1, moe_ep)
    sd["moe_dp"] = new_dp // max(moe_ep, 1)
    g = sd.get("hsdp_group_size")
    if g is not None and new_dp % g != 0:
        sd["hsdp_group_size"] = None
    return sd


def _build_sweep_candidates(
    model, cluster, auto_dict: dict, micro_batch: int,
    *,
    sweep_picks: dict[str, tuple] | None = None,
    token_budget: int = 64 * 1024 * 1024,
) -> list[tuple[dict, str]]:
    """按 `sweep_picks` 决定每个维度跑哪些具体值，返回 (strategy_dict, tag)
    列表（不含 candidate A，由 caller 单独追加）。

    `sweep_picks` 是 {dim: tuple_of_values} 字典，dim ∈ {"pp", "tp", "zero",
    "recompute", "offload", "ep", "hsdp_g", "sp"}。
    - 某维度不在 dict 里 / 值为空 tuple → 用 auto_dict 单值（即 `auto_pick`
      给的），不展开
    - 某维度有非空值列表 → sweep 这些值（用户在 UI 显式勾选/输入的）

    示例：
      `sweep_picks={"pp": (1, 8), "tp": (1,)}`：sweep pp ∈ {1, 8}, tp 固定 1，
      其它维度（zero/recompute/offload/ep/hsdp_g/sp）都用 auto_pick 单值。

    ZeRO 折叠：以前的 `zero_stage_override` 现在通过 `sweep_picks["zero"] =
    (override_val,)` 表达；UI 端做 mapping。
    """
    from llmperf.core.strategy_search import auto_pick

    sweep_picks = sweep_picks or {}
    tp_cap = _model_tp_cap(model)
    auto_pp = auto_dict.get("pp", 1)
    auto_seq_len = int(auto_dict.get("seq_len", 4096))

    # **Phase F++ YAML token resolve (2026-05)**: sweep_picks 来自 YAML 文本框,
    # 可能含 'auto_pick' / 'heuristic' / 'seq/Nk' 等 token。先 resolve 成具体值
    # 才能传给下游 (e.g. _rebalance_to_pp 要求 pp 是 int)。
    # - 'auto_pick' → 用 auto_dict[dim] 的对应值
    # - 'heuristic' (仅 recompute/offload) → **OO 修 (2026-05-27)**: 展开成
    #   `yaml.memory_escalation.combinations` 里该 dim 的所有 unique 值, 让
    #   cartesian 真正 sweep 所有 (rc, off) 组合 → _rank max-MFU 选 winner。
    #   旧版退化成 legacy auto_pick 单值 (first-safe ladder, 非 max-MFU),
    #   导致 fake-kimi-10T 类大模型 winner 偶尔卡在 (full, T) MFU=63%, 漏掉
    #   实际最优 (sublayer, T) MFU=82%。
    #   **PP 修 (2026-05-27)**: yaml default 已改成显式 enum, 不再用 heuristic
    #   token; 此分支仅作 backward compat (老 yaml 文件)。
    # - 'seq/Nk' → seq_len // (N * 1024)
    # - int/bool/literal → as-is
    from llmperf.configs.autopick_candidates import (
        AUTO_PICK_TOKEN, HEURISTIC_TOKEN, load_autopick_candidates,
        resolve_value,
    )
    # 提前 load yaml combinations, 给 heuristic 展开用 (lru_cache, 不重)
    _yaml_cfg_for_heuristic = load_autopick_candidates()
    _heuristic_rc_values = sorted({
        combo["recompute"] for combo in _yaml_cfg_for_heuristic.memory_escalation.combinations
    })
    _heuristic_off_values = sorted({
        bool(combo["offload"]) for combo in _yaml_cfg_for_heuristic.memory_escalation.combinations
    })

    # 每维 auto_pick 单值 (token resolve 时用)
    # **D8 (2026-05)**: 加 5 个新 dim (domino_ep/chunks/amp_dtype/pp_schedule/
    # num_chunks) — yaml 改 [false] / [bf16] 等单值 picks 后 sweep 才能真生效,
    # 否则 sd dict 永远保 auto_pick 默认 (用户改 yaml 不起作用 bug)。
    _auto_per_dim = {
        "pp": auto_pp,
        "tp": auto_dict.get("tp", 1),
        "zero": auto_dict.get("zero_stage", 2),
        "recompute": auto_dict.get("recompute", "selective"),
        "offload": bool(auto_dict.get("offload_activations", False)),
        "ep": auto_dict.get("moe_ep") or auto_dict.get("ep") or 1,
        "hsdp_g": auto_dict.get("hsdp_group_size"),
        "sp": int(auto_dict.get("sp", 1) or 1),
        "mb": int(auto_dict.get("micro_batch", 1) or 1),
        "nmb": auto_dict.get("num_microbatches", 1),
        "domino_ep": bool(auto_dict.get("domino_ep", True)),
        "domino_chunks": int(auto_dict.get("domino_chunks", 4)),
        "amp_dtype": auto_dict.get("amp_dtype", "bf16"),
        "pp_schedule": auto_dict.get("pp_schedule", "1f1b"),
        "num_chunks": int(auto_dict.get("num_chunks", 1)),
    }

    def _picks(dim: str) -> tuple:
        """读取 dim 的用户 picks tuple, resolve YAML tokens (auto_pick/seq/Nk/heuristic)。

        **OO 修 (2026-05-27)**: heuristic sentinel 不再退化成 auto 单值, 改成
        展开 `yaml.memory_escalation.combinations` 里该 dim (recompute / offload)
        的所有 unique 值, 让 _build_sweep_candidates cartesian 真正 sweep 所有
        (rc × off) 组合 → _rank 选 max-MFU winner。 旧 fallback 行为让
        fake-kimi-10T 这种大模型 winner 卡在 (full, T) MFU=63%, 漏掉实际
        最优 (sublayer, T) MFU=82%。

        其它 dim (pp/tp/zero/ep/...) 的 heuristic token 仍退化成 auto 单值
        (它们没有 memory_escalation pair 设计)。
        """
        v = sweep_picks.get(dim, ())
        if not v:
            return ()
        resolved: list = []
        for raw in v:
            r = resolve_value(
                raw, seq_len=auto_seq_len,
                auto_pick_value=_auto_per_dim.get(dim),
            )
            if r is None:
                continue
            if isinstance(r, str) and r == HEURISTIC_TOKEN:
                # **OO 修**: recompute/offload 展开成 yaml combinations 全候选
                if dim == "recompute":
                    resolved.extend(_heuristic_rc_values)
                elif dim == "offload":
                    resolved.extend(_heuristic_off_values)
                else:
                    # 其它 dim 没 memory_escalation pair 设计, 退 auto 单值
                    fb = _auto_per_dim.get(dim)
                    if fb is not None:
                        resolved.append(fb)
                continue
            resolved.append(r)
        # dedupe preserve order
        seen: set = set()
        out: list = []
        for x in resolved:
            key = x if isinstance(x, (int, str, bool, float)) else str(x)
            if key in seen:
                continue
            seen.add(key)
            out.append(x)
        return tuple(out)

    # ── 各维度候选值集合 ──────────────────────────────────────────
    # 用户给了非空 picks → 用 picks (resolved); 否则 fallback 到 auto_dict 单值
    pp_picks = _picks("pp")
    pp_values = list(pp_picks) if pp_picks else [auto_pp]

    zero_picks = _picks("zero")
    zero_values = list(zero_picks) if zero_picks else [auto_dict.get("zero_stage", 2)]

    tp_picks = _picks("tp")
    if tp_picks:
        # 过滤受 tp_cap + num_attention_heads 整除约束的非法 tp
        tp_subset = [
            int(t) for t in tp_picks
            if int(t) <= tp_cap and model.num_attention_heads % int(t) == 0
        ] or [auto_dict.get("tp", 1)]
    else:
        tp_subset = [auto_dict.get("tp", 1)]

    recompute_picks = _picks("recompute")
    recompute_values = (
        [str(v) for v in recompute_picks] if recompute_picks
        else [auto_dict.get("recompute", "selective")]
    )

    offload_picks = _picks("offload")
    offload_values = (
        [bool(v) for v in offload_picks] if offload_picks
        else [bool(auto_dict.get("offload_activations", False))]
    )

    # SP: 用户给的 sp_picks 优先；不给则用 auto_pick 单值
    sp_picks = _picks("sp")
    sp_values = [int(v) for v in sp_picks] if sp_picks else [int(auto_dict.get("sp", 1) or 1)]

    mb_picks = _picks("mb")
    mb_values = (
        [int(v) for v in mb_picks]
        if mb_picks else [int(auto_dict.get("micro_batch", 1) or 1)]
    )

    nmb_picks = _picks("nmb")
    nmb_values = (
        [int(v) for v in nmb_picks]
        if nmb_picks else [int(auto_dict.get("num_microbatches", 1) or 1)]
    )

    # EP / HSDP_g 候选 list 提前不算（per-tp/per-zero 才能算 base_dp）；
    # 用户 picks 直接传到内层 cartesian (already resolved)
    ep_picks = _picks("ep")
    hsdp_picks = _picks("hsdp_g")

    # **D8 (2026-05)**: 新 5 dim 候选 (跟 strategy schema 字段直 override sd dict;
    # 单值情况无 cartesian 爆炸; 多值才展开)
    domino_ep_picks = _picks("domino_ep")
    domino_ep_values = (
        [bool(v) for v in domino_ep_picks] if domino_ep_picks
        else [_auto_per_dim["domino_ep"]]
    )
    domino_chunks_picks = _picks("domino_chunks")
    domino_chunks_values = (
        [int(v) for v in domino_chunks_picks] if domino_chunks_picks
        else [_auto_per_dim["domino_chunks"]]
    )
    amp_dtype_picks = _picks("amp_dtype")
    amp_dtype_values = (
        [str(v) for v in amp_dtype_picks] if amp_dtype_picks
        else [_auto_per_dim["amp_dtype"]]
    )
    pp_schedule_picks = _picks("pp_schedule")
    pp_schedule_values = (
        [str(v) for v in pp_schedule_picks] if pp_schedule_picks
        else [_auto_per_dim["pp_schedule"]]
    )
    num_chunks_picks = _picks("num_chunks")
    num_chunks_values = (
        [int(v) for v in num_chunks_picks] if num_chunks_picks
        else [_auto_per_dim["num_chunks"]]
    )

    candidates: list[tuple[dict, str]] = []
    # de-dup：cartesian 中很多组合重复（如 ep sweep 选到 auto 同值）；同时把
    # auto_dict 的 dedup key 提前注册，避免 pre-fill 场景下 sweep 跑出跟
    # candidate A (auto_pick 原版) 完全一样的候选 → 浪费 simulator 一遍。
    seen: set[tuple] = set()
    # **D8 (2026-05)**: auto_key 也要含 5 新 dim, 跟 dedup_key 形状对齐
    auto_key = (
        auto_dict.get("pp", 1), auto_dict.get("tp", 1),
        auto_dict.get("zero_stage", 1),
        auto_dict.get("recompute", "selective"),
        bool(auto_dict.get("offload_activations", False)),
        auto_dict.get("moe_ep") or 1,
        auto_dict.get("hsdp_group_size"),
        auto_dict.get("sp", 1) or 1,
        int(auto_dict.get("micro_batch", 1) or 1),
        int(auto_dict.get("num_microbatches", 1) or 1),
        bool(auto_dict.get("domino_ep", True)),
        int(auto_dict.get("domino_chunks", 4)),
        auto_dict.get("amp_dtype", "bf16"),
        auto_dict.get("pp_schedule", "1f1b"),
        int(auto_dict.get("num_chunks", 1)),
    )
    seen.add(auto_key)

    for pp in pp_values:
        for zero in zero_values:
            # 每个 (pp, zero) 重新调 auto_pick(zero_override=zero) 拿 zero-specific
            # 的 hsdp_g / ep / amp / sched defaults（NCCL hier AG/RS、EP fan-out
            # 都跟 zero 强相关，不能复用 z=1 的）
            try:
                sd_zero = auto_pick(
                    model, cluster, zero_stage_override=zero,
                    token_budget=token_budget,
                    seq_len=int(auto_dict.get("seq_len", 4096)),
                ).strategy.model_dump()
            except Exception:  # noqa: BLE001
                continue
            sd_pp = _rebalance_to_pp(
                sd_zero, pp, micro_batch,
                model=model, cluster=cluster, token_budget=token_budget,
            )
            if sd_pp is None:
                continue

            for tp in tp_subset:
                sd_pp_tp = _apply_tp(sd_pp, tp, model)
                if sd_pp_tp is None:
                    continue

                base_dp = int(sd_pp_tp.get("attn_dp", 1) or 1)

                # EP 维度（MoE only；非 MoE 跑单值 1）
                if ep_picks and model.is_moe:
                    # 过滤：ep 必须 ≤ base_dp 且整除（防 imbalance）
                    ep_values = [
                        e for e in ep_picks
                        if e >= 1 and e <= base_dp and base_dp % e == 0
                    ] or [sd_pp_tp.get("moe_ep") or 1]
                elif model.is_moe:
                    ep_values = [sd_pp_tp.get("moe_ep") or 1]
                else:
                    ep_values = [1]

                # HSDP_g 维度（仅 ZeRO-3 有意义；其它 zero 强制 [None]）
                if hsdp_picks and zero == 3:
                    hsdp_iter = [
                        g for g in hsdp_picks
                        if g and g >= 1 and g <= base_dp and base_dp % g == 0
                    ] or [sd_pp_tp.get("hsdp_group_size")]
                else:
                    hsdp_iter = [sd_pp_tp.get("hsdp_group_size")]

                for recompute in recompute_values:
                    for offload in offload_values:
                        for ep_v in ep_values:
                            for hg in hsdp_iter:
                                for sp_v in sp_values:
                                    for mb_v in mb_values:
                                        for nmb_v in nmb_values:
                                            # **D8 (2026-05)**: 5 个新 dim 内层 cartesian
                                            # (常态单值, 不爆炸; 用户 sweep 才多值)
                                            for dom_ep in domino_ep_values:
                                                for dom_n in domino_chunks_values:
                                                    for amp_dt in amp_dtype_values:
                                                        for pp_sch in pp_schedule_values:
                                                            for nchunk in num_chunks_values:
                                                                sd = dict(sd_pp_tp)
                                                                sd["recompute"] = recompute
                                                                sd["offload_activations"] = offload
                                                                # EP override：moe_ep + moe_dp 联动
                                                                if model.is_moe and ep_v != sd.get("moe_ep"):
                                                                    sd["moe_ep"] = ep_v
                                                                    sd["moe_dp"] = max(
                                                                        1, sd["attn_dp"] // max(ep_v, 1)
                                                                    )
                                                                # SP override：sp + attn_dp 联动
                                                                if sp_v > 1 and sd["attn_dp"] % sp_v == 0:
                                                                    sd["sp"] = sp_v
                                                                    sd["attn_dp"] = sd["attn_dp"] // sp_v
                                                                    ep_cur = sd.get("moe_ep") or 1
                                                                    sd["moe_dp"] = max(
                                                                        1, sd["attn_dp"] // max(ep_cur, 1)
                                                                    )
                                                                elif sp_v == 1:
                                                                    sd["sp"] = 1
                                                                sd["micro_batch"] = int(mb_v)
                                                                sd["num_microbatches"] = int(nmb_v)
                                                                # HSDP_g（仅 zero=3 有意义）
                                                                if zero == 3:
                                                                    sd["hsdp_group_size"] = hg

                                                                # **D8** 5 新 dim 直 override sd
                                                                sd["domino_ep"] = dom_ep
                                                                sd["domino_chunks"] = dom_n
                                                                sd["amp_dtype"] = amp_dt
                                                                sd["pp_schedule"] = pp_sch
                                                                sd["num_chunks"] = nchunk

                                                                # de-dup key (加 mb/nmb 与 5 个新 dim 进 key)
                                                                dedup_key = (
                                                                    sd.get("pp", 1), sd.get("tp", 1),
                                                                    sd.get("zero_stage", 1),
                                                                    recompute, bool(offload),
                                                                    sd.get("moe_ep") or 1,
                                                                    sd.get("hsdp_group_size"),
                                                                    sd.get("sp", 1) or 1,
                                                                    sd.get("micro_batch", 1) or 1,
                                                                    sd.get("num_microbatches", 1) or 1,
                                                                    dom_ep, dom_n, amp_dt, pp_sch, nchunk,
                                                                )
                                                                if dedup_key in seen:
                                                                    continue
                                                                seen.add(dedup_key)

                                                                # tag (5 新 dim 仅非 auto / 非默认时露出)
                                                                tag_parts = [f"pp={pp}"]
                                                                if tp != 1:
                                                                    tag_parts.append(f"tp={tp}")
                                                                tag_parts.append(f"z={zero}")
                                                                tag_parts.append(f"rc={recompute[:3]}")
                                                                if ep_v >= 2 and ep_v != (auto_dict.get("moe_ep") or 0):
                                                                    tag_parts.append(f"ep={ep_v}")
                                                                if hg is not None and zero == 3:
                                                                    tag_parts.append(f"g={hg}")
                                                                if sp_v > 1:
                                                                    tag_parts.append(f"sp={sp_v}")
                                                                if int(mb_v) != int(_auto_per_dim["mb"] or 1):
                                                                    tag_parts.append(f"mb={int(mb_v)}")
                                                                if int(nmb_v) != int(_auto_per_dim["nmb"] or 1):
                                                                    tag_parts.append(f"nmb={int(nmb_v)}")
                                                                if offload:
                                                                    tag_parts.append("off")
                                                                # **D8** tag 5 新 dim (仅显式改时露出, 避免冗余)
                                                                if dom_ep != _auto_per_dim["domino_ep"]:
                                                                    tag_parts.append(
                                                                        "dom" if dom_ep else "no-dom"
                                                                    )
                                                                if (dom_ep and
                                                                        dom_n != _auto_per_dim["domino_chunks"]):
                                                                    tag_parts.append(f"N={dom_n}")
                                                                if amp_dt != _auto_per_dim["amp_dtype"]:
                                                                    tag_parts.append(amp_dt)
                                                                if pp > 1 and pp_sch != _auto_per_dim["pp_schedule"]:
                                                                    tag_parts.append(pp_sch)
                                                                if nchunk != _auto_per_dim["num_chunks"]:
                                                                    tag_parts.append(f"nch={nchunk}")
                                                                candidates.append((sd, " ".join(tag_parts)))

    return candidates


@st.cache_data(show_spinner="正在对每个集群仿真...")
def _cand_detail_row(c: dict, cluster: str | None = None) -> dict:
    """**JJJJ-3 (2026-05-29)**: `_all_candidates` 的候选 dict → 明细表行
    (中文列, 全 str 值避免 pyarrow 混类型 warn; 候选已预排序故不需 st 排序)。
    ✅ 标 winner。 OOM/不合法候选数值列显 "—"。 `cluster` 非空时行首加"集群"列
    (统一过滤表用; per-cluster 表不传)。"""
    sd = c.get("strategy", {}) or {}
    legal = c.get("legal", False)
    ep = sd.get("moe_ep") or sd.get("ep") or 1
    eff = c.get("effective_tflops_per_die")
    mfu = c.get("mfu_display_pct")
    mem = None
    if legal:
        mem = float(c.get("memory_static_gb") or 0) + float(c.get("memory_runtime_gb") or 0)
    row = {
        "": "✅" if c.get("is_winner") else "",
        "候选": str(c.get("tag", "—")),
        "PP": str(sd.get("pp", "—")),
        "nmb": str(sd.get("num_microbatches", "—")),
        "ZeRO": str(sd.get("zero_stage", "—")),
        "EP": str(ep) if (ep and ep >= 2) else "—",
        "recompute": str(sd.get("recompute", "—")),
        "offload": "✓" if sd.get("offload_activations") else "—",
        "MFU %": f"{mfu:.1f}" if (legal and mfu is not None) else "—",
        "单卡有效算力 (TFLOPS)": f"{eff:.1f}" if (legal and eff is not None) else "—",
        "iter P50 (ms)": f"{c.get('iter_time_p50_ms'):.0f}" if (legal and c.get('iter_time_p50_ms') is not None) else "—",
        "显存 (GB)": f"{mem:.0f}" if mem is not None else "—",
        "状态": (str(c.get("memory_status", "safe")) if legal else "OOM/不合法"),
    }
    if cluster is not None:
        return {"集群": str(cluster), **row}
    return row


def _render_candidate_grid(sorted_pairs: list, key: str) -> dict | None:
    """**JJJJ-3 四修 (2026-05-29)**: 候选明细表用原生 `st.dataframe` 渲染。

    AgGrid (streamlit-aggrid 1.2.1) 在 streamlit 1.49 + expander 内 custom-component
    iframe 渲染**空白** (用户实测), 故回退原生 st.dataframe — 它一定渲染, 且提供:
    **列排序** (点列标题) + **toolbar 全局搜索** (右上 🔍, 输入 `pp=4`/`z=3`/集群名 筛行)
    + **单行选择** (on_select=rerun → 返回选中候选给 caller 显示"打开此 模型x集群"按钮)。
    选行 rerun 不重跑仿真 (JJJJ-4 session_state 缓存)。

    Args:
        sorted_pairs: list of (cluster, candidate_dict), 已按单卡有效算力降序。
    Returns:
        选中候选 dict (含注入 "cluster" 字段供 _build_overrides_for_row 用); None 若没选。
    """
    base_rows = [_cand_detail_row(c, cluster=cl) for cl, c in sorted_pairs]
    event = st.dataframe(
        base_rows,
        width="stretch",
        hide_index=True,
        selection_mode="single-row",
        on_select="rerun",
        key=key,
    )
    st.caption(
        "💡 点列标题**排序**; 表格右上角 🔍 **搜索框**筛选 (输入集群名 / `pp=4` / `z=3` 等); "
        "**点行选中 → 下方打开此 模型x集群**; ✅ = winner。"
    )
    # st.dataframe selection.rows 返回原始 data position (不受显示排序影响) → 直接映射
    _sel = event.selection.rows if event and hasattr(event, "selection") else []
    if _sel:
        cl, c = sorted_pairs[_sel[0]]
        return {**c, "cluster": cl}
    return None


def _simulate_model_on_clusters(
    model_name: str, seq_len: int, micro_batch: int, cluster_subset: tuple[str, ...],
    # sidebar 模型覆写（tuple of (key, value) 用于 hashable cache key）
    model_overrides_items: tuple[tuple[str, float], ...] = (),
    token_budget: int = 64 * 1024 * 1024,
    # 每个 dim → tuple of values 要 sweep（hashable for cache）
    # 例：(("pp", (1, 8)), ("tp", (1,)))。dim 不出现或值为空 → 用 auto_pick 单值
    sweep_picks_items: tuple[tuple[str, tuple], ...] = (),
) -> list[dict]:
    """跑 model × clusters 仿真。

    **默认行为**：`sweep_picks_items=()` 时每个集群只跑 1 个候选（`auto_pick`
    给的方案），快路径。

    - `token_budget`：每 iter 全局 tokens 上限，auto_pick 用它来选 MBS/num_microbatches
    - `sweep_picks_items`：每个 dim 显式给定要 sweep 的具体值列表
      （hashable tuple of (dim_name, tuple_of_values)）。dim ∈ {"pp", "tp",
      "zero", "recompute", "offload", "ep", "hsdp_g", "sp"}。空 / 不出现的 dim
      → 用 auto_pick 单值。**ZeRO override** 折叠进 sweep_picks["zero"]：单值
      `("zero", (2,))` 等价于"强制 zero=2"。

    非空时 `_build_sweep_candidates` 按用户给的值展开 cartesian 候选，跑全部
    并选 legal + memory-safe + MFU-max winner。
    """
    rows: list[dict] = []
    base_model = MODEL_REGISTRY[model_name]
    # 应用 sidebar 覆写：tuple → dict → model_copy
    model_overrides = dict(model_overrides_items)
    model = base_model.model_copy(update=model_overrides) if model_overrides else base_model
    # tuple-of-tuples → dict（cache key 用 tuple 保 hashable，内部用 dict 方便查）
    sweep_picks: dict[str, tuple] = {k: tuple(v) for k, v in sweep_picks_items}

    # 如果用户在 sweep_picks["zero"] 只填一个值 → 当 zero_override 用，让
    # auto_pick 在那条路径下正确算 HSDP group_size 等 zero-specific tunings
    zero_pick_values = sweep_picks.get("zero", ())
    zero_stage_override = (
        int(zero_pick_values[0])
        if len(zero_pick_values) == 1
        else None
    )

    # ── 进度条：跑 20 个集群仿真要 2-5s，没反馈用户以为卡了。
    # st.progress + status text 实时显示当前在跑哪个集群。
    # 注意：这函数被 @st.cache_data 装饰过（如果有），cache 命中时不会跑这段
    # 循环，progress 也不会出现——cache 命中本身就是瞬时的，不需要进度条。
    _total = len(cluster_subset)
    _progress_bar = st.progress(0.0, text=f"⏳ 准备跑 {_total} 个集群仿真…")

    for _i, cname in enumerate(cluster_subset):
        _progress_bar.progress(
            (_i) / max(_total, 1),
            text=f"🧮 跑仿真 [{_i+1}/{_total}]：{model_name} × **{cname}** …",
        )
        cluster = CLUSTER_REGISTRY[cname]
        # auto_pick 接受 zero_stage_override：当用户在 ZeRO 候选里只填一个值时
        # （等价于"强制统一 zero"），HSDP group_size 会基于 override 路径在
        # auto_pick 内部一致计算。
        auto = auto_pick(
            model, cluster,
            seq_len=seq_len, micro_batch=micro_batch,
            zero_stage_override=zero_stage_override,
            token_budget=token_budget,
        )
        auto_dict = auto.strategy.model_dump()

        # ── 准备候选 strategy_dict 列表 ──
        # 默认（sweep_picks 全部为空）：只跑 candidate A = auto_pick 原样（最快）
        # 任一 dim 有非空 picks：candidate A + _build_sweep_candidates 展开的
        # cartesian 候选，跑全部并 _rank() 选 winner。
        #
        # **2026-05 fix**: auto base (candidate A = auto_pick 原样) 跑前要检查
        # sweep_picks["pp"]:用户显式限制了 pp candidate(YAML 写 `pp: [1]`)且不
        # 含 auto.pp 时,**不跑** auto base —— 否则 H800 等大集群 auto.pp=8 仍会
        # 出现在 candidates,_rank() 选 MFU 最高 → winner 可能仍是 pp=8,违反用户
        # 限制。其它 dim (zero/recompute/tp/ep 等) 暂保留 auto base 兼容(它们的
        # _build_sweep_candidates 已正确替换值,不会"偷漏")。
        candidates: list[tuple[dict, str]] = []
        auto_pp = auto_dict.get("pp", 1)
        auto_mb = int(auto_dict.get("micro_batch", 1) or 1)
        auto_nmb = int(auto_dict.get("num_microbatches", 1) or 1)
        pp_picks = sweep_picks.get("pp", ())
        mb_picks = sweep_picks.get("mb", ())
        nmb_picks = sweep_picks.get("nmb", ())
        if _should_run_auto_base(
            auto_pp, pp_picks,
            auto_mb=auto_mb, mb_picks=mb_picks,
            auto_nmb=auto_nmb, nmb_picks=nmb_picks,
        ):
            candidates.append((auto_dict, f"pp={auto_pp} (auto)"))
        any_picks = any(bool(v) for v in sweep_picks.values())
        if any_picks:
            sweep_cands = _build_sweep_candidates(
                model, cluster, auto_dict, micro_batch,
                sweep_picks=sweep_picks,
                token_budget=token_budget,
            )
            candidates.extend(sweep_cands)

        # NOTE: 不再手动 patch zero_stage / hsdp_group_size——auto_pick 已经基于
        # ZeRO 候选首值 (作为 override) 把 HSDP group_size 算好了；
        # _build_sweep_candidates 也按用户的 picks 决定 sweep 范围。

        # ── 跑每个候选，build row ─────────────────────────────────────
        # auto 模式下选 (legal 优先, mfu 更高) 的那个；其它模式只有 1 个候选
        candidate_rows: list[tuple[dict, str]] = []  # (row, pp_choice_tag)
        _total_cands = len(candidates)
        for _ci, (strategy_dict, pp_tag) in enumerate(candidates):
            # per-candidate 进度更新: "🧮 [集群 1/2] candidate 3/4: pp=8 z=2"
            _progress_bar.progress(
                (_i + (_ci / max(_total_cands, 1))) / max(_total, 1),
                text=(
                    f"🧮 [{_i+1}/{_total}] **{cname}**  "
                    f"candidate {_ci+1}/{_total_cands}: {pp_tag}  "
                    f"({model_name})"
                ),
            )
            _t_sim = _time.time()
            row = _run_strategy_for_overview(
                model_name, cname, cluster, strategy_dict,
                auto.rationale, pp_tag, zero_stage_override,
                model_overrides=model_overrides,
            )
            _dt_sim = _time.time() - _t_sim
            _cplog(
                f"[{cname}] cand {_ci+1}/{_total_cands} {pp_tag} "
                f"legal={row.get('legal')} status={row.get('memory_status', '?')} "
                f"sim={_dt_sim*1000:.0f}ms"
            )
            candidate_rows.append((row, pp_tag))

        # 选优顺序：
        #   1. legal (合法 > 不合法)
        #   2. memory_safe (显存安全 > swap 状态) ← 新增
        #   3. MFU desc
        #   4. offload=False 优先 (同 MFU 下不开 offload)
        #
        # 加 memory_safe 第二位的原因：之前用户反馈 overview 显示 MFU 74%
        # (offload=False, memory_status=swap) 但 apply-to-sidebar 强制 offload=True
        # 后变 70%，两者不一致。让 overview 也优先选 safe 的 candidate (即 offload=
        # True 让 memory 从 90.8/96GB swap 状态降到 60-70 GB safe 状态)，自然两边
        # 数字都是 70% (offload-enabled), 一致。
        def _rank(rt):
            r, _ = rt
            legal = r.get("legal", False)
            memory_safe = legal and r.get("memory_status") != "swap"
            mfu = r.get("mfu_pct", -1.0) if legal else -1.0
            offload = bool(r.get("strategy", {}).get("offload_activations", False))
            offload_pref = 0 if offload else 1
            return (
                1 if legal else 0,
                1 if memory_safe else 0,
                mfu,
                offload_pref,
            )

        best_row, best_tag = max(candidate_rows, key=_rank)
        # ── 紧凑 PP 显示（2026-05 重构）──
        # 旧版会在 PP 列写 "1 (auto-best pp=1 z=2 rc=sub off) ✓" 这种长串，
        # 把 ZeRO / recompute / offload 都塞进 PP 列。用户反馈太长，且这些
        # 信息在表格自己的 ZeRO / 显存状态列已经有了。新版 PP 列只显示纯数字
        # 或简洁注解。详细对比仍存在 rationale（hover 看）。
        best_pp = best_row.get("pp", best_row.get("strategy", {}).get("pp", 1))
        best_row["pp_choice_short"] = str(best_pp)

        # 详细对比挪到 rationale（hover 可见，不污染表格）。
        # 单候选场景（sweep_dims 空）下不拼 "legal top: ..."，避免自我引用噪声。
        if len(candidate_rows) > 1:
            legal_sorted = sorted(
                [(r, t) for r, t in candidate_rows if r.get("legal")],
                key=lambda rt: -rt[0].get("mfu_pct", 0),
            )
            legal_tags = [
                f"{tag} MFU={r.get('mfu_pct', 0):.1f}%"
                for r, tag in legal_sorted
            ]
            oom_count = sum(1 for r, _ in candidate_rows if not r.get("legal"))
            detail_parts = []
            if legal_tags:
                detail_parts.append("legal top: " + ", ".join(legal_tags[:5]))
            if oom_count:
                detail_parts.append(f"{oom_count}/{len(candidate_rows)} OOM")
            if detail_parts:
                detail = " | ".join(detail_parts)
                if best_row.get("rationale"):
                    best_row["rationale"] = f"{best_row['rationale']} | {detail}"
                else:
                    best_row["rationale"] = detail

        # **JJJJ-2 (2026-05-29)**: 保留该集群 auto-pick 枚举的**全部候选** (按单卡
        # 有效算力降序), 附到 best_row["_all_candidates"], 给 overview 展开明细用。
        # 只存展示字段子集 (不存完整 row, 避免自引用循环 + 数据膨胀); is_winner 用
        # identity (`r is best_row`) 在 best_row mutate 前判断, identity 不受影响。
        # OOM / illegal 候选 (没 effective_tflops_per_die) 沉底。
        _sorted_cands = sorted(
            candidate_rows,
            key=lambda rt: (
                float(rt[0].get("effective_tflops_per_die") or 0.0)
                if rt[0].get("legal", False) else float("-inf")
            ),
            reverse=True,
        )
        best_row["_all_candidates"] = [
            {
                "tag": tag,
                "legal": bool(r.get("legal", False)),
                "is_winner": (r is best_row),
                "strategy": dict(r.get("strategy", {}) or {}),
                "mfu_display_pct": r.get("mfu_display_pct"),
                "mfu_display_label": r.get("mfu_display_label", "MFU %"),
                "effective_tflops_per_die": r.get("effective_tflops_per_die"),
                "iter_time_p50_ms": r.get("iter_time_p50_ms"),
                "memory_static_gb": r.get("memory_static_gb"),
                "memory_runtime_gb": r.get("memory_runtime_gb"),
                "memory_status": r.get("memory_status"),
                "error": r.get("error"),
            }
            for r, tag in _sorted_cands
        ]
        rows.append(best_row)

    # 所有集群跑完，清掉进度条（empty 也行，但完成态用 progress(1.0) 更明确）
    _progress_bar.empty()
    return rows


def _run_strategy_for_overview(
    model_name: str, cname: str, cluster, strategy_dict: dict,
    auto_rationale: str, pp_tag: str, zero_stage_override: int | None,
    model_overrides: dict | None = None,
) -> dict:
    """跑一组 (model, cluster, strategy_dict)，返回 row dict。

    把 `_simulate_model_on_clusters` for 循环体抽出来——sweep_dims 非空时
    会被多个候选 strategy_dict 重复调用，由 caller `_rank()` 选 winner。
    """
    cfg = {
        "model": model_name,
        "cluster": cname,
        "strategy": strategy_dict,
        "model_overrides": dict(model_overrides) if model_overrides else {},
    }
    # rationale 在 row 上记录：auto_pick 给的解释 + pp_tag + zero override
    rationale = auto_rationale
    suffix_parts: list[str] = []
    if not pp_tag.startswith(f"pp={strategy_dict.get('pp', 1)} (auto)"):
        # pp 来源不是单纯 auto_pick → 标注
        suffix_parts.append(pp_tag)
    if zero_stage_override is not None:
        suffix_parts.append(f"zero={zero_stage_override}")
    if suffix_parts:
        rationale = f"{auto_rationale} | override: {', '.join(suffix_parts)}"

    # ── A4 性能优化(2026-05): OOM pre-check ─────────────────────────────────
    # 在 run_simulation (build_v2_graph + simulator) 之前先用 MemoryModel 算 memory,
    # OOM 候选直接 reject — 避免 build_v2_graph 跑完才发现 OOM (build 阶段最重)。
    # validate_strategy 仅算 memory 不跑 sim, 估算 < 10ms vs build_v2_graph 100-500ms。
    # 默认 sweep 含 zero=[1,2,3] × heuristic recompute 时, 大模型常有 1-2 个 OOM 候选,
    # pre-check 跳过这些可减 30-50% wall time (尤其 DSV3-BF16 / DSV4-Pro 等大模型)。
    base_model = MODEL_REGISTRY[model_name]
    model_overrides_dict = dict(model_overrides) if model_overrides else {}
    actual_model = (
        base_model.model_copy(update=model_overrides_dict)
        if model_overrides_dict else base_model
    )
    try:
        precheck_strategy = ParallelStrategy(**strategy_dict)
        precheck_val = validate_strategy(actual_model, cluster, precheck_strategy)
        if precheck_val.memory_status == "oom":
            # 早退: 不跑 build_v2_graph + simulator (省 100-500ms / OOM 候选)
            return {
                "cluster": cname, "total_gpus": cluster.total_gpus,
                "legal": False,
                "error": (
                    f"OOM pre-check: "
                    f"{precheck_val.memory.total/1e9:.1f} GB > "
                    f"{cluster.nodes[0].gpu_specs.memory_capacity/1e9:.1f} GB"
                ),
                "memory_gb": precheck_val.memory.total / 1e9,
                "memory_status": "oom",
                "strategy": strategy_dict, "rationale": rationale,
            }
    except Exception:  # noqa: BLE001
        # pre-check 本身异常(strategy schema invalid 等) → fallthrough 到正常路径
        # 让 run_simulation 自己 catch + 报错
        pass

    try:
        val, result, metrics = run_simulation(cfg)
        # **GGGG 修 (2026-05-28) 二修**: 提前算 _mem_status_final + _sim_oom 让 return
        # dict 里多处复用; lifecycle_oom 不被 autopick 当 winner 选 (legal=False)。
        _sim_oom = float((result.breakdown or {}).get("oom_deadlock", 0.0)) > 0.0
        _mem_status_final = (
            "lifecycle_oom"
            if (val.memory_status == "safe" and _sim_oom)
            else val.memory_status
        )
        # **用户反馈 (2026-05-28)**: lifecycle_oom 也算 OOM, 不算 autopick 正确结果。
        # legal=False 让 _rank() 把这个 candidate 排到底, autopick winner 必须选
        # validate 跟 lifecycle 都 OK 的 strategy。
        _row_legal = (_mem_status_final not in ("oom", "lifecycle_oom"))
        # 单卡有效算力 (per-die)：MFU(BF16) × BF16 peak。
        # 直接告诉用户"这张卡每秒做了多少 TFLOPS 有效计算"，比 MFU% 更直观。
        # 用 BF16 norm 保持跟 MFU(BF16) 列同口径，FP8 训练时也是 paper convention。
        bf16_peak_per_die = cluster.nodes[0].gpu_specs.fp16_tflops or 0.0
        eff_tflops_per_die = metrics.mfu_bf16 * bf16_peak_per_die
        # ── 拆解诊断字段（给"集群对比拆解" tab 用，per-stage 归一化）─────
        # timeline 累计是 Σ over (pp stages × m mb)，除 pp 得到每个 stage 的繁忙
        # 时长——这是公允的 cross-cluster 对比尺度（不受 pp 大小影响）
        stream_busy_total = {"tensorcore": 0.0, "flash_attn": 0.0,
                             "vector": 0.0, "comm": 0.0, "other": 0.0}
        # comm overlap 拆解：按 dim 分组累计 nominal_dur / eff_dur
        # nominal_dur = collective 裸时长（无 overlap）
        # eff_dur     = end-start = simulator 把数据依赖 + overlap factor
        #               (TP-AR 0.30 / DP-AR 0.85 / EP-A2A 0.80 / PP-P2P 0.95)
        #               都算进去后的 exposed 时长——这是真正占 critical path 的
        # hidden = nominal - eff = overlap 隐藏掉的部分
        comm_nominal_by_dim: dict[str, float] = {}
        comm_exposed_by_dim: dict[str, float] = {}
        for e in result.timeline:
            if e.node_type == "compute":
                stream_busy_total[e.stream] = (
                    stream_busy_total.get(e.stream, 0.0) + (e.end - e.start)
                )
            elif e.node_type == "comm":
                eff_dur = e.end - e.start
                nominal_dur = float(e.extras.get("nominal_dur", eff_dur))
                dim = str(e.extras.get("dim", "unknown"))
                stream_busy_total["comm"] += eff_dur
                comm_nominal_by_dim[dim] = comm_nominal_by_dim.get(dim, 0.0) + nominal_dur
                comm_exposed_by_dim[dim] = comm_exposed_by_dim.get(dim, 0.0) + eff_dur
        # 用实际跑的 strategy (含 override) 而非 auto.strategy 来取 pp / amp
        effective_pp = max(strategy_dict.get("pp", 1), 1)
        effective_amp = strategy_dict.get("amp_dtype", "bf16")
        stream_busy_per_stage = {k: v / effective_pp for k, v in stream_busy_total.items()}
        comm_nominal_per_stage = {k: v / effective_pp for k, v in comm_nominal_by_dim.items()}
        comm_exposed_per_stage = {k: v / effective_pp for k, v in comm_exposed_by_dim.items()}

        # ideal cube iter = useful_FLOPs / (peak × n_dies)：cube-bound 下界。
        # cluster_useful_flops 可以从 mfu 反推。
        n_dies = cluster.total_dies
        peak_native_per_die = cluster.nodes[0].gpu_specs.fp16_tflops * 1e12
        if effective_amp == "fp8" and cluster.nodes[0].gpu_specs.fp8_tflops:
            peak_native_per_die = cluster.nodes[0].gpu_specs.fp8_tflops * 1e12
        cluster_useful_flops = (
            metrics.mfu * peak_native_per_die * n_dies * metrics.iter_time
        )
        ideal_cube_iter = cluster_useful_flops / (bf16_peak_per_die * 1e12 * n_dies)

        return {
            "cluster": cname,
            "total_gpus": cluster.total_gpus,
            "iter_time_p50_ms": metrics.iter_time * 1e3,
            "iter_time_p95_ms": result.iter_time_p95 * 1e3,
            "mfu_pct": metrics.mfu * 100,
            "mfu_6N_pct": metrics.mfu_6N * 100,
            "mfu_bf16_pct": metrics.mfu_bf16 * 100,
            # **DDDD 修 (2026-05-28)**: dtype-aware MFU display 字段。 amp_dtype=fp8
            # 时显示 mfu × 100 (= 用 fp8 peak 作分母, MFU < 100% 物理对); bf16 时显示
            # mfu_bf16 × 100 (跟 paper convention 一致)。 列名 / 排序 / banner / bar
            # chart 全部用这字段, 用户截图 MFU 132% (= bf16-norm) 改成 fp8 时显示
            # fp8-peak MFU (~66%, < 100%)。 mfu_bf16_pct 仍保留 (export / 历史 row 兼容)。
            "mfu_display_pct": (
                metrics.mfu * 100 if effective_amp == "fp8" else metrics.mfu_bf16 * 100
            ),
            "mfu_display_label": (
                f"MFU % ({effective_amp.upper()})" if effective_amp == "fp8"
                else "MFU % (BF16)"
            ),
            "effective_tflops_per_die": eff_tflops_per_die,
            "bf16_peak_per_die_tflops": bf16_peak_per_die,
            "mfu_6N_bf16_pct": metrics.mfu_6N_bf16 * 100,
            "mfu_op_predicted_pct": metrics.mfu_op_predicted * 100,
            "busy_fraction_sum": metrics.busy_fraction_sum,
            "hfu_pct": metrics.hfu * 100,
            "mbu_pct": metrics.mbu * 100,
            "throughput_tok_s": metrics.tokens_per_sec,
            "throughput_tok_gpu_s": metrics.tokens_per_sec_per_gpu,
            "memory_gb": val.memory.total / 1e9,
            "memory_static_gb": val.memory.static_total / 1e9,
            "memory_runtime_gb": val.memory.runtime_total / 1e9,
            # **GGGG 修 (2026-05-28)**: validate (公式) safe 但 simulator (lifecycle)
            # OOM 时, 升级 memory_status 到 'lifecycle_oom' 让用户立即知道两路径分歧
            # (用户报 bug: overview 行 安全 + MFU 100%, timeline 同 strategy 撞 OOM)。
            # 优先级: 公式 oom > lifecycle_oom > 公式 swap > 公式 safe。
            "memory_status": _mem_status_final,
            "simulator_oom_deadlock": bool(_sim_oom),
            "bubble_ms": result.bubble_time * 1e3,
            "bottleneck": result.bottleneck_class,
            "confidence": metrics.confidence,
            "strategy": strategy_dict,
            "rationale": rationale,
            "amp_dtype": effective_amp,
            # 拆解诊断（per-stage 归一化，跨集群可比）
            "stream_busy_per_stage": stream_busy_per_stage,
            "comm_nominal_per_stage_by_dim": comm_nominal_per_stage,
            "comm_exposed_per_stage_by_dim": comm_exposed_per_stage,
            "ideal_cube_iter_s": ideal_cube_iter,
            "bf16_peak_per_die_T": bf16_peak_per_die,
            "vector_peak_per_die_T": cluster.nodes[0].gpu_specs.fp32_tflops or 0,
            "phase_breakdown_s": dict(result.breakdown),
            "n_dies": n_dies,
            "pp": strategy_dict["pp"],
            "num_microbatches": strategy_dict["num_microbatches"],
            "zero_stage": strategy_dict.get("zero_stage", 1),
            # 实际用到的 dies = dp × tp × pp（EP 跟 DP 共享 rank 空间，不另算）。
            # active_dies 可能 < total_dies：例如某些 cluster 的 die 分解
            # 不利于 EP 均衡时，auto_pick 会截断 dp 到 ep 的倍数。
            "active_dies": strategy_dict["attn_dp"] * strategy_dict["tp"] * strategy_dict["pp"],
            "total_dies": n_dies,
            # GGGG 二修: legal=False 让 _rank() 把 lifecycle_oom 排到底
            "legal": _row_legal,
            "error": (
                "lifecycle 撞 GPU cap (公式认为 safe 但 simulator 真撞)"
                if not _row_legal else ""
            ),
        }
    except SystemExit as e:
        return {
            "cluster": cname, "total_gpus": cluster.total_gpus,
            "legal": False, "error": str(e),
            "strategy": strategy_dict, "rationale": rationale,
        }
    except Exception as e:  # noqa: BLE001
        return {
            "cluster": cname, "total_gpus": cluster.total_gpus,
            "legal": False, "error": f"{type(e).__name__}: {e}",
            "strategy": strategy_dict, "rationale": rationale,
        }


def _fmt_cell(val, key: str):
    """Format cell value as string. 统一返 str 避免 streamlit dataframe →
    pyarrow 转换在混合 float / "—" 时炸 ArrowTypeError。"""
    if isinstance(val, float):
        # 6N MFU 用 6 × active_params × tokens 近似——对 MLA-MoE 会高估
        # （MLA 的 LoRA 压缩让真实 FLOPs < 6N）。> 100% 时夹到 100%。
        if key == "mfu_6N_bf16_pct" and val > 100.0:
            return "100.00"
        return f"{val:.2f}"
    if isinstance(val, int):
        return str(val)
    if val is None:
        return "—"
    return str(val)


_MEM_STATUS_ZH = {
    "safe": "安全",
    "swap": "swap",
    "oom": "OOM",
    # **GGGG 修 (2026-05-28)**: lifecycle (per-tensor simulator) 撞 cap 但 validate
    # (aggregate-bytes 公式) 认为 safe — 提示用户两路径分歧, 通常 lifecycle 更准
    # (含 peak in-flight + sharding bug), 公式 safe 不代表实际 fit。
    "lifecycle_oom": "⚠️ lifecycle OOM (公式认为 safe)",
}


# Sidebar 共享配置的 key_prefix（必须跟 app.py 调用 render_shared_config_sidebar
# 时一致）。
_SHARED_PREFIX = "shared"


def _build_overrides_for_row(
    model_name: str, row: dict, seq_len: int,
) -> dict:
    """构造 overview 行对应的 sidebar overrides dict（widget key → value）。

    全部走"手动模式"路径（auto_pick=False）—— 让 sidebar 完整呈现这个集群
    实际用的 dp/tp/pp/ep/zero/recompute，方便用户直接微调。

    返回的 dict 由 common.render_apply_link_button 序列化进 cfg query
    param；新窗口打开 app.py 时 sidebar 在 widget 实例化前 consume 它。
    """
    s = row.get("strategy", {})
    moe_ep_val = s.get("moe_ep") or s.get("ep") or 1
    moe_ep_val = moe_ep_val if isinstance(moe_ep_val, int) and moe_ep_val >= 1 else 1
    dp_total = s.get("attn_dp", 1)
    # dp_data = distinct 数据副本数 = dp / moe_ep（跟 paper convention 一致）
    dp_data_val = s.get("moe_dp") or max(1, dp_total // max(moe_ep_val, 1))

    # seq_len 必须是 selectbox 选项里的值之一
    seq_options = [1024, 2048, 4096, 8192, 16384, 32768]
    seq_val = seq_len if seq_len in seq_options else min(
        seq_options, key=lambda x: abs(x - seq_len),
    )

    # ep selectbox 接受 None 表示"不是 MoE"，strategy 用 1 表示"无 EP"——映射
    ep_for_widget: int | None
    if moe_ep_val > 1:
        ep_for_widget = moe_ep_val
    else:
        ep_for_widget = None

    # 防御：把要推的值对齐到 sidebar 各 selectbox 的合法选项；
    # 若 auto_pick 算出来一个 selectbox 没列出的值（例如 8064-die 集群上的
    # dp_data=3、ep=192），就 snap 到最近的合法选项，避免 streamlit 抛
    # TypeError: bad argument type for built-in operation。
    def _snap(value, options):
        if value in options:
            return value
        # 只对可以比较的纯数字 options 做最近邻
        numeric = [o for o in options if isinstance(o, (int, float))]
        if not numeric or not isinstance(value, (int, float)):
            return options[0]
        return min(numeric, key=lambda o: abs(o - value))

    # dp_data 选项含 8064 (Atlas_960 / A3) 的 divisor（126=8064/64, 42=8064/192
    # 等），否则 _snap 会把 126 强制改 128 让 attn_dp=8192 ≠ cluster.total_dies 报错。
    dp_data_options = [
        1, 2, 3, 4, 6, 7, 8, 9, 12, 14, 16, 21, 24, 28, 32, 42, 48, 56, 63, 64,
        84, 96, 112, 126, 128, 144, 168, 192, 224, 252, 256, 288, 336, 384,
        448, 504, 512, 576, 672, 1008, 1024, 1152, 2016, 2048, 4032, 4096, 8064,
    ]
    # **Y 修 (2026-05)**: ep_options 加 512/768/1024 让大 expert 模型 (fake-kimi-10T
    # 1024 expert + 8192 cluster autopick ep=512, K3+ 模型 768/1024 expert) 不被
    # _snap 强制改成 384, 导致 attn_dp = dp_data × ep 算错 ≠ cluster.total_dies。
    # 用户报告 bug: fake-kimi-10T × Ascend_950DT_8192 应用到 sidebar 后 attn_dp=6144
    # (= 16 × 384 因 ep 从 512 被 snap 384, dp_data 不调整) ≠ cluster.total_dies=8192。
    ep_options = [
        None, 1, 2, 4, 8, 16, 32, 64, 96, 128, 144, 192, 256, 288, 384,
        512, 768, 1024,    # Y 修: 大 expert 模型 (fake-kimi-10T / 未来 K3+)
    ]
    tp_options = [1, 2, 4, 8, 16]
    pp_options = [1, 2, 4, 8, 12, 14, 15, 16, 20, 24, 28, 32, 48, 64]
    nmb_options = [1, 2, 4, 8, 16, 24, 30, 32, 48, 64, 96, 128, 192, 256, 384, 512]

    dp_data_val = _snap(dp_data_val, dp_data_options)
    ep_for_widget = _snap(ep_for_widget, ep_options) if ep_for_widget is not None else None
    tp_val = _snap(s.get("tp", 1), tp_options)
    pp_val = _snap(s.get("pp", 1), pp_options)
    nmb_val = _snap(s.get("num_microbatches", 1), nmb_options)

    # HSDP group_size：sidebar widget 选项含 8064 divisor (Atlas_A3 / Atlas_960
    # 8064-die cluster auto_pick 给 144 / 192 / 288 / 384 等非 2^k 值)，否则
    # _snap 改成 256 会让 8064/256=31.5 非整 → ParallelStrategy validator 抛错。
    #
    # 改用"原值优先"策略：直接用 auto_pick 给的值，不 snap 到固定列表 —
    # sidebar widget 会动态把它加进 options。
    hsdp_raw = s.get("hsdp_group_size")
    if hsdp_raw is None or s.get("zero_stage", 1) != 3:
        hsdp_val: int | None = None
    else:
        hsdp_val = int(hsdp_raw)   # 直接用，让 sidebar widget 动态接纳

    overrides: dict = {
        f"{_SHARED_PREFIX}_preset": "（自由配置）",   # 清掉 preset 标记防冲突
        f"{_SHARED_PREFIX}_preset_applied": None,
        f"{_SHARED_PREFIX}_model": model_name,
        f"{_SHARED_PREFIX}_cluster": row["cluster"],
        f"{_SHARED_PREFIX}_seq": seq_val,
        f"{_SHARED_PREFIX}_auto": False,                 # 走 manual 路径让所有字段显式呈现
        f"{_SHARED_PREFIX}_dp_mode": "dp_data × ep（paper 风格）",
        f"{_SHARED_PREFIX}_dp_data": dp_data_val,
        f"{_SHARED_PREFIX}_ep": ep_for_widget,
        f"{_SHARED_PREFIX}_tp": tp_val,
        f"{_SHARED_PREFIX}_pp": pp_val,
        f"{_SHARED_PREFIX}_mb": s.get("micro_batch", 1),
        f"{_SHARED_PREFIX}_nmb_manual": nmb_val,
        f"{_SHARED_PREFIX}_zero": s.get("zero_stage", 1),
        f"{_SHARED_PREFIX}_amp": s.get("amp_dtype", "bf16"),
        f"{_SHARED_PREFIX}_rec_manual": s.get("recompute", "none"),
        f"{_SHARED_PREFIX}_pp_sched_manual": s.get("pp_schedule", "1f1b"),
        f"{_SHARED_PREFIX}_nchunks_manual": s.get("num_chunks", 1),
        # ── 新增：activation offload + HSDP group_size 也要 round-trip ──
        # 老版本漏推这两个字段，导致 Overview 表里 legal 的 row 一应用到 sidebar
        # 就 OOM（offload=True 被丢成 False；HSDP group_size 被丢成 None 退化成纯
        # FSDP，跨 attn_dp=8192 RS/AG 慢且 mem 估算偏离）。
        #
        # **swap 状态 → 强制 offload=True**：memory_status="swap" 意味着内存 85-100%
        # 区间（紧张）。即使 row 的 strategy 没显式开 offload，sidebar 也应该开
        # 以反映"实际跑这个 config 需要 offload 才稳"。Per-Layer 视图也会自动有
        # h2d/d2h 事件耗时显示。
        f"{_SHARED_PREFIX}_offload_manual": (
            bool(s.get("offload_activations", False))
            or row.get("memory_status") == "swap"
        ),
        f"{_SHARED_PREFIX}_hsdp_group_manual": hsdp_val,
        # **D11 (2026-05)**: domino_ep/chunks 也要 round-trip (D8 给 sweep
        # cartesian 加了, 但 sidebar override 漏 → 用户从 overview "应用到
        # sidebar" 后丢)。 所有 user-facing strategy 字段都要从 sweep / sidebar /
        # overrides 三个入口对齐 — 见 tests/unit/test_strategy_field_roundtrip.py
        f"{_SHARED_PREFIX}_domino_ep_manual": bool(s.get("domino_ep", True)),
        f"{_SHARED_PREFIX}_domino_chunks_manual": int(s.get("domino_chunks", 4)),
    }
    return overrides


def render(key_prefix: str = "ov") -> None:
    st.subheader("模型 × 集群 总览")
    st.caption(
        "对选定模型，在每个集群上用 auto_pick 选默认策略跑仿真，并排展示 "
        "iter_time / MFU / 显存。"
        "**MFU (BF16-norm)** 是论文兼容口径（DeepSeek V3 / Megatron-LM 都用这个分母）。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        models = list(MODEL_REGISTRY.keys())
        model_name = st.selectbox(
            "模型", models, index=model_default_index(models),
            key=f"{key_prefix}_model",
        )
    with c2:
        seq_len = seq_len_select_slider("训练序列长度 seq_len", key=f"{key_prefix}_seq")
    with c3:
        # GlobalTokensSizeLimit：每 iter 全局 token 上限（micro_batch / num_microbatches
        # 由 auto_pick 自动选 —— 不再 hardcode user-input 的 micro_batch）。
        # 默认 64M（paper convention）。32M-512M 按 2 倍率枚举。
        _TOKEN_BUDGET_OPTIONS = {
            "32M": 32 * 1024 * 1024,
            "64M (默认)": 64 * 1024 * 1024,
            "128M": 128 * 1024 * 1024,
            "256M": 256 * 1024 * 1024,
            "512M": 512 * 1024 * 1024,
        }
        tb_label = st.select_slider(
            "🎯 GlobalTokensSizeLimit",
            options=list(_TOKEN_BUDGET_OPTIONS.keys()),
            value="64M (默认)",
            key=f"{key_prefix}_token_budget",
            help="每 iter 全局 tokens 上限（= MBS × num_microbatches × dp_data × seq_len）。"
                 "auto_pick 在此 budget 下自动选 MBS / num_microbatches。"
                 "DSV3 paper 用 64M；研究阶段可调 128M-512M 跑大 batch。",
        )
        token_budget = _TOKEN_BUDGET_OPTIONS[tb_label]
        # 兼容下游：默认 mbs 给 auto_pick 当 hint（实际由 token_budget 决定）
        micro_batch = 1

    # ── Auto-pick 候选维度 expander ──
    # 每个维度是一个 multiselect，**chip 风格**：每个值是可移除标签；数字维度
    # （PP/TP/ZeRO/EP/HSDP_g/SP）支持手动输入新值 (`accept_new_options=True`)。
    # - 空 multiselect = 用 auto_pick 单值（不展开）
    # - 单值 = 强制该值（如 ZeRO 候选只填 [2] 等价于以前的"ZeRO 统一=2"）
    # - 多值 = sweep cartesian
    # ZeRO override 已折叠到此处的 ZeRO 候选 multiselect。
    #
    # **Pre-fill + Re-simulate 按钮**：每个 multiselect 用 ref cluster
    # (`Ascend_950DT_8192`) 的 auto_pick 单值预填；用户改 multiselect 只更新
    # draft 状态，不触发 sim 重跑；点 "🔄 重新模拟" 按钮才把 draft commit 给
    # simulator。Model/seq_len/token_budget 任一变 → version_key 失效 →
    # multiselects 重新预填 + committed 也同步刷新（自动重跑新 model 的 auto）。
    # **Phase F++ YAML 驱动 (2026-05)**: _sweep_meta 由
    # `llmperf/configs/autopick_candidates.yaml` 加载, 跟 autopick_best 共用 source。
    # YAML 维度顺序: pp/tp/zero/recompute/offload/ep/hsdp_g/sp/mb/nmb
    from llmperf.configs.autopick_candidates import (
        is_heuristic_dim as _is_heuristic_dim,
        load_autopick_candidates as _load_autopick_cfg,
    )
    _yaml_cfg = _load_autopick_cfg()
    _sweep_meta = []
    for _dim_name in _yaml_cfg.dim_names():
        _d = _yaml_cfg.dim(_dim_name)
        _label = f"{_dim_name.upper()} 候选"
        _sweep_meta.append((
            _dim_name, _label, list(_d.options), _d.allow_add, _d.help,
        ))

    # ── Pre-fill multiselects with auto_pick default values ──
    # Reference cluster (锚点 Ascend_950DT_8192) 上的 auto_pick 给每个 dim 取一个
    # 默认值预填到 multiselect。用户进来就能看到"对锚点集群 auto_pick 会选什
    # 么"，再自己加/删值做 sweep。
    _REF_CLUSTER = (
        "Ascend_950DT_8192" if "Ascend_950DT_8192" in CLUSTER_REGISTRY
        else next(iter(CLUSTER_REGISTRY.keys()))
    )

    # 先读 sidebar 模型覆写（auto_pick 一致性）；后面 sim 也用同一份
    overrides_dict = get_shared_model_overrides()
    overrides_items = tuple(sorted(overrides_dict.items())) if overrides_dict else ()
    _model_for_ref = (
        MODEL_REGISTRY[model_name].model_copy(update=overrides_dict)
        if overrides_dict else MODEL_REGISTRY[model_name]
    )

    # 计算 auto_pick 默认值（个别 model/cluster 不兼容时返回空字典）
    auto_defaults: dict[str, list] = {dim: [] for dim, _, _, _, _ in _sweep_meta}
    try:
        _ref_auto = auto_pick(
            _model_for_ref, CLUSTER_REGISTRY[_REF_CLUSTER],
            seq_len=seq_len, token_budget=token_budget,
        )
        _refs = _ref_auto.strategy
        auto_defaults = {
            "pp":        [int(_refs.pp)],
            "tp":        [int(_refs.tp)],
            "zero":      [int(_refs.zero_stage)],
            "recompute": [str(_refs.recompute)],
            "offload":   [bool(_refs.offload_activations)],
            "ep":        ([int(_refs.moe_ep)] if (_model_for_ref.is_moe and _refs.moe_ep) else []),
            "hsdp_g":    ([int(_refs.hsdp_group_size)] if (_refs.zero_stage == 3 and _refs.hsdp_group_size) else []),
            "sp":        ([int(_refs.sp)] if _refs.sp and _refs.sp > 1 else []),
        }
    except Exception:  # noqa: BLE001
        pass

    # **2026-05 UX 改版**: 不再 pre-fill widget。默认 widget 全空 = "用 auto_pick
    # 自动选" (最快路径), 各 dim 的 auto_pick 推荐值显示在 help text 里。
    # 这样 widget 状态语义清晰: 空 = auto, 有值 = override/sweep。
    # 之前 pre-fill 容易让用户误以为"这些值是必填"或"我必须自己删才能用 auto"。
    # **version_key prefix `v2_empty|`**: 强制重置 session_state (老 session 的
    # pre-fill 值在 prefix bump 后会被清掉, 用户看到真正的空 widget)。
    _version_key = (
        f"v2_empty|{model_name}|{seq_len}|{token_budget}|"
        f"{_REF_CLUSTER}|{overrides_items!r}"
    )
    _last_ver_key = f"{key_prefix}_picks_version"
    # **2026-05 UX**: 替换 9 multiselect + 2 checkbox 为 SINGLE YAML 文本框。
    # 用户直接编辑 YAML 配置 (跟 llmperf/configs/autopick_candidates.yaml 同 schema)。
    # YAML 默认内容 = simplified per-dim defaults; 用户改任意行后点 '🔄 重新模拟' 应用。
    import yaml as _yaml

    def _yaml_text_default() -> str:
        """生成默认 YAML 文本 (per-dim defaults, 含 inline 注释解释 auto_pick 行为)。

        每行 inline 注释解释当前 default 值在该维度的具体语义 (auto_pick 的启发式
        / heuristic OOM escalation / literal 字面量 / formula resolve)。用户读 YAML
        就懂每个 dim 默认下做什么，不需要查代码或 help text。
        """
        # 每维 auto_pick / heuristic / literal 的具体行为简介（YAML inline 注释用）。
        # 跟 `llmperf/core/strategy_search.py::auto_pick` + `autopick_candidates.yaml`
        # 的 help 字段对齐。 含义 + 影响 + 可选值 简短说明。
        _DEFAULT_BEHAVIOR_HINT: dict[str, str] = {
            "pp":            "Pipeline 并行 stage 数。 含义: pp=N 把 num_layers 切 N 段跨 rank。 影响: 减权重显存 1/N 但加 PP bubble。 可选 [1,2,4,8] (真实多 stage DAG 仿真上限 pp≤8) / 'auto_pick' (= min(8, max(1, num_layers//4)))",
            "tp":            "Tensor 并行 (Megatron 切矩阵)。 含义: tp=N 把 QKV/FFN 矩阵切 N 份用 AR 拼接。 影响: 减显存但每 layer 2 AR overhead 主导, MoE/MLA tp=1 几乎总赢。 可选 [1,2,4,8] (dense 模型才考虑 >1)",
            "zero":          "ZeRO 切分阶段 (跨 dp 切 optim/grad/param)。 含义: 1=optim only; 2=+grad RS; 3=+param AG (HSDP)。 影响: 减显存但加 comm。 默认全 sweep [1,2,3], OOM 自动跳过单个不可行",
            "recompute":     "Activation 重算 (compute 换显存)。 含义: bwd 时重跑 fwd 省 activation。 可选 none/selective/sublayer/full (省 0/30/50/75% 显存, HFU 涨相应)。 **默认 enum sweep [none, selective, sublayer]** (不含 full, HFU +33% 让 perf 过悲观; 需要 full 时手动加进 list)。 跟 offload [false, true] 联合 cartesian = 6 候选, _rank 选 max-MFU winner",
            "offload":       "CPU activation offload (async PCIe H2D/D2H)。 含义: fwd 算 activation 后搬 CPU, bwd 时 prefetch 回。 影响: 省 30-60% GPU activation 但加 32 GB/s PCIe 占用。 **默认 enum sweep [false, true]** (跟 recompute [none/sel/sub] 联合 6 候选)",
            "ep":            "Expert 并行 (MoE 跨 ep group 切 expert)。 含义: ep=N 每 rank 持 n_experts/N 个 expert, 用 alltoall 路由 token。 影响: 减 expert 权重 1/ep 但每 layer 2 alltoall。 auto_pick = max common divisor ≤ n_experts of (dp, n_experts); dense→1",
            "hsdp_g":        "HSDP group_size (zero=3 only, 跨 dp 分 inner group)。 含义: group 内 param AG 走 intra-node, group 间 grad AR iter-end。 影响: AG 走快 NVLink/UB 而非慢 IB。 auto_pick = 最快非 intra_package tier domain 内最大 dp 因子",
            "sp":            "Sequence 并行 (跨 rank 切 seq 维度, Ulysses/Ring)。 含义: sp=N 每 rank 持 seq/N token 的 K/V, ring/all2all 交换。 影响: 减 attn activation 1/sp 让长 context 可行。 'seq/4k' = seq_len//4096 (per-rank seq≈4k); 'seq/Nk' = seq_len//(N×1024)",
            "mb":            "micro_batch/MBS。 含义: 每个 microbatch 内每个 data rank 的 sequence 数。 影响: 大 MBS 提高单次算子 batch 维度, 但 activation/HBM 近似线性增长。 auto_pick = 使用 auto_pick 输出的 micro_batch; 手动可写 mb: [2] 或 micro_batch: [2]",
            "nmb":           "num_microbatches (pp>1: 1F1B mb 数; pp=1: grad accumulation steps)。 含义: 把 global batch 切 nmb 份累加。 影响: 大 nmb hide PP bubble (pp>1) 或摊销 HSDP AR (pp=1) 但 iter ∝ nmb。 auto_pick = pp>1 时 ≈4*pp; pp=1 时 nmb=1 + MBS 放大",
            "domino_ep":     "Domino EP (Comet/EPS-MoE): MoE dispatch_a2a/expert/combine_a2a 拆 chunk 让 compute hide a2a。 含义: chunk pipelined 让 NIC 跟 cube 重叠。 影响: hide a2a ~70-80% (实测 Comet ICLR'25)。 默认 [true] = SOTA; false = 保守 baseline",
            "domino_chunks": "Domino 切 N chunk 数。 含义: N 大 hide 多但 α-overhead (N×launch latency) 加。 可选 [2,4,8,16]: N=4 (默认) Comet 推荐; N=8 EPS-MoE 报更高 hide 需 per-expert tokens ≥ 1024; N≥16 α 反让 a2a 变长",
            "amp_dtype":     "混精训练 dtype (主 GEMM 跑低精度, attn/norm 仍 bf16)。 含义: 影响 cube/FA 时长 (fp8≈2× bf16, fp4≈4×)。 可选 bf16/fp16/fp8/fp4。 auto_pick = 跟随 model.paper_amp_dtype (DSV3-Paper=fp8, K2.6=bf16, DSV4-Pro-Paper=fp4)",
            "pp_schedule":   "PP 调度算法 (决定 fwd/bwd microbatch 怎么排)。 含义: 不同 schedule 算 bubble 大小 + cross-stage overlap + memory footprint。 可选: **dualpipe (默认, SOTA)** = DSV3 §3.4 双向并行 hide bubble ~50%; **dualpipe_v (NEW)** = Cut-in-half V-shape (activation ↓50% + bubble +16% + p2p ×2, memory-tight 场景); 1f1b = Megatron 经典; zb_h1 = Zero-Bubble 拆 input/weight grad; gpipe = naive (bubble 大, 仅 reference)",
            "num_chunks":    "PP num_chunks (interleaved 1F1B 切 K 段轮转)。 含义: 把每 stage layers 再切 K 段跑更细颗粒交错。 影响: bubble 减 1/K 但 p2p 次数 ∝ K + activation buffer ×K。 默认 [1] = 普通 1F1B; 2-4 = interleaved (Megatron 常用); dualpipe 不用此参数",
        }

        lines = [
            "# Auto-pick 候选 YAML — 每行 'dim: [候选值列表]  # 该值的实际语义'",
            "# 留 [auto_pick] / [heuristic] = 单值 (最快路径); 多值 = cartesian sweep",
            "# 行尾注释解释每个 default 值的具体行为；改值后注释保留不会影响 parse",
            "",
        ]
        for _dim_name in _yaml_cfg.dim_names():
            _d = _yaml_cfg.dim(_dim_name)
            # YAML inline list 格式
            _vals = list(_d.default)
            # 字符串带引号, 其它直接 dump
            _items_str = ", ".join(
                f"'{v}'" if isinstance(v, str) else
                ("true" if v is True else "false" if v is False else str(v))
                for v in _vals
            )
            _hint = _DEFAULT_BEHAVIOR_HINT.get(_dim_name, "")
            if _hint:
                lines.append(f"{_dim_name}: [{_items_str}]  # {_hint}")
            else:
                lines.append(f"{_dim_name}: [{_items_str}]")
            # **U 修 (2026-05)**: 每个 dim 后加空行, 视觉分隔多行 inline 注释
            # (各 dim 注释 ~150 字符自动 wrap 多行, 不加空行会让相邻 dim 视觉粘连)
            lines.append("")
        return "\n".join(lines)

    _yaml_key = f"{key_prefix}_yaml_draft"
    _committed_yaml_key = f"{key_prefix}_committed_yaml"

    # YAML 初始化 / 重置：
    # - 首次进入页面（session_state 没这个 key） → 写入默认 YAML
    # - 当前值是空字符串 / 全空白（用户清空了 或 hot-reload 残留 或 上次会话被 clobbered）
    #   → 重新写入默认 YAML（避免用户看到空文本框）
    # - version_key 变化（model / seq_len / token_budget / ref_cluster / overrides 任一变）
    #   → 重写默认 YAML（新场景下 auto_pick 默认应跟新条件一致）
    _default_yaml_text = _yaml_text_default()
    _existing_draft = st.session_state.get(_yaml_key, "")
    _needs_yaml_init = (
        _yaml_key not in st.session_state
        or not str(_existing_draft).strip()
        or st.session_state.get(_last_ver_key) != _version_key
    )
    if _needs_yaml_init:
        st.session_state[_yaml_key] = _default_yaml_text
        st.session_state[_committed_yaml_key] = _default_yaml_text
        st.session_state[_last_ver_key] = _version_key

    def _parse_yaml_picks(yaml_text: str) -> tuple[dict, list[str]]:
        """Parse YAML → (sweep_picks dict, list of error messages).
        Sweep_picks[dim] = tuple of values (resolved later)。 错误用空 dict + msg。
        """
        errors: list[str] = []
        try:
            parsed = _yaml.safe_load(yaml_text) or {}
        except _yaml.YAMLError as e:
            return {}, [f"YAML 解析失败: {e}"]
        if not isinstance(parsed, dict):
            return {}, ["YAML 顶层必须是 dict (key=dim_name, val=list)"]
        picks: dict[str, tuple] = {}
        for k, v in parsed.items():
            k = "mb" if k == "micro_batch" else k
            if k not in _yaml_cfg.dim_names():
                errors.append(f"未知维度 '{k}', 跳过")
                continue
            if v is None:
                continue
            if not isinstance(v, list):
                errors.append(f"维度 '{k}' 值必须是 list, 跳过")
                continue
            picks[k] = tuple(v)
        return picks, errors

    with st.expander(
        "🔬 Auto-pick 候选维度 YAML — 修改后需点 '🔄 重新模拟' 才会重跑仿真",
        expanded=False,
    ):
        st.caption(
            f"📝 **YAML 配置编辑** (跟 `llmperf/configs/autopick_candidates.yaml` 同 schema)。"
            f"留 `[auto_pick]` = 用 auto_pick 单值 (最快路径)。"
            f"多值 = cartesian sweep。anchor cluster: `{_REF_CLUSTER}`。"
            f"\n\n**特殊 token**: `auto_pick` (= 调 auto_pick 取值), "
            f"`heuristic` (= recompute/offload OOM 升级模式), "
            f"`seq/4k` / `seq/8k` 等 (= seq_len // (N×1024))。"
        )
        # **HH 修 (2026-05)**: 编辑框直接用 streamlit-ace (ACE editor) 显示 yaml
        # 语法高亮 + vim keybinding, 取代原 `st.text_area` + 独立 `st.code` 预览
        # 折叠区两段式 UX。 注释 `#` / 键 / 值 / 字符串 在 editor 内**直接**用不同颜色,
        # 跟 vim/VSCode 编辑体验一致。
        #
        # streamlit-ace 是 0.1.1 稳定包, 包装 ACE editor (跟 Cloud9 / Brackets 同源)。
        # `keybinding="vim"` 启 vim mode (hjkl / i / esc / : / etc.)。
        # `auto_update=True` 让编辑实时写回 session_state (跟原 text_area 行为一致),
        # sim 是 `@st.cache_data` 装饰不会因 rerun 自动重跑。
        from streamlit_ace import st_ace
        _existing_yaml = st.session_state.get(_yaml_key, "")
        _draft_yaml = st_ace(
            value=_existing_yaml,
            language="yaml",
            theme="tomorrow_night",        # 深色主题 + yaml 注释/key/string 各色
            keybinding="vim",               # vim 键位 (用户要求 "类似 vim 编辑框")
            font_size=13,
            tab_size=2,
            show_gutter=True,               # 显示行号
            show_print_margin=False,
            wrap=False,
            auto_update=True,               # 实时同步 (跟 text_area 同行为)
            min_lines=18,
            key=f"{_yaml_key}_ace",
        )
        # st_ace 不像 text_area 那样自动写 session_state[key], 手动同步让下游 cmp 工作
        st.session_state[_yaml_key] = _draft_yaml or ""
        st.caption(
            "💡 ACE editor: **vim 键位** (hjkl/i/esc/`:`), yaml 语法高亮 (注释 / 键 / 值 / 字符串自动着色), 跟 vim/VSCode 一致。"
        )

        # Parse draft + show validation
        _draft_picks, _yaml_errors = _parse_yaml_picks(_draft_yaml)
        if _yaml_errors:
            for _err in _yaml_errors:
                st.warning(f"⚠️ {_err}")

    # Draft / Committed YAML 比较
    _committed_yaml = st.session_state.get(_committed_yaml_key, "")
    _has_pending_diff = _draft_yaml.strip() != _committed_yaml.strip()
    _committed_picks, _ = _parse_yaml_picks(_committed_yaml)
    _committed_picks_items: tuple[tuple[str, tuple], ...] = tuple(
        (dim, vals) for dim, vals in sorted(_committed_picks.items()) if vals
    )

    # **2026-05 UX**: "重新模拟" 按钮移到下方模型 header 行右侧 (见 1093 行附近);
    # 这里仅 inline 提示 pending 状态 (无按钮)。
    if _has_pending_diff:
        st.caption(
            "✏️ Auto-pick 候选已修改但**未应用**。点下方模型 header 右侧 "
            "'🔄 重新模拟' 按钮应用并重跑。"
        )

    # 实际给 simulator 用的是 committed (用户点 '重新模拟' 后才更新)
    sweep_picks_items = _committed_picks_items

    # **JJJJ-3 二修 (2026-05-29)**: 默认就枚举 ZeRO 维度候选 (跟 auto_pick_best YAML
    # 默认 `zero: [1,2,3]` sweep 一致 — auto-pick 的真实语义本就是多 ZeRO 候选选最优)。
    # 让 auto-pick 主仿真**一次跑完**即把全部候选存到 best_row["_all_candidates"],
    # 候选明细区直接读已存数据 (不用勾 checkbox 触发额外重跑全部集群)。 用户在 YAML
    # 编辑器已填 zero picks 时尊重其定义, 不覆盖。
    if not any(dim == "zero" for dim, _ in sweep_picks_items):
        sweep_picks_items = sweep_picks_items + (("zero", (1, 2, 3)),)

    # 集群多选默认折叠（15+ 个集群时它会占大半个屏幕）。需要筛选时点开。
    # **D10 (2026-05)**: 用户要求默认全选 — v2 sweep + LRU cache + serial
    # 已优化, 跑 17 集群仍可接受 (~30-60s wall, 全 cluster 对比是用户主诉求)。
    # 用户可在 expander 内取消勾选不想跑的集群。
    # **O 修 (2026-05)**: 默认不勾 HWJ_690_8192 (用户要求, 该集群较少用)。
    # **T 修 (2026-05)**: 再加 6 个 cluster 默认不勾 (用户要求精简对比集群,
    # 小集群 / 同代际重复 SKU / 不常用 SRV 变种):
    #   - Ascend_A3_384 (384 dies 小集群, 大模型测试通常用 8192)
    #   - NV_H800_IB_2048 (2048 dies, 大集群用 NV_H800_IB_8192)
    #   - Ascend_950PR_432T_8192 (跟 _378T 同代际, 仅 HBM 容量差异)
    #   - Ascend_950PR_SRV16_432T_8192 (服务器变种, 跟 _432T 数字接近)
    #   - Ascend_950DT_1024 (小集群, 大集群用 _8192)
    #   - Ascend_960_POD72_2T4_192G_8064 (POD72 变种 192G 内存, 跟 _9T0_270G 比少用)
    # **AA 修 (2026-05)**: 再加 Ascend_950PR_378T_8192 (跟 _432T 同代际 PR 变种)。
    # **GGG 修 (2026-05-28)**: 再加 Ascend_950DT_DY_8192 + Ascend_950DT_144G_8192
    # (跟 Ascend_950DT_8192 同代际 DT 变种, 用户要求默认不勾以精简对比集群)。
    # **NNN 修 (2026-05-28)**: 加 Ascend_950PR_SRV16_378T_8192 (用户要求 950PR 全
    # 系列默认不勾, 跟 _432T 已 exclude 同质)。
    # **TTT 修 (2026-05-28)**: 用户要求默认只勾 Ascend_950DT_8192 一个 cluster,
    # 加快 dashboard 打开速度 (sweep 17 cluster 即使 LRU cache 也 30-60s, 单 cluster
    # < 5s)。 _V2_DEFAULT_INCLUDE 显式 whitelist 取代 EXCLUDE blacklist。
    # 用户仍可在 expander 内勾其它 cluster 跑对比。
    _V2_DEFAULT_INCLUDE = {"Ascend_950DT_8192"}
    all_clusters = list(CLUSTER_REGISTRY.keys())
    _V2_DEFAULT_CLUSTERS = [c for c in all_clusters if c in _V2_DEFAULT_INCLUDE]
    sel_key = f"{key_prefix}_subset"
    # **Streamlit anti-pattern 修复**: 不能同时 set session_state + 传 default 给
    # widget (streamlit 会 warn "widget had value set via Session State API")。
    # 解法: 只 set session_state, 不传 default。widget 第一次 render 时从
    # session_state 读初值, 之后保持 widget state 同步。
    if sel_key not in st.session_state:
        st.session_state[sel_key] = _V2_DEFAULT_CLUSTERS
    cur_selected = st.session_state[sel_key]
    with st.expander(
        f"🎯 对比集群筛选（已选 {len(cur_selected)}/{len(all_clusters)}） — "
        f"v2 默认全选 {len(all_clusters)} 个集群; 展开 expander 取消勾选不想跑的",
        expanded=False,
    ):
        cluster_subset = st.multiselect(
            "对比集群（v2 默认全部加入模拟）",
            all_clusters,
            # **不传 default**: session_state 已 pre-init, 重复传会触发 anti-pattern warn
            key=sel_key,
            label_visibility="collapsed",
        )

    # `overrides_items` 已在 Auto-pick 候选 expander 之前（line ~912）计算过；这里直接用
    # **JJJJ-4 修 (2026-05-29)**: session_state 显式缓存 sim 结果, 让**勾选表格行**
    # (st.dataframe on_select=rerun / 候选 AgGrid 选行) 触发的 rerun **不重跑仿真**。
    # `_simulate_model_on_clusters` 虽有 @st.cache_data, 但实测勾选行仍偶发重跑
    # (cache key 含 overrides_items / sweep_picks_items, 某些 rerun 下 cache miss);
    # 这里按 sim 配置算 key, key 不变 (选行不改配置) → 直接读 session_state rows,
    # 完全绕过 _simulate 调用 (无 progress, 秒回)。 配置变 / 点重新模拟 → key 变 → 重跑。
    _sim_cache_key = (
        model_name, tuple(cluster_subset), seq_len, micro_batch,
        overrides_items, token_budget, sweep_picks_items,
    )
    _sim_cache_slot = f"{key_prefix}_sim_result_cache"
    _cached_sim = st.session_state.get(_sim_cache_slot)
    if _cached_sim is not None and _cached_sim[0] == _sim_cache_key:
        rows = _cached_sim[1]   # 选行 rerun: 配置没变 → 读缓存, 不重跑
    else:
        rows = _simulate_model_on_clusters(
            model_name, seq_len, micro_batch, tuple(cluster_subset),
            model_overrides_items=overrides_items,
            token_budget=token_budget,
            sweep_picks_items=sweep_picks_items,
        )
        st.session_state[_sim_cache_slot] = (_sim_cache_key, rows)

    # **2026-05 UX**: 模型 header 行右侧放 "重新模拟" 按钮 (跟用户改 sweep_picks
    # 后想 commit 的位置接近, 不用再回头找 expander 内部按钮)。
    _hdr_col1, _hdr_col2 = st.columns([4, 1])
    with _hdr_col1:
        st.subheader(
            f"{model_name}  ·  共 {len(rows)} 个集群  ·  seq_len={seq_len}"
        )
    with _hdr_col2:
        if st.button(
            "🔄 重新模拟",
            key=f"{key_prefix}_resim_btn",
            type="primary",
            use_container_width=True,
            disabled=not _has_pending_diff,
            help=(
                "应用上方 Auto-pick 候选维度 YAML 的修改并重跑仿真。"
                "**仅在 draft != committed 时可点。**"
            ),
        ):
            # Commit draft YAML → committed YAML; downstream re-parse on next render
            st.session_state[_committed_yaml_key] = st.session_state.get(
                _yaml_key, "",
            )
            st.rerun()

    if not rows:
        st.warning("未选择任何集群。")
        return

    st.markdown("### 各集群结果")
    # 列定义：(row_key, display_label, header_tooltip)。tooltip 通过
    # st.column_config.Column(help=...) 注入，hover 列名时显示。
    # 注：6N MFU 位置 2026-05 改到主 MFU 右侧（显存列前），不再紧跟 MFU %。
    n_routed_for_help = getattr(
        MODEL_REGISTRY.get(model_name, None), "num_routed_experts", None
    ) or 0
    ep_help = (
        f"Expert Parallel size：把 {n_routed_for_help} 个 routed experts 切到 EP "
        "个 rank 上（每 rank 持 num_routed_experts/EP 个 expert）。EP=experts → "
        "1 expert/rank（DSV3 paper convention，a2a 流量最小）。"
        if n_routed_for_help else
        "Expert Parallel size：MoE experts 切的并行度。dense 模型显示 '—'。"
    )
    # **DDDD 修 (2026-05-28)**: 列名按 amp_dtype 切换。 amp_dtype=fp8 时显示
    # "MFU % (FP8)" 用 metrics.mfu (fp8 peak 分母) 而非默认 bf16-norm 的 132% 偏高。
    # 取第一行 (legal) 的 amp_dtype 作为整 model 列名 (1 model × N cluster 视图,
    # 全行 amp_dtype 同 → 统一列名 OK)。
    _first_amp = "bf16"
    for _r in rows:
        if _r.get("legal") and _r.get("amp_dtype"):
            _first_amp = _r["amp_dtype"]
            break
    _mfu_col_label = "MFU % (FP8)" if _first_amp == "fp8" else "MFU % (BF16)"
    _mfu_col_help = (
        "Model FLOPs Utilization：实际算力 / FP8 cube peak (amp_dtype=fp8 时)。"
        "fp8 训练用 fp8 peak 作分母, 物理对; bf16 训练用 bf16 peak。"
        if _first_amp == "fp8" else
        "Model FLOPs Utilization：实际算力 / BF16 cube peak。"
        "BF16 训练时 bf16 peak 作分母。"
    )
    display_cols_meta = [
        ("cluster", "集群", "集群名（hover 看 description）"),
        ("__active_dies_label__", "已用 dies",
            "iter 真实使用的 die 数 = attn_dp × tp × pp × sp。括号内是占总 dies 的百分比。"
            "未用 dies 通常是因为 ep/tp 不整除导致的对齐截断。"),
        ("pp_choice_short", "PP",
            "Pipeline Parallel size（流水线 stage 数）。pp=1 表示无 pipeline。"),
        ("__nmb_label__", "nmb",
            "num_microbatches：1F1B/DualPipe 调度的 microbatch 数。pp>1 时通常 = 4×pp。"
            "pp=1 时等于 grad accumulation 步数。"),
        ("__sp_label__", "SP",
            "Sequence Parallel size：长序列下把 seq 维切到多 rank 算 attn (Ulysses/Ring)。"
            "sp=1 显示 '—'。"),
        ("zero_stage", "ZeRO",
            "ZeRO 切分阶段：1=optim、2=optim+grad、3=optim+grad+param。"
            "z=3 + HSDP 是 8k+ 大集群常用配置。"),
        ("__ep_label__", "EP", ep_help),
        ("iter_time_p50_ms", "iter P50 (ms)",
            "单 iter 时长（中位数）。受 schedule（DualPipe/1F1B）+ bubble 影响。"),
        # DDDD: 用 mfu_display_pct + 动态 label (按 amp_dtype 切 FP8 / BF16)
        ("mfu_display_pct", _mfu_col_label, _mfu_col_help),
        ("effective_tflops_per_die", "单卡有效算力 (TFLOPS)",
            "per-die 实际跑出来的 BF16-equivalent TFLOPS = total_useful_flops / iter / total_dies。"),
        ("__batch_label__", "attn_mbs/moe_mbs/m/GAS/attn_dp",
            "5 个 batch 维度："
            "attn_mbs=每 attn rank 的 sequence 数 = micro_batch；"
            "moe_mbs=一个 EP group 通过 a2a combine 后整组看到的 = MBS × moe_ep；"
            "m=num_microbatches；GAS=grad_accum_steps；attn_dp=attn rank 数。"
            "全局 GBS = mbs × m × attn_dp × GAS = moe_mbs × m × moe_dp × GAS。"),
        ("hfu_pct", "HFU %",
            "Hardware FLOPs Utilization：包括 recompute extra fwd 的总 flops。"
            "HFU > MFU（recompute on 时）反映为节省 activation 多算的代价。"),
        ("mbu_pct", "MBU %",
            "Memory Bandwidth Utilization：HBM 实际利用率。"
            "compute-bound 模型很低（5-15%），memory-bound 模型高（40%+）。"),
        ("throughput_tok_gpu_s", "tokens/gpu/s",
            "per-die 吞吐 = global_tokens / iter_time / total_dies。"
            "跟 MFU 强相关，但绝对值更直观。"),
        # 参考/诊断口径放在主表格右侧、显存列前面，避免占用主表格中央位置。
        # 2026-05 顺序定为：6N MFU → MFU 算子推演 → busy frac → 显存。
        # 三者都是"跟主 MFU/iter 对账或解释的辅助列"，集中在一起方便对照。
        ("mfu_6N_bf16_pct", "6N MFU (BF16)",
            "用 6N tokens 估算 flops 的 MFU（N=参数数，6=fwd+bwd*2 经典近似）。"
            "跟显式 op flops 算的 MFU 通常差 ±5%。"),
        ("mfu_op_predicted_pct", "MFU 算子推演 %",
            "用 per-op MFU 推演加权得到的 MFU 估计，跟主 MFU 应该接近。"
            "偏差大说明 op_model util 表跟主 simulator 口径不一致。"),
        ("busy_fraction_sum", "busy frac",
            "stream busy fraction 总和 = Σ(tc + fa + vec + comm) / iter_time。"
            "≤ 1 (无 overlap) 或 > 1 (有 overlap)，反映流水并发紧凑度。"),
        ("__memory_summary__", "显存 GB (静态+运行时=总)",
            "静态=param+grad+optim+master；运行时=activation+comm/pp buffer+fragmentation。"
            "三者相加跟 GPU HBM 容量比较看是否安全。"),
        ("memory_status", "显存状态",
            "safe=在 capacity 内；swap=offload 到 CPU；oom=即使 offload 也装不下；"
            "**lifecycle_oom (GGGG)**=公式 safe 但 per-tensor simulator 撞 cap "
            "(lifecycle 含 peak in-flight + sharding 修, 更准)。"),
        ("__recompute_offload__", "recompute/offload",
            "Activation 节省策略: recompute 模式 (none/sel/sub/full/fg) + 是否启用 "
            "activation offload (PCIe → CPU)。"
            "示例: 'rc=sub' = sublayer recompute, 'rc=full +off' = 全 recompute + offload。"),
        ("confidence", "置信度",
            "仿真置信度标记，反映 model 的校准成熟度（calibration 表越完整越高）。"),
    ]
    # 简化下游用法：拆 (k, label) 给 row build，col_help 给 column_config
    display_cols = [(k, label) for (k, label, _) in display_cols_meta]
    col_help_map = {label: help_text for (_, label, help_text) in display_cols_meta}

    # ── Pre-pass: 为 attn_mbs/moe_mbs/m/GAS/attn_dp 列算每段 max width ──
    # 主循环里 r["__batch_tuple__"] 会被填好；这里先做一遍 dry-run 走一遍
    # 主循环逻辑可能麻烦，所以把 batch_tuple 的提取提到 pre-pass：
    _batch_tuples = []
    for r in rows:
        try:
            sd = r.get("strategy", {})
            mbs = int(sd.get("micro_batch", 1) or 1)
            moe_ep_ = int(sd.get("moe_ep", 1) or 1)
            tup = (
                mbs,
                mbs * moe_ep_,
                int(sd.get("num_microbatches", 1) or 1),
                int(sd.get("grad_accum_steps", 1) or 1),
                int(sd.get("attn_dp", 1) or 1),
            )
        except Exception:
            tup = None
        _batch_tuples.append(tup)
    _batch_widths = [1, 1, 1, 1, 1]
    for tup in _batch_tuples:
        if not tup:
            continue
        for i, v in enumerate(tup):
            _batch_widths[i] = max(_batch_widths[i], len(str(v)))
    # figure-space U+2007 跟 ASCII 数字等宽（绝大多数 proportional 字体都符合），
    # 用它右对齐 pad 让所有 "/" 上下对齐看着整齐。
    FIG_SPACE = " "
    def _pad_batch(tup) -> str:
        if not tup:
            return "—"
        parts = [str(v).rjust(_batch_widths[i], FIG_SPACE) for i, v in enumerate(tup)]
        return "/".join(parts)
    # 把 padded 字符串塞回每行（legal + OOM 都覆盖到，下面主循环直接读）
    for r, tup in zip(rows, _batch_tuples):
        r["__batch_label__"] = _pad_batch(tup)

    # **L 修 (2026-05)**: 默认按"单卡有效算力 (TFLOPS)"降序排
    # (= MFU(BF16) × BF16 peak per die, 直观反映每张卡跑出多少 TFLOPS 有效计算)。
    # OOM / illegal rows 沉底 (没 effective_tflops_per_die 字段, 视为 -inf)。
    # 用户能一眼看出"哪个集群跑得最快", 不需手动点 column header 排序。
    rows.sort(
        key=lambda r: float(r.get("effective_tflops_per_die") or 0.0)
        if r.get("legal", True)
        else float("-inf"),
        reverse=True,
    )

    table_rows = []
    for r in rows:
        if not r.get("legal", True):
            # 全部用 str 占位，避免 pyarrow 列类型混淆
            # OOM row：仍展示尝试过的 zero_stage（若有 strategy），方便看 override 生效
            zero_val = "—"
            try:
                zero_val = str(r.get("strategy", {}).get("zero_stage", "—"))
            except Exception:
                pass
            pp_choice_oom = "—"
            try:
                pp_choice_oom = (
                    r.get("pp_choice_short")
                    or f"{r.get('strategy', {}).get('pp', '—')}"
                )
            except Exception:
                pass
            # 已用 dies (含 %)。总 dies 通过集群名隐含，不显示。
            try:
                sd = r.get("strategy", {})
                active = sd.get("attn_dp", 1) * sd.get("tp", 1) * sd.get("pp", 1)
                total = r.get("total_dies") or r["total_gpus"]
                pct = (active / total * 100) if total else 0
                active_label = f"{active} ({pct:.0f}%)"
            except Exception:
                active_label = "—"
            # EP 列在 OOM 行也尽量展示（strategy 已有），只显示 ep 数字
            try:
                sd_oom = r.get("strategy", {})
                ep_oom = sd_oom.get("moe_ep") or sd_oom.get("ep") or 1
                ep_label_oom = str(ep_oom) if (ep_oom and ep_oom >= 2) else "—"
            except Exception:
                ep_label_oom = "—"
            # attn_mbs/moe_mbs/m/GAS/attn_dp label 已经在 pre-pass 里算好（含
            # OOM 行）。这里不再重复算，直接读 r["__batch_label__"]。
            sp_val_oom = "—"
            try:
                sp_v = r.get("strategy", {}).get("sp", 1) or 1
                sp_val_oom = str(sp_v) if sp_v > 1 else "—"
            except Exception:
                pass
            nmb_val_oom = "—"
            try:
                nmb_v = r.get("strategy", {}).get("num_microbatches", 1) or 1
                nmb_val_oom = str(int(nmb_v))
            except Exception:
                pass
            table_rows.append({
                "集群": str(r["cluster"]),
                "已用 dies": active_label,
                "PP": pp_choice_oom,
                "nmb": nmb_val_oom,
                "SP": sp_val_oom,
                "ZeRO": zero_val,
                "EP": ep_label_oom,
                "iter P50 (ms)": "—",
                # DDDD: 用 dtype-aware label (跟 display_cols_meta 一致)
                _mfu_col_label: "—",
                "6N MFU (BF16)": "—",
                "单卡有效算力 (TFLOPS)": "—",
                "MFU 算子推演 %": "—",
                "busy frac": "—",
                # pre-pass 已对齐填好；直接读
                "attn_mbs/moe_mbs/m/GAS/attn_dp": r.get("__batch_label__", "—"),
                "HFU %": "—", "MBU %": "—",
                "tokens/gpu/s": "—",
                "显存 GB (静态+运行时=总)": "—",
                "显存状态": "不合法",
                # FFFF: OOM 行也显示 attempted strategy (而非 "—"), 让用户看到
                # autopick 试的是什么 (e.g. "🔄 sublayer · 💾 offload" 仍 OOM)
                "recompute/offload": _format_rc_offload(r.get("strategy", {})),
                "置信度": "—",
            })
            continue
        # 派生显示字段：已用 dies（含 % 利用率）。包含 sp 维度。
        # 总 dies 通过集群名隐含可查，列里不再显示节省横向空间。
        try:
            sd_active = r.get("strategy", {})
            active = r.get("active_dies") or (
                sd_active["attn_dp"] * sd_active["tp"] * sd_active["pp"]
                * max(sd_active.get("sp", 1), 1)
            )
            total = r.get("total_dies") or r.get("n_dies") or r["total_gpus"]
            pct = (active / total * 100) if total else 0
            r["__active_dies_label__"] = f"{active} ({pct:.0f}%)"
        except Exception:
            r["__active_dies_label__"] = "—"
        # 派生显示字段：SP（序列并行度）。sp=1 显示 "—"，> 1 显示数字。
        try:
            sp_v = r.get("strategy", {}).get("sp", 1) or 1
            r["__sp_label__"] = str(sp_v) if sp_v > 1 else "—"
        except Exception:
            r["__sp_label__"] = "—"
        # 派生显示字段：nmb（num_microbatches，pp / GAS 决定）
        try:
            nmb_v = r.get("strategy", {}).get("num_microbatches", 1) or 1
            r["__nmb_label__"] = str(int(nmb_v))
        except Exception:
            r["__nmb_label__"] = "—"
        # 派生显示字段：EP（含 expert/rank 比例，方便看是否均衡）。
        # MOE 模型才显示有意义的 EP；dense 模型显示 "—"。
        # 注：MODEL_REGISTRY 已在文件顶部 import，函数内不能再写 `from ... import
        # MODEL_REGISTRY`——Python 会把它当 local 变量，导致函数开头的
        # `list(MODEL_REGISTRY.keys())` 抛 UnboundLocalError。
        try:
            sd = r["strategy"]
            ep = sd.get("moe_ep") or sd.get("ep") or 1
            if ep and ep >= 2:
                # 只显示 ep 数字；experts/rank 比例移到列头 tooltip 里展示
                r["__ep_label__"] = str(ep)
            else:
                r["__ep_label__"] = "—"
        except Exception:
            r["__ep_label__"] = "—"
        # attn_mbs/moe_mbs/m/GAS/attn_dp 五元组的 padded label 已经在 pre-pass 里
        # 通过跨所有 rows 取 max-width 算好，存在 r["__batch_label__"]。
        # 物理含义：
        # - attn_mbs = 每个 attn rank 看到的 sequence 数 = micro_batch
        # - moe_mbs = 一个 EP group 通过 a2a combine 后整组看到的 = MBS × moe_ep
        # - m = num_microbatches（1F1B 调度的 microbatch 数）
        # - GAS = grad_accum_steps（梯度累加外循环）
        # - attn_dp = 一个 pp stage 内 attention rank 数
        # 全局 GBS = attn_mbs × m × attn_dp × GAS = moe_mbs × m × moe_dp × GAS
        # 派生显示字段：显存合并列 "静态+运行时=总"，格式 "46.8+44.0=90.8"
        try:
            static_gb = float(r.get("memory_static_gb") or 0.0)
            runtime_gb = float(r.get("memory_runtime_gb") or 0.0)
            total_gb = static_gb + runtime_gb
            r["__memory_summary__"] = (
                f"{static_gb:.1f}+{runtime_gb:.1f}={total_gb:.1f}"
            )
        except Exception:
            r["__memory_summary__"] = "—"
        # 派生显示字段：recompute/offload 组合标签 (FFFF 修 2026-05-28 提高可读性)
        # 用 emoji + 中文短标签让用户一眼看懂当前 activation 节省策略状态。
        # 老格式 "rc=sub +off" 难读 → 新格式 "🔄 sublayer · 💾 offload"。
        r["__recompute_offload__"] = _format_rc_offload(r.get("strategy", {}))
        table_rows.append({
            label: (
                _MEM_STATUS_ZH.get(r[k], r[k])
                if k == "memory_status"
                else _fmt_cell(r[k], k)
            )
            for k, label in display_cols
        })

    # 行可选 —— 多选模式：
    #   - 单选 1 行 → 「应用到 sidebar」单集群推到 Timeline/仿真器/显存分解
    #   - 选 2 行+ → 「集群对比拆解」跳到新 tab 看耗时拆解
    # 表高度按行数动态计算（每行 ~35px + 38px 表头 + 2px 边框），让全部行
    # 一次性展示不出滚动条；超过 30 行才封顶到 1100px 避免页面无限拉长
    table_height = min(38 + 36 * max(len(table_rows), 1) + 4, 1100)
    # 把"集群"列 pin 到左边，横向滚动时保持可见（Streamlit 1.45+ 支持 column
    # pinning via column_config.Column(pinned=True)）。
    # 2026-05：原本"已用 dies"也跟"集群"一起 pin，但实际使用反馈"已用 dies"
    # 跟集群名常常同时可见已经足够（不必占第二个 freeze 列宽度），所以只 pin
    # 集群名一列，横向滚动时让"已用 dies"也跟着滚。
    # column_config：所有列都注入 hover tooltip（help=）。
    column_cfg = {}
    for k, label in display_cols:
        help_text = col_help_map.get(label, "")
        pinned = label == "集群"
        column_cfg[label] = st.column_config.Column(
            help=help_text or None,
            pinned=pinned if pinned else None,
        )
    event = st.dataframe(
        table_rows, width="stretch", height=table_height,
        selection_mode="multi-row",
        on_select="rerun",
        column_config=column_cfg,
        key=f"{key_prefix}_table",
    )
    selected_idxs = (
        event.selection.rows if event and hasattr(event, "selection") else []
    )

    if len(selected_idxs) == 1:
        sel_row = rows[selected_idxs[0]]
        if sel_row.get("legal"):
            cluster_n = sel_row["cluster"]
            # DDDD: dtype-aware MFU display
            mfu = sel_row.get("mfu_display_pct", sel_row.get("mfu_bf16_pct", 0))
            ac1, ac2 = st.columns([3, 1])
            with ac1:
                st.success(
                    f"✅ 已选中 **{cluster_n}**（MFU {mfu:.1f}%，"
                    f"iter {sel_row['iter_time_p50_ms']:.0f} ms，"
                    f"显存 {sel_row['memory_runtime_gb']+sel_row['memory_static_gb']:.0f} GB）。"
                    f"再勾 1 个集群可对比拆解；点右侧按钮在新窗口打开 **Timeline** 看"
                    f"GPU profiler 视图，sidebar / 仿真器 / 显存分解 也自动同步这套配置。"
                )
            with ac2:
                from llmperf.dashboards.common import render_apply_link_button
                _overrides = _build_overrides_for_row(
                    model_name, sel_row, seq_len,
                )
                render_apply_link_button(_overrides)   # 默认 label "⚡ 打开此 模型x集群", tab="tl"
        else:
            st.warning(
                f"⚠️ {sel_row['cluster']} 配置不合法（{sel_row.get('error', '')}），无法应用"
            )
    elif len(selected_idxs) >= 2:
        # 多选 → 把所选集群 + model + seq_len 推到 session_state，
        # 然后给个按钮跳转到「集群对比拆解」tab
        sel_rows = [rows[i] for i in selected_idxs]
        legal_sel = [r for r in sel_rows if r.get("legal")]
        cluster_names = [r["cluster"] for r in legal_sel]
        ac1, ac2 = st.columns([3, 1])
        with ac1:
            st.info(
                f"🔬 已选中 **{len(legal_sel)}** 个集群（{', '.join(cluster_names)}）。"
                f"点右侧按钮跳到「集群对比拆解」tab 看为什么这些集群在 **{model_name}** "
                f"上性能不同：per-stream busy / bubble / phase / pipeline 结构全维度对比。"
            )
        with ac2:
            if st.button(
                "🔬 集群对比拆解 →",
                key=f"{key_prefix}_compare_btn",
                type="primary",
                use_container_width=True,
                disabled=len(legal_sel) < 2,
            ):
                st.session_state["__cluster_compare_state__"] = {
                    "model": model_name,
                    "clusters": cluster_names,
                    "seq_len": seq_len,
                    "micro_batch": micro_batch,
                    # 把当前 overview 的 override 配置一起带过去，让 compare tab
                    # 用一致的 strategy 拿数据；否则会回到 auto_pick 默认值，跟用户
                    # 看到的 overview 数字对不上
                    "sweep_picks_items": sweep_picks_items,
                    "token_budget": token_budget,
                }
                st.session_state["__active_tab__"] = "cmpcl"
                st.rerun()

    # **JJJJ-3 三修 (2026-05-29)**: auto-pick 候选明细 — AgGrid 统一表, 每列**表头
    # 自带筛选** (Excel 式, 点列标题旁 ☰ 图标输入条件筛, 替代之前表格外一排独立下拉框)。
    # 候选在 auto-pick 主仿真已枚举存好 (best_row["_all_candidates"], JJJJ-2), 这里
    # 直接读 (不额外重跑); 全部集群候选合并成一张表, 按单卡有效算力降序, ✅=winner。
    # 整区放一个 expander, 折叠=收起。 没装 streamlit-aggrid 时 _render_candidate_grid
    # fallback st.dataframe (sort + 全局 search)。
    _all_cand_pairs = [
        (r["cluster"], c)
        for r in rows
        for c in (r.get("_all_candidates", []) or [])
    ]
    if _all_cand_pairs:
        with st.expander(
            f"🔍 auto-pick 候选明细 ({len(_all_cand_pairs)} 个候选 · 可搜索 / 排序 / 收起)",
            expanded=False,
        ):
            st.caption(
                "auto-pick 主仿真已枚举的全部候选 (含 ZeRO 维度 sweep, 一次跑完直接存, "
                "无需额外重跑); ✅ = 实际选中 winner; 按单卡有效算力降序。 "
                "**点列标题排序 + 表格右上角 🔍 搜索筛选** (输入集群名 / `pp=4` / `z=3` 等); "
                "点行选中可打开此 模型x集群。"
            )
            # 按单卡有效算力降序 (OOM/不合法沉底)
            _sorted_pairs = sorted(
                _all_cand_pairs,
                key=lambda p: (
                    float(p[1].get("effective_tflops_per_die") or 0.0)
                    if p[1].get("legal") else float("-inf")
                ),
                reverse=True,
            )
            # **JJJJ-5 (2026-05-29)**: 候选表行可单选, 选中 → 显示"打开此 模型x集群"
            # 按钮 (跟主表一样: 用该候选 strategy 构造 overrides, 新窗口打开 Timeline +
            # 同步 sidebar/仿真器/显存分解)。 选中候选不重跑仿真 (JJJJ-4 缓存)。
            _sel_cand = _render_candidate_grid(_sorted_pairs, key=f"{key_prefix}_cand_grid")
            if _sel_cand is not None:
                from llmperf.dashboards.common import render_apply_link_button
                _cc1, _cc2 = st.columns([3, 1])
                if _sel_cand.get("legal"):
                    _mfu = _sel_cand.get("mfu_display_pct") or 0.0
                    _eff = _sel_cand.get("effective_tflops_per_die") or 0.0
                    with _cc1:
                        st.success(
                            f"✅ 已选候选 **{_sel_cand['cluster']} · {_sel_cand.get('tag','')}** "
                            f"(MFU {_mfu:.1f}%, 有效算力 {_eff:.0f} TFLOPS)。 "
                            f"点右侧按钮在新窗口打开此 **模型 × 集群** 看 Timeline; "
                            f"sidebar / 仿真器 / 显存分解 也自动同步这套配置。"
                        )
                    with _cc2:
                        _cand_ov = _build_overrides_for_row(model_name, _sel_cand, seq_len)
                        render_apply_link_button(_cand_ov)
                else:
                    with _cc1:
                        st.warning(
                            f"⚠️ 候选 {_sel_cand.get('tag','')} 不合法 "
                            f"({_sel_cand.get('error', 'OOM')}), 无法打开。"
                        )

    legal = [r for r in rows if r.get("legal")]
    if legal:
        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            # DDDD: dtype-aware MFU bar chart
            _bar_dtype = (legal[0].get("amp_dtype", "bf16") or "bf16").upper()
            fig.add_trace(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r.get("mfu_display_pct", r.get("mfu_bf16_pct", 0)) for r in legal],
                text=[
                    f"{r.get('mfu_display_pct', r.get('mfu_bf16_pct', 0)):.1f}%"
                    for r in legal
                ],
                textposition="outside",
                marker_color=COLORS["tensorcore"],
                name=f"MFU ({_bar_dtype})",
            ))
            fig.update_layout(
                title=f"各集群 MFU ({_bar_dtype})",
                yaxis_title="%", height=360,
            )
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_mfu_bar")

        with col2:
            fig2 = go.Figure(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r["throughput_tok_gpu_s"] for r in legal],
                text=[f"{r['throughput_tok_gpu_s']:,.0f}" for r in legal],
                textposition="outside",
                marker_color=COLORS["tensorcore"],
            ))
            fig2.update_layout(
                title="单 GPU 吞吐 (tokens/gpu/s)",
                yaxis_title="tokens/gpu/s", height=360,
            )
            st.plotly_chart(fig2, width="stretch", key=f"{key_prefix}_thr_bar")

        col3, col4 = st.columns(2)
        with col3:
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r["iter_time_p50_ms"] for r in legal],
                name="P50", marker_color="#1565C0",
            ))
            fig3.add_trace(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r["iter_time_p95_ms"] for r in legal],
                name="P95", marker_color="#90CAF9",
            ))
            fig3.update_layout(
                title="单 iter 耗时 (ms, P50 + P95)",
                barmode="overlay", height=360,
            )
            st.plotly_chart(fig3, width="stretch", key=f"{key_prefix}_iter_bar")

        with col4:
            fig4 = go.Figure()
            fig4.add_trace(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r["memory_static_gb"] for r in legal],
                text=[f"{r['memory_static_gb']:.0f}GB" for r in legal],
                textposition="inside",
                marker_color="#5E35B1",
                name="静态（参数 + 梯度 + 优化器 + master）",
            ))
            fig4.add_trace(go.Bar(
                x=[r["cluster"] for r in legal],
                y=[r["memory_runtime_gb"] for r in legal],
                text=[f"{r['memory_runtime_gb']:.0f}GB" for r in legal],
                textposition="inside",
                marker_color="#EF6C00",
                name="运行时（激活峰值 + 通信 / PP 缓冲）",
            ))
            fig4.update_layout(
                title="单卡显存：静态（小） + 运行时（峰值）",
                yaxis_title="GB", barmode="stack", height=360,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig4, width="stretch", key=f"{key_prefix}_mem_bar")

    with st.expander("自动选择的策略明细（按集群展开）"):
        for r in rows:
            st.markdown(
                f"**{r['cluster']}** —— {r.get('rationale', '')}  \n"
                f"`{r.get('strategy', {})}`"
            )
            if not r.get("legal", True):
                st.error(r.get("error", ""))

    if legal:
        # DDDD: dtype-aware best-MFU 排序 + label
        best = max(legal, key=lambda r: r.get("mfu_display_pct", r.get("mfu_bf16_pct", 0)))
        fastest = min(legal, key=lambda r: r["iter_time_p50_ms"])
        best_thr = max(legal, key=lambda r: r["throughput_tok_gpu_s"])
        _metric_dtype = (legal[0].get("amp_dtype", "bf16") or "bf16").upper()
        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"MFU 最高（{_metric_dtype}）",
            f"{best.get('mfu_display_pct', best.get('mfu_bf16_pct', 0)):.1f}%",
            best['cluster'],
        )
        c2.metric(
            "iter 最快",
            fmt_time(fastest["iter_time_p50_ms"] / 1e3),
            fastest["cluster"],
        )
        c3.metric(
            "tokens/gpu/s 最高",
            f"{best_thr['throughput_tok_gpu_s']:,.0f}",
            best_thr["cluster"],
        )

        st.caption(
            "全量训练锁 BF16；FP8 建模待校准。MFU 用 BF16 峰值做分母 —— "
            "与 DeepSeek V3 / Megatron-LM 论文口径一致。"
            " · **MFU 算子推演 = Σ (op_busy_fraction × op_util)** —— 由各算子在 timeline 的"
            "繁忙时长加权它的 util。所有 op_util ≤ 1.0，所以这个值是 MFU 的**理论上界**。"
            "若 MFU > MFU 算子推演，说明 simulator 在 useful_FLOPs 或 iter_time 上有"
            "建模误差（当前 ~1.4× 偏差，多来自 DualPipe 解析公式和 timeline 缩放的不一致，"
            "follow-up 修复中）。"
            " · **busy frac** = 单卡总繁忙时长 / iter，> 1.0 表示多 stream 真并发。"
            " · **6N MFU** (paper convention) = `6 × P_active × distinct_tokens / "
            "(peak × time)`，distinct_tokens = `attn_mbs × m × attn_dp × GAS × seq_len`。"
            "对 MoE+EP 配置受 moe_ep 冗余**结构性下界**制约："
            "`6N MFU ≈ MFU / (moe_ep × non_moe_frac + moe_frac)`。"
            "DSV3 + moe_ep=256 下 6N MFU 上限约 0.5-1%（这是真实物理：MFU 高反映 HW 利用率高，"
            "6N MFU 低反映 distinct work / 总冗余 work 比例，差 ~128×）。"
            "想要 6N MFU 高需要减小 moe_ep（增大 dp_data，更少 attn 冗余）。"
        )

        with st.expander("📐 每行 MFU 计算公式逐项展开（点开看怎么算的）"):
            for r in legal:
                cluster_obj = CLUSTER_REGISTRY[r["cluster"]]
                spec = cluster_obj.nodes[0].gpu_specs
                # DDDD: dtype-aware peak + label
                _r_amp = (r.get("amp_dtype", "bf16") or "bf16").lower()
                if _r_amp == "fp8" and spec.fp8_tflops:
                    _peak = spec.fp8_tflops * 1e12
                    _peak_label = "FP8"
                else:
                    _peak = spec.fp16_tflops * 1e12
                    _peak_label = "BF16"
                n_dies = r['total_gpus'] * cluster_obj.nodes[0].gpu_specs.dies_per_package
                _mfu_val = r.get("mfu_display_pct", r.get("mfu_bf16_pct", 0))
                st.markdown(
                    f"""
**{r['cluster']}**：
- per-die peak {_peak_label}: {_peak/1e12:.0f} TFLOPS
- iter_time: {r['iter_time_p50_ms']:.1f} ms · total_dies: {n_dies}
- **MFU ({_peak_label})** = useful_FLOPs / (peak_{_peak_label} × n_dies × iter) = **{_mfu_val:.2f}%**
"""
                )


if __name__ == "__main__":
    st.set_page_config(page_title="模型 × 集群 总览", layout="wide")
    st.title("模型 × 集群 总览")
    render()
