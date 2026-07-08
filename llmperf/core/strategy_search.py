"""Topology-aware strategy auto-pick (doc/modeling/parallel_strategy.md §5.2).

Two entry points:

1. `auto_pick(model, cluster)` — fast heuristic, returns a single sensible
   default strategy (pp / tp / ep / zero / recompute) based on cluster
   topology. Used by overview dashboard as a starting candidate.

2. `auto_pick_best(model, cluster)` — **multi-dim sweep + simulation**：
   enumerate (pp, zero, recompute, tp, offload, hsdp_group_size) candidates,
   simulate each, return the legal + memory-safe + MFU-max winner. **Same
   algorithm the overview dashboard uses**, exposed here so manual scripts
   and CLI get matching numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.simulator_versions import V2_LATEST


@dataclass
class AutoStrategyResult:
    strategy: ParallelStrategy
    rationale: str


def _tp_cap(model: ModelConfig) -> int:
    if model.attn_type in ("mla", "mla_dsa", "csa_hca"):
        return model.num_attention_heads
    return model.num_kv_heads or model.num_attention_heads


def _largest_factor_le(target: int, n: int) -> int:
    """Largest divisor of n that is ≤ target and ≥ 1."""
    for k in range(min(target, n), 0, -1):
        if n % k == 0:
            return k
    return 1


def _largest_common_divisor_le(target: int, *ns: int) -> int:
    """≤ target 的、同时整除所有 ns[i] 的最大正整数（即 ≤ target 的公因子最大值）。

    用于 EP 选择：要求 ep 同时整除 ranks_after_tp_pp（dp 是 ep 的整数倍）和
    num_routed_experts（每个 EP rank 持有整数个 expert，负载均衡）。

    例：_largest_common_divisor_le(384, 1024, 384) = 128
       （DSV4-Pro 在 8192 dies、tp=1、pp=8 → ranks=1024。1024 与 384 的公因子
       中 ≤ 384 的最大是 128 → 每 rank 持 384/128 = 3 个 expert，均衡）
    """
    if not ns:
        return 1
    # 取最小的 ns 作为枚举上限的天花板，target 二次封顶
    cap = min(target, min(ns))
    for k in range(cap, 0, -1):
        if all(n % k == 0 for n in ns):
            return k
    return 1


def _ep_sweep_candidates(
    dp: int, n_experts: int | None, max_count: int = 4,
) -> list[int]:
    """生成 EP sweep 候选（top-K 同时整除 dp 和 n_experts 的 divisor，由大到小）。

    跟 `_largest_common_divisor_le` 一样的约束（ep | dp 且 ep | n_experts），但
    返回 top-K 而不是单个最大。**最大** = 当前 auto_pick 启发式选的；其余是更
    小的备选——更多 experts/rank 但 a2a 流量更小，sweep simulator 选最优。

    例：dp=8192, n_experts=256 → gcd=256, divisors of 256: [256,128,64,32,16,...]
        返回 [256, 128, 64, 32] (max_count=4)

    例：dp=1024, n_experts=384 → gcd=128, divisors of 128 (also of 384):
        [128, 64, 32, 16]
    """
    if n_experts is None or n_experts < 2 or dp < 2:
        return [1]
    # 共同 divisor（实际上就是 gcd(dp, n_experts) 的所有 divisor）
    cap = min(dp, n_experts)
    candidates = []
    for k in range(cap, 1, -1):
        if dp % k == 0 and n_experts % k == 0:
            candidates.append(k)
            if len(candidates) >= max_count:
                break
    return candidates if candidates else [1]


def _hsdp_g_sweep_candidates(
    dp: int, fast_domain: int, max_count: int = 3,
) -> list[int]:
    """生成 HSDP group_size sweep 候选（top-K dp 因子 ≤ fast_domain，由大到小）。

    auto_pick 启发式选最大；sweep 也试小一档（cap/2, cap/4）—— 极少数 case 下
    smaller g 可能跟 prefetch 调度更配，给 simulator 自己挑。

    例：dp=8192, fast_domain=64 → 候选 [64, 32, 16]
    例：dp=576, fast_domain=384 → 候选 [288, 144, 72]
    """
    cap = min(fast_domain, dp)
    candidates = []
    for k in range(cap, 1, -1):
        if dp % k == 0:
            candidates.append(k)
            if len(candidates) >= max_count:
                break
    return candidates if candidates else [None]  # type: ignore[list-item]


def _sp_sweep_candidates(
    dp: int, ep: int, seq_len: int, sp_base: int = 4096,
    max_count: int = 3,
) -> list[int]:
    """生成 SP sweep 候选（top-K dp 因子，>= 1，满足 dp/sp >= ep）。

    auto_pick 启发式: `sp_target = seq_len / 4k`（aggressive，per-rank seq ≈ 4k）。
    sweep 增加保守候选：`sp_target / 2` (per-rank seq ≈ 8k) 等。seq <= 4k 时返回 [1]。

    例：seq=128k, dp=8192, ep=256 → aggressive sp_target=32
        cap = dp/ep = 32 → 候选 [32, 16, 8]
    """
    if seq_len <= sp_base:
        return [1]
    sp_aggressive_target = max(1, seq_len // sp_base)
    sp_cap = max(1, dp // max(ep, 1))
    candidates = []
    # 从 aggressive 往 conservative 走
    for k in [sp_aggressive_target, sp_aggressive_target // 2, sp_aggressive_target // 4]:
        if k < 1:
            continue
        v = _largest_factor_le(min(k, sp_cap), dp)
        if v >= 1 and v not in candidates:
            candidates.append(v)
            if len(candidates) >= max_count:
                break
    return candidates if candidates else [1]


def auto_pick(
    model: ModelConfig,
    cluster: ClusterConfig,
    *,
    seq_len: int = 4096,
    micro_batch: int = 1,
    zero_stage_override: int | None = None,
    token_budget: int = 64 * 1024 * 1024,    # default 64M tokens/iter
    pp_cap: int | None = 8,
) -> AutoStrategyResult:
    """Heuristic strategy:

    1. tp = min(gpus_per_node, num_kv_heads, total_gpus)
    2. ep = min(num_routed_experts, total_gpus / tp) for MoE
    3. pp = min(num_layers / 4, num_nodes) but cap so dp >= 1
    4. dp = total_dies / (tp * pp * (sp=1))
    5. zero_stage chosen based on memory feasibility (default 1/2)
       - 若 `zero_stage_override` 不为 None，按 override 走（且 HSDP group_size
         会基于 override 后的 zero_stage 重新选）
    6. recompute = selective by default
    7. amp_dtype = fp8 if model.fp8_native and gpu supports fp8, else bf16
    """
    total_dies = cluster.total_dies

    # TP heuristic.
    # - Dense models (Llama / GPT): TP=8 (one node) is the sweet spot.
    # - MLA-attention MoE (DSV3): paper-tested TP=1 — the QKV / output
    #   projection is small once compressed via KV-LoRA, and avoiding the
    #   per-layer TP-AR cuts iter_time materially. Larger DP+EP makes up
    #   for the lost parallelism.
    # - Practical cap: 8. Past that AllReduce overhead grows linearly.
    TP_CAP_DEFAULT = 8
    if model.attn_type in ("mla", "mla_dsa", "csa_hca") and model.is_moe:
        tp_target = 1
    else:
        tp_target = TP_CAP_DEFAULT
    tp = _largest_factor_le(
        min(tp_target, _tp_cap(model)),
        total_dies,
    )

    # PP — aim for layers // 4 stages when we have enough ranks left to
    # afford it. Don't gate on num_nodes: chiplet platforms (A3) have
    # num_nodes=1 but thousands of dies → PP very much makes sense.
    #
    # **真实多 stage DAG 仿真上限 pp≤8 (2026-05, pp_cap)**: pp>1 真跑多 stage/mb DAG,
    # pp=16 时 DAG 规模 (W=2pp ~30万节点 / ~60s) 不可行 → 默认 clamp pp_target 到
    # pp_cap=8, 跟 autopick_candidates.yaml pp.options [1,2,4,8] 对齐。
    # **pp_cap=None (内存可行性分析专用, e.g. cluster_info 模型容量上限二分搜)**:
    # 不 clamp —— 容量分析是纯 MemoryModel feasibility, 不跑 DAG 仿真, 应反映真实
    # 硬件容量 (允许 pp 大到把权重切到很碎), 不受仿真 tractability 上限约束。
    ranks_after_tp = total_dies // tp
    if ranks_after_tp >= 8:    # plenty of room — let PP soak up layers//4
        pp_target = max(1, model.num_layers // 4)
        if pp_cap is not None:
            pp_target = min(pp_cap, pp_target)
        pp = _largest_factor_le(pp_target, ranks_after_tp)
        # Ensure dp*ep can still be ≥ 2 (otherwise drop pp)
        if ranks_after_tp // max(pp, 1) < 2:
            pp = _largest_factor_le(ranks_after_tp // 2, ranks_after_tp)
    else:
        pp = 1

    # EP — for MoE, EP shards the routed-expert FFN across some subset of
    # ranks.
    #
    # 约束（必须同时满足，避免 imbalance / 残卡）：
    #   1. ep | ranks_after_tp_pp（dp 是 ep 的整数倍）
    #   2. ep | n_routed_experts（每个 EP rank 持有整数个 expert，均衡负载）
    #
    # 例：DSV4-Pro (384 exp) × 8192 dies, tp=1, pp=8 → ranks_after_tp_pp=1024。
    #     1024 与 384 的公因子 ≤ 384 中最大 = 128 → 每 rank 3 experts ✓
    #     旧版本只看约束 1 → ep=256，但 384/256=1.5 不整数，imbalanced ❌
    #
    # 退化策略：若公因子 < 2 → 接受截断 dp 到 ep 的整数倍（active_dies < total_dies）
    ranks_after_tp_pp = max(1, total_dies // (tp * pp))
    ep_val: int | None = None
    dp = max(1, total_dies // (tp * pp))
    dp_truncated_for_ep = False
    if model.is_moe and model.num_routed_experts:
        ep_target = min(model.num_routed_experts, ranks_after_tp_pp)
        # 主路径：同时整除 dp 和 n_experts
        ep_val = _largest_common_divisor_le(
            ep_target, ranks_after_tp_pp, model.num_routed_experts
        )
        if ep_val < 2:
            # 公因子不足 → 退化：选 n_experts 的最大 divisor ≤ ranks，
            # 然后截断 dp 到 ep 的倍数（牺牲 active_dies 换 expert 均衡）
            cap = min(model.num_routed_experts, ranks_after_tp_pp)
            ep_val_fallback = _largest_factor_le(cap, model.num_routed_experts)
            if ep_val_fallback >= 2:
                ep_val = ep_val_fallback
                new_dp = (dp // ep_val) * ep_val
                if new_dp >= ep_val:
                    dp = new_dp
                    dp_truncated_for_ep = True
                else:
                    # 救火失败：dp 比 ep 还小 → 放弃 EP（experts 全副本）
                    ep_val = None
            else:
                ep_val = None

    # ── SP (Sequence Parallel) 自动启用 ──
    # 长 seq 训练时 activation memory ~ B·S·H·d，对 S 是 linear。S = 128k 时
    # 单 die 激活就 ~200 GB（DSV3 / V4-Pro），远超 A5 96GB / H800 80GB。
    # 解决：SP 把 seq 维切到多个 rank（ring-attention / Ulysses），activation
    # per rank 除以 sp。
    #
    # **激进 SP 目标**：sp_target = seq_len / 4096，让有效 seq per rank ≈ 4k
    # （baseline 短 seq 尺度）。这样 activation 增长被 sp 完全抵消，per-rank
    # activation 跟 seq=4k 几乎一致。
    #   seq=4k    → sp_target=1 (跟 sp=1 一致，no-op)
    #   seq=8k    → sp_target=2
    #   seq=32k   → sp_target=8
    #   seq=128k  → sp_target=32
    #   seq=512k  → sp_target=128
    # 实际 sp 取 min(sp_target, dp//ep, dp 的最大因子)；通常被 dp/ep 限制。
    #
    # 阈值：seq_len > 4096 即考虑 SP（sp_target >= 2）。
    # 约束：
    #   1. sp | dp（sp 是 dp 的因子，整除约束）
    #   2. dp/sp >= max(ep, 1)，MoE 仍有完整 EP group
    #   3. sp 占用一部分 attn_dp（让 attn_dp 减小到 dp/sp）
    SP_SEQ_BASE = 4096  # sp_target = seq / SP_SEQ_BASE
    sp = 1
    if seq_len > SP_SEQ_BASE:
        sp_target = max(1, seq_len // SP_SEQ_BASE)
        # sp 必须能整除 dp（不影响 EP / TP / PP 维度）；且 dp/sp >= max(ep, 1)
        # 让 MoE 仍有完整 EP group。
        min_dp_after_sp = max(ep_val or 1, 1)
        sp_cap = max(1, dp // min_dp_after_sp)
        sp = _largest_factor_le(min(sp_target, sp_cap), dp)
        if sp >= 2:
            dp = dp // sp  # 让出 sp 维度，attn_dp 缩 sp 倍

    # Microbatch count: aim for at least 4× pp microbatches when pipelined.
    # 占位：MBS / num_microbatches 在所有其他 strategy 参数算完后再选
    # （需要 OOM 检查时要构造完整 ParallelStrategy，所以放最后）。这里先
    # 给 n_mb 初值，方便后续 PP schedule 不会异常。
    n_mb = max(1, 4 * pp)

    # **PP 只留 DualPipe-V (2026-05-29, 用户要求)**: pp>1 一律 dualpipe_v —— 其余
    # schedule (1f1b / dualpipe / zb / gpipe) auto-pick 不再选 (闭式 `_iter_*` 公式
    # 仍保留作 back-compat / fallback)。 pp=1 无 pipeline, schedule 无意义, 留 "1f1b"
    # 中性值 (避免 memory_model dualpipe_v 激活减半误用到 pp=1 — 见 memory_model.py:401)。
    if pp > 1:
        sched = "dualpipe_v"
    else:
        sched = "1f1b"

    # AMP dtype: 优先用 model.paper_amp_dtype (DSV3-Paper="fp8" / V4-Pro-Paper="fp4" 等)，
    # 否则 fallback BF16。op_model._amp_to_op_dtype() 会做混合精度路由（主 GEMM
    # 用低精度，attention/norm/lm_head/router 仍 BF16）—— 这是真实 FP8 训练语义，
    # 之前 "全 op 都 FP8" 假设导致 MFU_bf16 给出 > 100% 的不物理数。
    amp = getattr(model, "paper_amp_dtype", None) or "bf16"

    # zero_stage selection
    optimizer = getattr(model, "optimizer", None) or "adamw"
    if zero_stage_override is not None:
        # 用户强制：HSDP 也按 override 后的 zero_stage 走 selection
        zero_stage = zero_stage_override
    else:
        # zero_stage 默认：BF16 needs zero-2 to fit DSV3 / Llama-70B on most clusters
        zero_stage = 2 if model.is_moe or model.num_layers >= 60 else 1
        # V4 + Muon override：Muon optimizer state ≈ 0，ZeRO 分 optim state 没意义；
        # 且 Muon 需要 full grad matrix → ZeRO-2 也 shard 不了 Muon params 的 grad。
        # paper §3.5 实际配置就是 ZeRO-1（仅 embed/lm_head/norm 的 AdamW optim 可 shard）
        if optimizer in ("muon", "muon_hybrid"):
            zero_stage = 1

    # HSDP (Hybrid Sharded DP)：仅 ZeRO-3 + dp ≥ 16 时启用。
    #
    # Hybrid 思路：intra-group 做 FSDP（AG/RS 整个 param/grad），cross-group
    # 只对 grad 做 AllReduce。等价于把 dp 划成 (dp/g) 个 FSDP 副本组，每组 g
    # 个 rank 分片持有 1/g 的 param/grad。
    #
    # 成本拆解（per-iter）：
    #   intra-group AG/RS bytes ≈ 3P × (g-1)/g  ≈ 3P  （ring 总传输，与 g 几乎无关）
    #   cross-group AR bytes    ≈ P × (groups-1)/groups = P × (dp/g - 1)/(dp/g)
    #   memory 副本数 = dp/g（g 越大副本越少）
    #
    # 最优 group_size：
    #   1. ≤ 最快非 intra_package tier 的 domain_size（让 intra-group 全程走最快网络）
    #   2. g | dp（HSDP validator 强约束）
    #   3. 在 (1)(2) 下取**最大值**——理由：
    #      • intra-group bytes 与 g 几乎独立（ring 总量 ≈ P）
    #      • cross-group AR 随 g 增大单调下降（O(P × g/dp)）
    #      • 副本浪费随 g 增大单调下降
    #     （旧版优先 2 的幂；但当 dp 含奇因子时 2-power 选择常 << cap，
    #      白白增加 cross-AR 成本。改用"cap 内最大 dp 因子"——若 dp 是 2^k
    #      它本身就是 2-power；若 dp 含 3 因子也能取更大 g。）
    #
    # 例：
    #   - H800/H100 (intra_node 400 GB/s, domain=8), attn_dp=1024: cap=8 → g=8
    #   - Atlas 950 (switch_64 400 GB/s, domain=64), attn_dp=1024: cap=64 → g=64
    #   - Atlas A3 (intra_superpod 192 GB/s, domain=384), attn_dp=576: cap=384 →
    #     找 ≤ 384 的最大 dp(576) 因子 → g=288（旧版本会给 g=64 浪费 4.5×
    #     不必要的 cross-AR）
    hsdp_group_size: int | None = None
    if zero_stage == 3 and dp >= 16:
        non_pkg_tiers = [t for t in cluster.tiers() if t.name != "intra_package"]
        if non_pkg_tiers:
            best_tier = max(non_pkg_tiers, key=lambda t: t.bandwidth)
            cap = min(best_tier.domain_size, dp)
            # cap 内取最大的 dp divisor
            candidate = 1
            for k in range(cap, 1, -1):
                if dp % k == 0:
                    candidate = k
                    break
            if candidate >= 2:
                hsdp_group_size = candidate

    # ── Per-component TP/EP defaults ──
    # MLA-MoE 模型的合理默认 (paper 启发)：
    #   - attn_tp=1：MLA 的 KV-LoRA 让 QKV proj 已小，TP 切得不偿失（avoid AR）
    #   - moe_tp=1：DSV3/Mixtral 都不在 expert 内部 TP（intra-expert TP=1）
    #   - moe_ep=ep_val：跟 EP 走
    #   - dense_ffn_tp=tp：dense layer 适合 TP（全模型 ffn_hidden_size 大）
    #   - moe_shared_tp=1：shared expert 跟 routed 一致
    # 普通 dense / GQA-MoE 模型：
    #   - attn_tp=tp：传统 TP
    #   - dense_ffn_tp=tp：传统 TP
    #   - moe (如有) tp=1, ep=ep_val
    if model.attn_type in ("mla", "mla_dsa", "csa_hca") and model.is_moe:
        attn_tp_val = 1
        moe_tp_val = 1
        moe_shared_tp_val = 1
        dense_ffn_tp_val = tp     # dense 层 (DSV3 前 3 层) 仍 TP
    elif model.is_moe:
        # GQA-MoE 风格 (Mixtral)：attention 走 TP，MoE expert 不切 intra-expert TP
        attn_tp_val = tp
        moe_tp_val = 1
        moe_shared_tp_val = 1
        dense_ffn_tp_val = tp
    else:
        # Dense 模型：所有 component 同质
        attn_tp_val = tp
        moe_tp_val = tp
        moe_shared_tp_val = tp
        dense_ffn_tp_val = tp
    moe_ep_val = ep_val if ep_val else 1

    # Recompute mode：MLA-MoE 用 sublayer (paper §3.5)，其它用 selective
    # （都是 FA-baseline，selective 在我们模型里 == none，sublayer 多省 40%）
    if model.attn_type in ("mla", "mla_dsa", "csa_hca") and model.is_moe:
        recompute_default = "sublayer"
    else:
        recompute_default = "selective"
    # offload 默认关；下面 OOM 兜底搜索时会按需启用。
    offload_activations_default = False

    # ─── MBS / num_microbatches 选择（user requested 2026-05）────────
    # 规则:
    #   - pp > 1：MBS=1 (1F1B 调度配 MBS=1 公平)，调 num_microbatches
    #   - pp == 1：num_microbatches=1，调 MBS ∈ {1, 2, 4, 8}
    # 同时受两个约束:
    #   (A) **真实 global tokens ≤ token_budget** (caller 传，默认 64M)
    #       tokens_per_iter = MBS × m × dp_data × GAS × seq_len
    #       其中 dp_data = dp / moe_ep（distinct DP 副本数，不算 EP 切分冗余）
    #   (B) **不 OOM**：构造完整 ParallelStrategy 后调 validate_strategy 确认
    max_seqs = max(1, token_budget // max(seq_len, 1))
    dp_data_val = max(1, dp // max(moe_ep_val, 1))

    def _build_strategy(mbs: int, m: int, recompute: str, offload: bool) -> ParallelStrategy:
        return ParallelStrategy(
            attn_dp=dp, tp=tp, pp=pp, ep=ep_val, sp=sp,
            offload_activations=offload,
            zero_stage=zero_stage,
            hsdp_group_size=hsdp_group_size,
            recompute=recompute,
            amp_dtype=amp,
            pp_schedule=sched,
            num_microbatches=m,
            seq_len=seq_len,
            micro_batch=mbs,
            attn_tp=attn_tp_val, moe_tp=moe_tp_val,
            moe_ep=moe_ep_val,
            moe_shared_tp=moe_shared_tp_val,
            dense_ffn_tp=dense_ffn_tp_val,
        )

    from llmperf.core.strategy_validator import validate_strategy as _validate

    # ── OOM 兜底搜索顺序（按代价从小到大）──
    # 先 default（selective 或 sublayer，取决 model 类型）+ no-offload。
    # 若 OOM，依次升级：
    #   (1) 砍 num_microbatches（最便宜，活动 mb 数变少）
    #   (2) recompute selective → sublayer（如 default=selective）
    #   (3) offload_activations True（CPU pinned mem swap，iter +5-15%，最贵）
    # 任何一档让 memory_status != oom 就停。
    # **W 修 (2026-05) + 用户重申 (2026-05-27)**: heuristic 策略**不考虑 full**
    # (避免 HFU +33% 让 perf 数字过悲观, 跟 `autopick_candidates.yaml`
    # memory_escalation.combinations 对齐)。 用户需要 full 时必须手动设
    # `recompute='full'` (走 cartesian sweep 路径) 而非走 heuristic 兜底。
    # 候选 = (recompute, offload) 阶梯, 不含 full
    OOM_ESCALATION_LADDER = [
        (recompute_default, False),
        ("sublayer", False) if recompute_default != "sublayer" else None,
        ("sublayer", True),
    ]
    OOM_ESCALATION_LADDER = [s for s in OOM_ESCALATION_LADDER if s is not None]

    def _try_at_step(mbs: int, m: int) -> tuple[str, bool, str]:
        """跑 OOM 升级阶梯，返回 (recompute, offload, memory_status)。
        若所有阶梯都 OOM，返回最激进的那个（sublayer+offload=True）—— 让下游 dashboard
        报"OOM 即使开 sublayer+offload"。 不试 full (W 修, 用户重申 2026-05-27:
        heuristic 不考虑 full)。"""
        last_status = "oom"
        for rc, off in OOM_ESCALATION_LADDER:
            try:
                vr = _validate(model, cluster, _build_strategy(mbs, m, rc, off))
                last_status = vr.memory_status
                if last_status != "oom":
                    return rc, off, last_status
            except Exception:
                last_status = "oom"
                continue
        # 全 OOM → 返回最激进档让 dashboard 显示真实数字
        last_rc, last_off = OOM_ESCALATION_LADDER[-1]
        return last_rc, last_off, last_status

    if pp > 1:
        # PP: MBS=1, 调 m。目标 4×pp，按 64M cap 收缩。
        micro_batch_final = 1
        n_mb_target = max(1, 4 * pp)
        n_mb_cap = max(1, max_seqs // dp_data_val)
        n_mb = min(n_mb_target, n_mb_cap)
        # OOM 兜底：先减 m，再升 recompute/offload
        while n_mb >= 1:
            rc, off, status = _try_at_step(1, n_mb)
            if status != "oom":
                recompute_default = rc
                offload_activations_default = off
                break
            if n_mb == 1:
                # 最小 mb 仍 OOM → 用阶梯最激进档（已在 _try_at_step 返回）
                recompute_default = rc
                offload_activations_default = off
                break
            n_mb = max(1, n_mb // 2)
    else:
        # pp=1: m=1, 调 MBS ∈ {512, 256, ..., 2, 1}。从大到小，第一个满足
        # token cap + memory safe 的胜出。
        # 大 MBS 候选（如 512）让小集群 / 小模型 (pp=1 场景) 能用满激活内存，
        # 拉高 effective batch（接近 paper 规模 4096+ sequences）。
        n_mb = 1
        micro_batch_final = 1  # 保守默认
        chosen = False
        for mbs_try in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
            if mbs_try * dp_data_val > max_seqs:
                continue
            rc, off, status = _try_at_step(mbs_try, 1)
            if status == "safe":
                micro_batch_final = mbs_try
                recompute_default = rc
                offload_activations_default = off
                chosen = True
                break
        if not chosen:
            # 没找到 safe 的 → 用 MBS=1 + 阶梯最激进档
            rc, off, _ = _try_at_step(1, 1)
            recompute_default = rc
            offload_activations_default = off

    return AutoStrategyResult(
        strategy=ParallelStrategy(
            attn_dp=dp,
            tp=tp,
            pp=pp,
            ep=ep_val,
            sp=sp,
            offload_activations=offload_activations_default,
            zero_stage=zero_stage,
            hsdp_group_size=hsdp_group_size,
            recompute=recompute_default,
            amp_dtype=amp,
            pp_schedule=sched,
            num_microbatches=n_mb,
            seq_len=seq_len,
            micro_batch=micro_batch_final,
            # Per-component (显式)
            attn_tp=attn_tp_val,
            moe_tp=moe_tp_val,
            moe_ep=moe_ep_val,
            moe_shared_tp=moe_shared_tp_val,
            dense_ffn_tp=dense_ffn_tp_val,
        ),
        rationale=(
            f"tp={tp} (cap={TP_CAP_DEFAULT}, kv_cap={_tp_cap(model)}); "
            f"pp={pp} (target=layers//4={model.num_layers//4}); "
            f"attn_dp={dp}; sp={sp}"
            + (f" (sp_target={seq_len//SP_SEQ_BASE} from seq/{SP_SEQ_BASE}, 启 SP 切 act mem)" if sp > 1 else "")
            + f"; zero={zero_stage}"
            + (
                f" + HSDP g={hsdp_group_size} "
                f"(FSDP intra-group / DDP cross-group, dp/g={dp//hsdp_group_size} groups)"
                if hsdp_group_size else
                (" (pure FSDP, dp<16 跳过 HSDP)" if zero_stage == 3 else "")
            )
            + f"; sched={sched}; microbatches={n_mb}"
            + f" | active_dies={dp*tp*pp*sp}/{total_dies}"
            + (
                f" (dp 截断到 ep={ep_val} 的倍数以保 expert 均衡)"
                if dp_truncated_for_ep else ""
            )
            + f" | components: attn_tp={attn_tp_val}"
            + (f" (replicated {tp//attn_tp_val}×)" if attn_tp_val < tp else "")
            + f", moe_tp={moe_tp_val}, moe_ep={moe_ep_val}"
            + (
                f" (expert/rank={model.num_routed_experts//moe_ep_val})"
                if model.is_moe and moe_ep_val >= 2 else ""
            )
            + f", dense_ffn_tp={dense_ffn_tp_val}"
        ),
    )


# ───────────────────────────── multi-dim sweep ─────────────────────────────


def _model_tp_cap(model: ModelConfig) -> int:
    """模型层面的 TP 上限：MLA / MLA-DSA 走 num_heads；CSA-HCA / GQA / MQA / MHA
    走 num_kv_heads（跟 strategy_validator 的实际 cap 口径一致）。"""
    if model.attn_type in ("mla", "mla_dsa"):
        return model.num_attention_heads
    return getattr(model, "num_kv_heads", None) or model.num_attention_heads


def _rebalance_to_pp1(
    strategy_dict: dict, micro_batch: int,
    *, model: ModelConfig | None = None,
    cluster: ClusterConfig | None = None,
    token_budget: int = 64 * 1024 * 1024,
) -> dict:
    """把 strategy 改成 pp=1，pp 释放的 ranks 转给 dp。

    dp-related 三联 (attn_dp / moe_dp) 同步放大；num_microbatches 设 1（pp=1
    时 1F1B 退化）；MBS 在 {512, ..., 1} 范围内搜最大 memory-safe 的（如果
    传了 model 和 cluster）。`token_budget` 控制 global tokens/iter 上限，默认 64M。
    """
    sd = dict(strategy_dict)
    if sd.get("pp", 1) <= 1:
        return sd
    old_pp = sd["pp"]
    sd["attn_dp"] = sd["attn_dp"] * old_pp
    sd["pp"] = 1
    moe_ep = max(sd.get("moe_ep") or 1, 1)
    sd["moe_dp"] = max(1, sd["attn_dp"] // moe_ep)
    sd["num_microbatches"] = 1
    sd["pp_schedule"] = "1f1b"
    g = sd.get("hsdp_group_size")
    if g is not None and sd["attn_dp"] % g != 0:
        sd["hsdp_group_size"] = None

    # MBS 搜索：尽可能放大 MBS 用满显存（受 token_budget + memory 双约束）
    sd["micro_batch"] = max(1, micro_batch)
    if model is not None and cluster is not None:
        # 延迟 import 避免循环依赖
        from llmperf.core.strategy_validator import validate_strategy
        seq_len = sd.get("seq_len", 4096)
        max_seqs = max(1, token_budget // max(seq_len, 1))
        dp_data = max(1, sd["attn_dp"] // max(sd.get("moe_ep") or 1, 1))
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
            except Exception:  # noqa: BLE001
                continue
    return sd


def _collect_sweep_candidates(
    model: ModelConfig, cluster: ClusterConfig, micro_batch: int,
    auto_dict: dict,
    pp_mode: str = "auto",
    zero_stage_override: int | None = None,
    token_budget: int = 64 * 1024 * 1024,
    tp_subset: list[int] | None = None,
    include_auto_base: bool = True,
) -> list[tuple[dict, str]]:
    """生成 multi-dim sweep 候选 (strategy_dict, tag)。

    各模式：
    - `auto`: auto_pick 原版 + pp=1 多维 sweep（zero × recompute × tp × offload）
    - `force_off`: 只跑 pp=1 多维 sweep
    - `force_on`: 只跑 auto_pick 原版

    **TP sweep 启发式**（G5+, user-requested 2026-05）：
        - 默认 `tp_subset = [1, 8]`（优先 TP=1，其次 TP=8；TP=4 永久 drop）
        - TP=2 不在默认 subset 里——auto_pick_best 两阶段：phase1 跑 {1, 8}，
          phase2 仅当 TP=8 best > TP=1 best 时追加 tp=2 sweep（节省 ~50%
          DSV3 候选数）
    `include_auto_base`: phase2 call 时设 False 避免重复加 auto base candidate。
    """
    auto_pp = auto_dict.get("pp", 1)
    candidates: list[tuple[dict, str]] = []

    if pp_mode == "force_on":
        if include_auto_base:
            candidates.append((auto_dict, f"pp={auto_pp} (force-on)"))
        return candidates

    if pp_mode == "auto" and include_auto_base:
        # 候选 A：auto_pick 原版
        candidates.append((auto_dict, f"pp={auto_pp} (auto)"))

    # force_off 或 auto：加 pp=1 多维 sweep
    if zero_stage_override is not None:
        # 锁死 zero：仅一个候选
        sd = _rebalance_to_pp1(
            auto_dict, micro_batch, model=model, cluster=cluster,
            token_budget=token_budget,
        )
        tag_suffix = "force-off" if pp_mode == "force_off" else "auto-best"
        candidates.append((sd, f"pp=1 ({tag_suffix})"))
        return candidates

    # zero auto + 多维：枚举 (tp × zero × recompute × offload)
    # TP 启发式（user-requested 2026-05）：默认只 sweep {1, 8}，TP=4 永久 drop，
    # TP=2 由 auto_pick_best 两阶段按需追加（仅当 TP=8 比 TP=1 更好时）。
    tp_cap = _model_tp_cap(model)
    if tp_subset is None:
        tp_subset = [1, 8]
    tp_set = [
        t for t in tp_subset
        if t <= tp_cap and model.num_attention_heads % t == 0
    ]
    if not tp_set:
        tp_set = [1]

    for tp in tp_set:
        for zero in (1, 2, 3):
            sd_base = auto_pick(
                model, cluster, zero_stage_override=zero,
                token_budget=token_budget,
            ).strategy.model_dump()
            sd_pp1 = _rebalance_to_pp1(
                sd_base, micro_batch, model=model, cluster=cluster,
                token_budget=token_budget,
            )
            # 改 tp（如果不同）
            if tp != sd_pp1["tp"]:
                old_tp = sd_pp1["tp"]
                if sd_pp1["attn_dp"] * old_tp % tp != 0:
                    continue
                sd_pp1["attn_dp"] = sd_pp1["attn_dp"] * old_tp // tp
                sd_pp1["tp"] = tp
                sd_pp1["attn_tp"] = tp
                sd_pp1["dense_ffn_tp"] = tp
                moe_ep = sd_pp1.get("moe_ep") or 1
                if moe_ep > sd_pp1["attn_dp"]:
                    moe_ep = sd_pp1["attn_dp"]
                while moe_ep >= 2 and sd_pp1["attn_dp"] % moe_ep != 0:
                    moe_ep -= 1
                sd_pp1["moe_ep"] = max(1, moe_ep)
                sd_pp1["moe_dp"] = sd_pp1["attn_dp"] // sd_pp1["moe_ep"]
                g = sd_pp1.get("hsdp_group_size")
                if g and sd_pp1["attn_dp"] % g != 0:
                    sd_pp1["hsdp_group_size"] = None

            # G5: 加 EP sweep（auto_pick 启发式单值，sweep top-K divisor 让 simulator
            # 选 MFU 最高的）。
            # 例：DSV3 × Atlas950: ep=128 比启发式 ep=256 高 0.2pp（实测）。
            # **当前 scope 只 sweep EP**（impact 最大且实测验证）：
            #   - HSDP_g sweep：实测启发式 max=64 已是最优（往小试 g=32 跌 14pp，
            #     往大试 g=128/256 跌 0.5pp）→ 不 sweep
            #   - SP sweep：seq=4k 时单值 sp=1，长 seq 才需要；本 PR 不扩
            # sweep size 增长 ~3x (vs 旧 ~73 候选 → 新 ~220)，dashboard 不超时
            base_dp = int(sd_pp1.get("attn_dp", 1) or 1)
            n_experts = getattr(model, "num_routed_experts", None) or 0
            # **温和剪枝 (2026-05)**: ep sweep 3 → 2 (auto + top-2-divisor)。
            # 实测 DSV3 / 950DT: ep=256 (auto) 比 ep=128 高 0.2pp; ep=64 比
            # ep=128 再低 0.1pp → 第 3 个 ep candidate 几乎从不赢 winner。
            ep_candidates = (
                _ep_sweep_candidates(base_dp, n_experts, max_count=2)
                if model.is_moe and n_experts >= 2 else [sd_pp1.get("moe_ep") or 1]
            )
            # HSDP_g / SP 仍走启发式（auto_pick 给的）
            hsdp_candidates = [sd_pp1.get("hsdp_group_size")]
            sp_candidates_for_iter = [sd_pp1.get("sp", 1) or 1]
            # **NMB sweep (2026-05 user requested)**: pp=1 时 _rebalance_to_pp1 写死
            # nmb=1, 但 MBS 受显存制约可能很小 → token_budget 没用满, autopick
            # 会 miss "MBS=1 + NMB=K 填满 budget" winner pattern。
            # **限制 (cost control)**: 仅 MBS sweep 落到 MBS=1 时才加 NMB > 1 候选;
            # 否则 (MBS 能扩大 → 已经利用 budget) 不加 NMB sweep。这避免对 Llama
            # 这种 non-memory-bound 模型不必要 sweep, 只对 DSV3 这种 MBS-fixed-1
            # 模型加 NMB sweep。
            # 候选: 默认 {1}; 仅 MBS=1 时 {1, nmb_fill} (capped at 8 避免 8x sim 时长)。
            mbs_cur = int(sd_pp1.get("micro_batch", 1) or 1)
            seq_len_cur = sd_pp1.get("seq_len", 4096)
            dp_data_cur = max(
                1, base_dp // max(sd_pp1.get("moe_ep") or 1, 1)
            )
            target_seqs = max(1, token_budget // max(seq_len_cur, 1))
            current_seqs_at_nmb1 = mbs_cur * dp_data_cur
            if mbs_cur == 1:
                # MBS bound by memory at 1 → NMB sweep makes sense
                # **cap at 4**: sim 时长跟 nmb 线性, nmb=4 已经 4x sim 时长,
                # 再大 (nmb=8/16) cost > benefit (autopick UX 体感)
                nmb_fill = max(
                    1, min(4, target_seqs // max(current_seqs_at_nmb1, 1))
                )
                nmb_candidates_iter = (
                    sorted({1, nmb_fill}) if nmb_fill > 1 else [1]
                )
            else:
                # MBS already grew → budget mostly filled, skip nmb sweep
                nmb_candidates_iter = [1]

            # **温和剪枝 (2026-05)**: drop "full" recompute (3→2). full 只在 OOM
            # 救活时有用, 否则 activation 全重算让 HFU 涨但 MFU 跌。selective /
            # sublayer 覆盖 99% winner case (DSV3/V4/Llama 实测都没 winner=full)。
            # OOM 时如果 selective/sublayer 都 fail, autopick 会 fallback 报错 —
            # 用户手动指定 recompute=full。
            for recompute in ("selective", "sublayer"):
                for offload in (False, True):
                    for ep_v in ep_candidates:
                        for hsdp_g in hsdp_candidates:
                            for sp_v in sp_candidates_for_iter:
                              for nmb_v in nmb_candidates_iter:
                                sd = dict(sd_pp1)
                                sd["recompute"] = recompute
                                sd["offload_activations"] = offload
                                sd["num_microbatches"] = nmb_v
                                # EP override：moe_ep + moe_dp 联动
                                if model.is_moe and ep_v != sd.get("moe_ep"):
                                    sd["ep"] = ep_v
                                    sd["moe_ep"] = ep_v
                                    sd["moe_dp"] = max(
                                        1, sd["attn_dp"] // max(ep_v, 1)
                                    )
                                # HSDP_g override
                                if zero == 3:
                                    sd["hsdp_group_size"] = hsdp_g
                                # SP override：sp + attn_dp 联动
                                # 注：base sd_pp1.sp 通常 = 1 (因 _rebalance_to_pp1
                                # 设 sp=1)。若 sweep 候选 > 1，需要从原 dp 里腾出 sp
                                # 维度。base_dp 已包含 pp 释放，是 sweep 起点。
                                if sp_v != sd.get("sp", 1):
                                    if base_dp % sp_v == 0:
                                        sd["sp"] = sp_v
                                        sd["attn_dp"] = base_dp // sp_v
                                        # moe_dp 跟着 attn_dp 调整
                                        ep_cur = sd.get("moe_ep") or 1
                                        sd["moe_dp"] = max(
                                            1, sd["attn_dp"] // max(ep_cur, 1)
                                        )
                                # tag
                                tag_parts = ["pp=1"]
                                if tp > 1:
                                    tag_parts.append(f"tp={tp}")
                                tag_parts.append(f"z={zero}")
                                tag_parts.append(f"rc={recompute[:3]}")
                                if ep_v != n_experts and ep_v >= 2:
                                    tag_parts.append(f"ep={ep_v}")
                                if hsdp_g is not None and zero == 3:
                                    tag_parts.append(f"g={hsdp_g}")
                                if sp_v > 1:
                                    tag_parts.append(f"sp={sp_v}")
                                if nmb_v > 1:
                                    tag_parts.append(f"nmb={nmb_v}")
                                if offload:
                                    tag_parts.append("off")
                                tag = " ".join(tag_parts)
                                if pp_mode == "auto":
                                    tag = f"auto-best {tag}"
                                candidates.append((sd, tag))

    return candidates


@dataclass
class BestStrategyResult:
    """`auto_pick_best` 的返回值。"""
    strategy: ParallelStrategy
    rationale: str                # 人类可读的 winner 配置摘要
    sim_result: object | None = None      # 仿真 result（SimulationResult）
    metrics: object | None = None         # MetricSummary
    candidates_summary: str = ""  # 所有候选的 top-N MFU 排名


def _finalize_autopick_result(
    auto: AutoStrategyResult,
    results: list,
) -> BestStrategyResult:
    """Common winner selection (legal > memory_safe > MFU > no_offload)."""
    def _rank(entry):
        sd, _tag, sim, m = entry
        if sim is None or m is None:
            return (0, 0, -1.0, 0)
        mfu = m.mfu
        offload_pref = 0 if sd.get("offload_activations") else 1
        return (1, 1, mfu, offload_pref)

    best = max(results, key=_rank) if results else None
    if best is None or best[2] is None:
        return BestStrategyResult(
            strategy=auto.strategy,
            rationale=(
                f"all candidates OOM/illegal; fallback to auto_pick: "
                f"{auto.rationale}"
            ),
            sim_result=None, metrics=None,
            candidates_summary=f"{len(results)} candidates all failed",
        )
    best_sd, best_tag, best_sim, best_m = best
    legal_sorted = sorted(
        [(t, m) for sd, t, s, m in results if s is not None and m is not None],
        key=lambda tm: -tm[1].mfu,
    )
    summary_parts = [
        f"{t} MFU={m.mfu*100:.2f}%" for t, m in legal_sorted[:3]
    ]
    n_oom = sum(1 for _, _, s, _ in results if s is None)
    summary = " | ".join(summary_parts)
    if n_oom:
        summary += f" | {n_oom}/{len(results)} OOM"
    return BestStrategyResult(
        strategy=ParallelStrategy(**{
            k: v for k, v in best_sd.items()
            if k in ParallelStrategy.model_fields
        }),
        rationale=f"{best_tag} ✓ (MFU={best_m.mfu*100:.2f}%)",
        sim_result=best_sim,
        metrics=best_m,
        candidates_summary=summary,
    )


def auto_pick_best(
    model: ModelConfig,
    cluster: ClusterConfig,
    *,
    seq_len: int = 4096,
    micro_batch: int = 1,
    pp_mode: Literal["auto", "force_on", "force_off"] = "auto",
    zero_stage_override: int | None = None,
    model_overrides: dict | None = None,
    token_budget: int = 64 * 1024 * 1024,    # default 64M tokens/iter
    # **Phase 1 (2026-05-29)**: 默认 v2_latest (v1 已移除, 传 "v1" 会让 resolve_version 报错)
    simulator_version: str = V2_LATEST,
    v2_enable_hbm_contention: bool = False,
    # **Phase F++ YAML 驱动 (2026-05)**: user_picks override YAML default。
    # key = dim name (pp/tp/zero/recompute/offload/ep/hsdp_g/sp/nmb), value =
    # list of values (空 list 或 None = 用 YAML default)。
    # 来自 dashboard widget 用户多选; CLI 用户也可显式传。
    user_picks: dict[str, list] | None = None,
    # 启发式 override (跟 user_picks 一起用): 用户 dashboard 上勾选 / 取消
    # recompute / offload 的 "启发式" checkbox 时透传过来。
    # True (default) = 走 YAML heuristic mode (OOM escalation)
    # False = 用 user_picks 或 YAML options 的 cartesian sweep, 不 escalate
    use_heuristic_recompute: bool = True,
    use_heuristic_offload: bool = True,
) -> BestStrategyResult:
    """Multi-dim sweep + 仿真，返回 (legal + memory-safe + MFU 最高) 的胜者策略。

    **Phase F++ YAML 驱动**: 候选维度由 `llmperf/configs/autopick_candidates.yaml`
    决定。autopick_best 跟 dashboard widget 共用同一个 source of truth。

    候选枚举 (默认 YAML config):
    - pp: ["auto_pick"]              → auto_pick 单值 (e.g. 8)
    - tp: [1]                         → 仅 tp=1 (drop {2, 8})
    - zero: [1, 2, 3]                → 全 sweep
    - recompute/offload: ["heuristic"] → OOM escalation (memory_escalation.combinations)
    - ep: ["auto_pick"]              → top divisor
    - sp: ["seq/4k"]                 → seq_len // 4096
    - hsdp_g: ["auto_pick"]          → auto heuristic
    - nmb: ["auto_pick"]              → auto_pick 给的值 (跟 token_budget 配合)

    Args:
        user_picks: dim → list of values 覆盖 YAML default。e.g.
            {"recompute": ["selective", "sublayer"], "ep": [128, 256]} 强制
            sweep 这些值。
        use_heuristic_recompute / use_heuristic_offload: dashboard checkbox 透传,
            False 时即使 YAML 标 heuristic, 也按 user_picks 或 YAML options sweep。

    选优排序：legal > memory_safe > MFU > 不开 offload。
    """
    # 延迟 import 避免循环依赖（cli.run → strategy_search → ...）
    from llmperf.cli.run import run_simulation
    from llmperf.configs.autopick_candidates import (
        AUTO_PICK_TOKEN, HEURISTIC_TOKEN,
        is_heuristic_dim, load_autopick_candidates,
        resolve_dim_candidates,
    )

    # 应用 model_overrides
    if model_overrides:
        model = model.model_copy(update=model_overrides)

    # 加载 YAML 配置
    yaml_cfg = load_autopick_candidates()
    user_picks = user_picks or {}

    # auto_pick 给基础策略 (作为 "auto_pick" token 的 backing value source)
    auto = auto_pick(
        model, cluster, seq_len=seq_len, micro_batch=micro_batch,
        zero_stage_override=zero_stage_override,
        token_budget=token_budget,
    )
    auto_dict = auto.strategy.model_dump()

    # 找到模型在 MODEL_REGISTRY 里的 name（让 run_simulation 走 cfg["model"]）
    from llmperf.configs.model_configs import MODEL_REGISTRY
    model_name = None
    for k, v in MODEL_REGISTRY.items():
        if v.name == model.name:
            model_name = k
            break
    if model_name is None:
        # 模型未在 registry —— 临时注册一个 key
        model_name = f"_anon_{model.name}"
        MODEL_REGISTRY[model_name] = model

    # 找 cluster name
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    cluster_name = None
    for k, v in CLUSTER_REGISTRY.items():
        if v is cluster:
            cluster_name = k
            break
    if cluster_name is None:
        cluster_name = f"_anon_{id(cluster)}"
        CLUSTER_REGISTRY[cluster_name] = cluster

    def _run_one(sd: dict, tag: str):
        cfg = {
            "model": model_name,
            "cluster": cluster_name,
            "strategy": sd,
            "model_overrides": model_overrides or {},
            "simulator_version": simulator_version,
            "v2_enable_hbm_contention": v2_enable_hbm_contention,
        }
        try:
            val, sim, m = run_simulation(cfg)
            return (sd, tag, sim, m)
        except SystemExit:
            return (sd, tag, None, None)

    # **Phase F++ YAML driven sweep (2026-05)**:
    # 1. Load YAML candidates (defaults)
    # 2. Apply user_picks overrides
    # 3. Resolve formulas (auto_pick → auto_dict value, seq/Nk → int, heuristic → sentinel)
    # 4. Outer cartesian: (pp, tp, zero, ep, sp, hsdp_g) — these are真 sweep dims
    # 5. Inner: recompute/offload — heuristic mode = escalation, sweep mode = cartesian
    # 6. NMB: sweep large-to-small + early-stop on MFU regression
    from llmperf.core.strategy_validator import validate_strategy

    results: list[tuple[dict, str, object | None, object | None]] = []

    # pp candidate 早算一次, 给 auto base 决定 + pp=1 sweep 共用。
    # **Bug fix**: YAML `pp: [1]` 意为"只跑 pp=1";不应该让 auto base
    # (auto.pp 可能 > 1, 如 H800 大集群 auto.pp=8)偷偷把 pp>1 的 candidate
    # 加进 sweep 结果 —— 否则用户限制失效(winner 仍可能是 pp=8)。
    pp_user = user_picks.get("pp") or []
    auto_pp = auto_dict.get("pp", 1)

    # 1. auto base (pp_mode != "force_off"),但若 user_picks["pp"] 给定且
    # 既不含 auto.pp 也不含 "auto_pick" token → 跳过(尊重 YAML/widget 的 pp 限制)。
    # 默认 pp_user=[] → 仍跑 auto base(向后兼容)。
    should_run_auto_base = (
        pp_mode != "force_off"
        and (not pp_user or auto_pp in pp_user or "auto_pick" in pp_user)
    )
    if should_run_auto_base:
        results.append(_run_one(auto_dict, f"pp={auto_pp} (auto)"))

    if pp_mode == "force_on":
        # 只跑 auto base, 不展开 pp=1 sweep
        return _finalize_autopick_result(auto, results)

    # 2. pp=1 sweep (with YAML candidates)
    # 注: pp=1 强制 attn_dp 吸收 pp 释放的 ranks (_rebalance_to_pp1)。
    # YAML pp 候选若含 "auto_pick" 且 auto.pp > 1 → 表示 "auto pp" 而非 "pp=1";
    # 已通过 auto base 跑过; pp=1 sweep 默认从这里展开。
    # 用户填 pp=[1, 2] 这种 sweep → 暂不支持 pp>1 多个 (需要 _rebalance_to_pp_k
    # 重新分配 attn_dp; 不在本阶段 scope)。仅 pp_user=[1] 走 sweep。
    if pp_user and 1 not in pp_user and "auto_pick" not in pp_user:
        # 用户只指定了 pp>1, 不跑 pp=1 sweep
        return _finalize_autopick_result(auto, results)

    # 拿 YAML 候选 (user_picks 覆盖)
    def _dim_cands(dim: str, auto_value: Any) -> list:
        cfg_dim = yaml_cfg.dim(dim)
        return resolve_dim_candidates(
            dim, cfg_dim,
            seq_len=seq_len,
            auto_pick_value=auto_value,
            user_picks=user_picks.get(dim),
        )

    # tp, zero, sp, nmb 是 outer 候选 (从 YAML / user_picks 取)
    tp_cands = _dim_cands("tp", auto_dict.get("tp", 1))
    zero_cands = (
        [zero_stage_override] if zero_stage_override
        else _dim_cands("zero", auto_dict.get("zero_stage", 1))
    )

    # recompute / offload: 看是否 heuristic mode
    rc_cfg = yaml_cfg.dim("recompute")
    off_cfg = yaml_cfg.dim("offload")
    # heuristic 由 (YAML 标 heuristic) AND (user 没显式填 recompute/offload picks) AND
    # (dashboard checkbox 没取消) 三者合判
    rc_user_picked = bool(user_picks.get("recompute"))
    off_user_picked = bool(user_picks.get("offload"))
    rc_heuristic = (
        is_heuristic_dim(rc_cfg) and not rc_user_picked and use_heuristic_recompute
    )
    off_heuristic = (
        is_heuristic_dim(off_cfg) and not off_user_picked and use_heuristic_offload
    )
    # 若 user 取消了 heuristic 或填了 picks, 用 cartesian sweep (YAML options 或 user_picks)
    rc_cands_sweep: list = (
        list(user_picks.get("recompute"))
        if rc_user_picked else
        ([v for v in rc_cfg.default if v != HEURISTIC_TOKEN] or ["selective"])
    )
    off_cands_sweep: list = (
        list(user_picks.get("offload"))
        if off_user_picked else
        ([v for v in off_cfg.default if v != HEURISTIC_TOKEN] or [False])
    )

    n_experts_total = getattr(model, "num_routed_experts", None) or 0

    for zero in zero_cands:
        if zero is None:
            continue
        # 拿 zero override 的 base strategy
        sd_base = auto_pick(
            model, cluster, zero_stage_override=int(zero),
            seq_len=seq_len, micro_batch=micro_batch,
            token_budget=token_budget,
        ).strategy.model_dump()
        sd_pp1 = _rebalance_to_pp1(
            sd_base, micro_batch, model=model, cluster=cluster,
            token_budget=token_budget,
        )
        base_dp = int(sd_pp1.get("attn_dp", 1) or 1)

        # ep 候选: YAML "auto_pick" 时用 _ep_sweep_candidates(top-2); 否则用 user_picks
        ep_user = user_picks.get("ep") or []
        if ep_user:
            ep_cands = ep_user
        elif model.is_moe and n_experts_total >= 2:
            ep_cands = _ep_sweep_candidates(base_dp, n_experts_total, max_count=2)
        else:
            ep_cands = [sd_pp1.get("moe_ep") or 1]

        # sp, hsdp_g, tp 候选(YAML resolved)
        sp_cands = _dim_cands("sp", sd_pp1.get("sp", 1))
        hsdp_g_cands = _dim_cands("hsdp_g", sd_pp1.get("hsdp_group_size"))

        for tp in tp_cands:
            if tp is None:
                continue
            for ep_v in ep_cands:
                for sp_v in sp_cands:
                    for hsdp_g in hsdp_g_cands:
                        # 构造 sd_outer (sp/hsdp_g/tp/ep override)
                        sd_outer = dict(sd_pp1)
                        # TP override (需调 attn_dp 联动)
                        if int(tp) != int(sd_outer.get("tp", 1)):
                            old_tp = int(sd_outer.get("tp", 1) or 1)
                            new_dp = sd_outer["attn_dp"] * old_tp // max(int(tp), 1)
                            if new_dp <= 0 or sd_outer["attn_dp"] * old_tp % int(tp) != 0:
                                continue  # tp 不整除 → skip
                            sd_outer["attn_dp"] = new_dp
                            sd_outer["tp"] = int(tp)
                            sd_outer["attn_tp"] = int(tp)
                            sd_outer["dense_ffn_tp"] = int(tp)
                            # 同步 ep 受 dp 约束
                            ep_v_eff = min(int(ep_v), new_dp) if ep_v else 1
                            while ep_v_eff >= 2 and new_dp % ep_v_eff != 0:
                                ep_v_eff -= 1
                            ep_v = max(1, ep_v_eff)
                        # EP override
                        if model.is_moe and int(ep_v) != int(sd_outer.get("moe_ep") or 0):
                            sd_outer["ep"] = int(ep_v)
                            sd_outer["moe_ep"] = int(ep_v)
                            sd_outer["moe_dp"] = max(
                                1, sd_outer["attn_dp"] // max(int(ep_v), 1)
                            )
                        # SP override
                        if int(sp_v) != int(sd_outer.get("sp", 1) or 1):
                            if base_dp % int(sp_v) == 0:
                                sd_outer["sp"] = int(sp_v)
                                # attn_dp 已经在 _rebalance_to_pp1 含 pp 释放; sp 减 attn_dp
                                sd_outer["attn_dp"] = base_dp // int(sp_v)
                                ep_cur = sd_outer.get("moe_ep") or 1
                                sd_outer["moe_dp"] = max(
                                    1, sd_outer["attn_dp"] // max(int(ep_cur), 1)
                                )
                        # HSDP_g override
                        if int(zero) == 3 and hsdp_g is not None:
                            sd_outer["hsdp_group_size"] = int(hsdp_g)

                        # 3. recompute × offload: heuristic 或 sweep
                        if rc_heuristic and off_heuristic:
                            # 走 memory_escalation: 找首个 memory-safe (rc, off)
                            rc_off_pairs: list[tuple[Any, bool]] = []
                            for combo in yaml_cfg.memory_escalation.combinations:
                                rc_off_pairs.append(
                                    (combo["recompute"], bool(combo["offload"]))
                                )
                        else:
                            # cartesian sweep (user-picked or YAML options)
                            rc_off_pairs = [
                                (rc, bool(off))
                                for rc in rc_cands_sweep
                                for off in off_cands_sweep
                            ]

                        for rc, offload in rc_off_pairs:
                            sd_rc = dict(sd_outer)
                            sd_rc["recompute"] = rc
                            sd_rc["offload_activations"] = offload
                            # heuristic mode: validate memory, 若 OOM 跳到下一 combo
                            if rc_heuristic and off_heuristic:
                                try:
                                    trial = ParallelStrategy(**{
                                        k: v for k, v in sd_rc.items()
                                        if k in ParallelStrategy.model_fields
                                    })
                                    vr = validate_strategy(model, cluster, trial)
                                    if not (vr.legal and vr.memory_status in ("safe", "swap")):
                                        continue
                                except Exception:  # noqa: BLE001
                                    continue

                            # 4. NMB 大→小 + early-stop
                            mbs_cur = int(sd_rc.get("micro_batch", 1) or 1)
                            seq_len_cur = sd_rc.get("seq_len", 4096)
                            dp_data_cur = max(
                                1, sd_rc["attn_dp"] // max(sd_rc.get("moe_ep") or 1, 1)
                            )
                            target_seqs = max(1, token_budget // max(seq_len_cur, 1))
                            current_seqs = mbs_cur * dp_data_cur
                            nmb_fill = max(
                                1, min(4, target_seqs // max(current_seqs, 1))
                            )
                            # YAML nmb 候选 (user_picks 或 "auto_pick"); auto_pick 时用 nmb_fill 大→小
                            nmb_user = user_picks.get("nmb") or []
                            if nmb_user:
                                nmb_list = [int(x) for x in nmb_user]
                            elif mbs_cur == 1 and nmb_fill > 1:
                                nmb_list = sorted(
                                    {nmb_fill, max(1, nmb_fill // 2), 1},
                                    reverse=True,
                                )
                            else:
                                nmb_list = [1]

                            prev_mfu = None
                            for nmb in nmb_list:
                                sd_nmb = dict(sd_rc)
                                sd_nmb["num_microbatches"] = int(nmb)
                                # tag 拼装
                                parts = ["auto-best", "pp=1", f"z={zero}"]
                                if int(tp) > 1:
                                    parts.append(f"tp={tp}")
                                if rc not in (None, "none", "off"):
                                    parts.append(f"rc={str(rc)[:3]}")
                                if int(ep_v) != n_experts_total and int(ep_v) >= 2:
                                    parts.append(f"ep={ep_v}")
                                if int(sp_v) > 1:
                                    parts.append(f"sp={sp_v}")
                                g = sd_nmb.get("hsdp_group_size")
                                if g is not None and int(zero) == 3:
                                    parts.append(f"g={g}")
                                if int(nmb) > 1:
                                    parts.append(f"nmb={nmb}")
                                if offload:
                                    parts.append("off")
                                tag = " ".join(parts)

                                entry = _run_one(sd_nmb, tag)
                                results.append(entry)

                                _sd, _t, _sim, m = entry
                                if m is None:
                                    continue
                                if (prev_mfu is not None
                                        and m.mfu < prev_mfu - 0.005):
                                    # 减小 nmb 让 MFU 跌 > 0.5pp → early-stop
                                    break
                                prev_mfu = m.mfu

    # Winner selection (legal > memory_safe > MFU > no_offload)
    return _finalize_autopick_result(auto, results)
