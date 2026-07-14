"""MFU / HFU / MBU + tokens/sec computation (doc/calibration/metrics.md §1).

For M0, MFU is computed against the cluster's aggregate peak in the
training dtype. We also report 6N-style MFU for cross-paper sanity check.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.sim_result import SimulationResult
from llmperf.models.memory_model import _count_dense_params


@dataclass
class MetricSummary:
    iter_time: float
    # ── MFU vs the *active training dtype* peak (FP8 when training in FP8) ──
    mfu: float                    # explicit op-by-op count, primary
    mfu_6N: float                 # 6 × P_active × tokens (cross-paper convention)
    hfu: float                    # MFU + recompute extra (HW utilization)
    # ── MFU normalized to BF16 peak (compare apples-to-apples to papers) ──
    # 实际 FP8 训练 ≠ "所有 op 跑 FP8"。op_model._amp_to_op_dtype() 把 amp_dtype
    # 翻译成 per-op 真实精度：只有主 GEMM 走 FP8，attention/norm/lm_head/router
    # 全部保留 BF16（DSV3 paper §3.3 明示）。所以 FP8 端到端加速比落在 1.4-1.6×，
    # `mfu_bf16` 在 FP8 模式下 ≈ 1.4-1.6 × bf16_mfu（≤ 100% 一般正常；某些
    # 极端 compute-bound 极小模型可能略 > 100%，但 DSV3/V4 规模不会）。
    # 论文 (DSV3 §4.4) 用 BF16-peak 口径报数，便于跨 dtype 比较。
    mfu_bf16: float               # explicit, BF16-peak denominator
    mfu_6N_bf16: float            # 6N, BF16-peak denominator (DeepSeek paper convention)
    # ── 算子推演 MFU（理论上界，验证 explicit MFU 是否合理）──
    # = Σ (op_busy_fraction_i × op_util_i)，所有 op_util ≤ 1.0
    # → 这个数本身 ≤ max(busy_fraction_sum, 1.0)。如果 explicit MFU
    # 比这个数还高，说明计数有 bug（多 stream 并发把 busy 累加超 1.0
    # 是常见原因）。busy_fraction_sum 也单独报出来。
    mfu_op_predicted: float       # Σ busy × util （理论可达 MFU）
    busy_fraction_sum: float      # 所有 op busy/iter 的累加（多 stream 并发会 > 1.0）
    # ── Other ──
    mbu: float
    tokens_per_sec: float                # cluster-wide
    tokens_per_sec_per_gpu: float        # per-GPU throughput (more comparable)
    samples_per_sec: float
    active_params: float = 0.0
    total_params: float = 0.0
    confidence: str = "medium"


def _peak_flops_per_gpu(cluster: ClusterConfig, dtype: str) -> float:
    spec = cluster.nodes[0].gpu_specs
    if dtype == "fp4" and spec.fp4_tflops is not None:
        return spec.fp4_tflops * 1e12
    if dtype == "fp8" and spec.fp8_tflops is not None:
        return spec.fp8_tflops * 1e12
    if dtype in ("bf16", "fp16"):
        return spec.fp16_tflops * 1e12
    if dtype == "fp32":
        return spec.fp32_tflops * 1e12
    return spec.fp16_tflops * 1e12


def compute_metrics(
    sim: SimulationResult,
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
) -> MetricSummary:
    # M3-A: GPUSpec is now per-die. For chiplet platforms (A3 has 2 dies/package)
    # we must multiply by total_dies, not total_gpus (= packages), or peak is
    # under-counted by `dies_per_package`x and MFU appears inflated.
    n_dies = cluster.total_dies
    peak_per_die = _peak_flops_per_gpu(cluster, strategy.amp_dtype)
    peak_aggregate = peak_per_die * n_dies
    n_gpus = n_dies   # name kept for legacy callers downstream

    iter_time = sim.iter_time
    # FLOPs reported per-event in compute_graph are per-rank (after component
    # TP shard). Summing timeline events covers all pp×m mb-stage pairs of
    # full_model_flops × m work per rank.
    # Cluster total = Σ_events (flops × rank_multiplier / replication)
    # 其中 replication = tile 内重复执行同一计算的 ranks 数（attn_tp=1 in tp=8
    # 让 attention 在 8 个 ranks 上重复），cluster_useful_flops 必须除以这个
    # 因子避免 over-count。同质场景 (component_tp == tp) → replication=1，公式
    # 退化为旧版 sim.total_useful_flops × rank_multiplier。
    #
    # **MFU 分子**：只算跑在 Tensor Core / FA 单元上的**矩阵乘**类算子
    # 的 useful FLOPs (gemm / lm_head / flash_attn / mla_attn)。排除：
    #   - vector ops (rmsnorm/swiglu/rope/add/mul/optimizer/moe_router/loss/
    #     moe_combine/embedding) — 跑在 CUDA core / Vector unit，memory-bound，
    #     flops 微乎其微但凑数让 MFU 看起来虚高
    #   - recompute 阶段 (flops_useful 已经被 _emit_recompute_extra 置 0)
    #
    # **HFU 分子**：cube-class useful + cube-class recompute hw flops（同集合）。
    # 不算 vector op flops，因为 peak 分母是 Tensor Core 峰值；vector op 跑在
    # CUDA core / Vector unit，吞吐天差地别，apples-to-oranges。
    # 这条口径同 DeepSeek V3 paper §4.4 / Megatron-LM 6N+recompute 公式。
    #
    # **关键**：以前 hardcoded {"gemm", "lm_head", "flash_attn", "mla_attn"}，跟
    # `compute_graph._stream_for` 的 cube stream 集合不一致（漏 `muon_optimizer`
    # 和 `moe_router`）。这俩 op 都跑 Cube（peak_flops 路由也是 cube path），
    # flops 该计但被排除 → V4-Pro Muon 配置 MFU 系统性低估 1-2pp。
    # 改成直接 import `is_cube_class`，single source of truth，未来加 cube op
    # 也不会再 drift。
    from llmperf.models.op_model import is_cube_class
    rank_multiplier = strategy.attn_dp * strategy.tp * max(strategy.sp, 1)
    cluster_useful_flops = 0.0
    cluster_hw_flops = 0.0
    for e in sim.timeline:
        if e.node_type != "compute":
            continue
        if not is_cube_class(e.op_class):
            continue  # vector ops 不算进 MFU/HFU（peak 是 Tensor Core 峰值）
        rep = max(1, int(e.extras.get("replication", 1)))
        cluster_hw_flops += e.flops_hw * rank_multiplier / rep
        cluster_useful_flops += e.flops_useful * rank_multiplier / rep

    mfu = cluster_useful_flops / (peak_aggregate * iter_time)
    hfu = cluster_hw_flops / (peak_aggregate * iter_time)

    # BF16-peak normalized MFU (cross-paper apples-to-apples convention).
    # When training in FP8, only main GEMMs use FP8 peak (per DSV3 §3.3)；
    # attention / norm / lm_head / router 仍在 BF16 peak。这是混合精度的实际语义，
    # 见 op_model._amp_to_op_dtype()。端到端加速比典型 1.4-1.6× over BF16，
    # 跟 NVIDIA Transformer Engine / DeepSeek block_mxfp8 / TorchTitan blog 实测一致。
    # Papers like DeepSeek V3 report MFU vs BF16 peak even when training is FP8.
    bf16_peak_per_gpu = _peak_flops_per_gpu(cluster, "bf16")
    bf16_peak_aggregate = bf16_peak_per_gpu * n_gpus
    mfu_bf16 = cluster_useful_flops / (bf16_peak_aggregate * iter_time)

    # MBU (per-die BW × n_dies)
    peak_bw = cluster.nodes[0].gpu_specs.memory_bandwidth * n_dies
    cluster_mem_bytes = sim.total_mem_bytes * rank_multiplier
    mbu = cluster_mem_bytes / (peak_bw * iter_time)

    # 6N MFU (active params for MoE)。
    # **Paper convention**: tokens = MBS × num_mb × dp_data × GAS × seq_len
    # 用 strategy.global_batch_size（paper 公式）而不是 strategy.global_batch
    # （legacy mb × num_mb × dp）。后者对 MoE+EP（moe_ep > 1）按 moe_ep 倍
    # 超估 tokens（DSV3 默认 moe_ep=256 → 256× 超估），让 6N MFU 在 real MFU
    # 60% 以上时就 clamp 到 100%，失去诊断意义。Paper 口径 = "训练实际消耗
    # 的 distinct token 数"，是论文常用 6N MFU 的标准定义。
    from llmperf.models.memory_model import _count_active_params

    active_params = _count_active_params(model)
    tokens_per_iter = strategy.global_batch_size * strategy.seq_len
    useful_6N = 6.0 * active_params * tokens_per_iter
    mfu_6N = useful_6N / (peak_aggregate * iter_time)
    mfu_6N_bf16 = useful_6N / (bf16_peak_aggregate * iter_time)

    # ── 算子推演 MFU （只算矩阵乘 cube + FA stream，排除 recompute） ──
    # MFU 分子定义里只有矩阵乘类算子（gemm / flash_attn / mla / lm_head）
    # 的**有效**计算。所以上界要排除：
    #   1. Vector 算子（rmsnorm / swiglu / embedding / optimizer / moe_router）
    #      — memory-bound，duration 由内存带宽决定，flops 微乎其微。用
    #      (dur × peak × util) 估算会高估几个数量级。
    #   2. recompute 阶段事件 — 重计算的算力消耗是"为省显存而重做 fwd"，
    #      flops_useful=0，不算进 MFU 分子；上界也要排除否则虚高。
    #
    # mfu_op_predicted = Σ (dur × util) / (pp × iter)
    #                    over events in cube+FA streams, excluding recompute
    matmul_streams = {"tensorcore", "flash_attn"}
    busy_weighted_util = 0.0
    busy_total_all = 0.0
    for entry in sim.timeline:
        if entry.node_type != "compute" or entry.stream == "other":
            continue
        dur = max(entry.end - entry.start, 0.0)
        if dur <= 0:
            continue
        # **Phase 1 (2026-05) 默认切 v2 DAG 后的一致性修**：v2 的 result.timeline 是
        # **压缩**的（单代表 stage × 单 mb，见 outer_schedule docstring）。发射时
        # `v2_outer_scale`(= pp×nmb；pp=1 时 = nmb) 把 per-event flops/mem **预放大**，
        # 所以上面 cluster_useful_flops 的 sum 能得集群总量；但 **duration 没被放大**
        # （它是物理单 op 时长）。若直接拿压缩 timeline 的 busy 时长 / (pp × iter)，会
        # 比 v1（全 pp×m timeline）少算 ~v2_outer_scale 倍 → mfu_op_predicted ≈ 0，
        # 让 "mfu ≤ op_predicted×1.05" 上界自检误报。这里给 busy 时长乘同一
        # v2_outer_scale，等价还原成 v1 全 stage×mb timeline 的总 busy 时长，使下面
        # `/pp` 归一与 v1 完全一致（v1 事件无此键 → default 1.0，行为不变）。
        scale = float(entry.extras.get("v2_outer_scale", 1.0))
        busy_total_all += dur * scale
        # 排除 recompute（虽然占 cube 时间但对 MFU 无贡献）
        if entry.phase == "recompute":
            continue
        if entry.stream not in matmul_streams:
            continue
        u = entry.extras.get("util", 0.0)
        busy_weighted_util += dur * scale * float(u)
    # timeline 里的事件覆盖整集群的 busy 时长（v1：全 pp 个 stage × m 个 mb 都在
    # timeline；v2：单代表 stage × 单 mb 但已乘 v2_outer_scale 等价还原）。真实硬件
    # 上每张卡只是一个 stage，所以单卡 busy = 总 busy 时长 / pp。
    pp = max(strategy.pp, 1)
    div = float(pp) * iter_time
    mfu_op_predicted = busy_weighted_util / max(div, 1e-12)
    # busy_fraction_sum 仍报全 stream 总繁忙比（含 vector / comm / recompute）
    # — 用于看多 stream 并发；> 1.0 表示 cube + FA + vector 同时在跑。
    busy_fraction_sum = busy_total_all / max(div, 1e-12)

    tokens_per_sec = tokens_per_iter / iter_time
    # tokens/gpu/s — divide by physical packages (n_packages = total_gpus),
    # so a chiplet platform reports per-package throughput (closer to user
    # expectation of "per card") rather than per-die.
    n_packages = cluster.total_gpus
    tokens_per_sec_per_gpu = tokens_per_sec / max(n_packages, 1)
    samples_per_sec = strategy.global_batch / iter_time

    total_params = _count_dense_params(model)

    # **OOO 修 (2026-05-28) 已 revert (掩耳盗铃) → PPP 修 (2026-05-29) 落地真因**:
    # OOO 之前加 `min(1.0, ...)` cap 防 MFU > 100% 显示, 但 cap 只是隐藏 root cause:
    # v2 simulator (dashboard 默认) 缺 straggler tax (v1 cli 默认有 ~8.87% iter_time
    # offset, design §1.5 千卡级修正)。 **PPP 已修**: `outer_schedule.simulate_v2_pipelined`
    # 现默认 apply `_apply_straggler_tax_v2` (= v1 同公式 0.03 + log10(n) × 0.015),
    # 让 v2 iter 跟 v1 收敛 (8192-GPU +8.87%)。 这里不 cap MFU — 让残余 >100% case
    # (其它建模偏差, e.g. 2-mb DAG 未做) 暴露真实 bug 而非藏在 100% 后面。
    # mfu_6N / mfu_6N_bf16 不 cap (6 × active × tokens approximation, 略超 1.0 合理)。

    return MetricSummary(
        iter_time=iter_time,
        mfu=mfu,
        mfu_6N=mfu_6N,
        hfu=hfu,
        mfu_bf16=mfu_bf16,
        mfu_6N_bf16=mfu_6N_bf16,
        mfu_op_predicted=mfu_op_predicted,
        busy_fraction_sum=busy_fraction_sum,
        mbu=mbu,
        tokens_per_sec=tokens_per_sec,
        tokens_per_sec_per_gpu=tokens_per_sec_per_gpu,
        samples_per_sec=samples_per_sec,
        active_params=float(active_params),
        total_params=float(total_params),
        confidence=sim.confidence,
    )


def per_stage_mfu(
    sim: SimulationResult,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
) -> dict[int, float]:
    """**Phase 6 (2026-05) per-stage MFU 诊断** (不改 headline 整-PP MFU)。

    只对真实多 stage timeline (opts.enable_pp_multistage, breakdown 带 pp_multistage)
    有意义 —— 按 timeline event 名里的 `/s{N}/` group cube useful flops, 每 stage
    返回 **per-die MFU** = 该 stage 单 die 在整 iter 内的 useful flops /
    (单 die peak × iter_time)。 看哪 stage 是瓶颈 / stage0(embed) / last(lm_head)
    不均衡。 非多 stage timeline (闭式单代表 stage) 返回 {} (per-stage 无意义)。

    注: event flops 已被 outer scaling (×nmb/W) 放大到「该 die 整 iter」量级, 故
    **不再 × rank_multiplier** (那是 cluster 跨 dp 求和用; per-die MFU 只看单 die)。
    """
    if not sim.breakdown.get("pp_multistage"):
        return {}
    import re as _re

    from llmperf.models.op_model import is_cube_class

    peak = _peak_flops_per_gpu(cluster, strategy.amp_dtype)
    it = sim.iter_time
    if peak <= 0 or it <= 0:
        return {}
    by_stage: dict[int, float] = {}
    for e in sim.timeline:
        if e.node_type != "compute" or not is_cube_class(e.op_class):
            continue
        m = _re.search(r"/s(\d+)/", e.name)
        s = int(m.group(1)) if m else 0
        rep = max(1, int(e.extras.get("replication", 1)))
        by_stage[s] = by_stage.get(s, 0.0) + e.flops_useful / rep
    return {s: f / (peak * it) for s, f in sorted(by_stage.items())}
