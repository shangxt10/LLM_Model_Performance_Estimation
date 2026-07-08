"""Parallel-strategy data class.

Mirrors doc/modeling/parallel_strategy.md §1 schema. M0 only exercises the
`dp/tp` fields plus precision; PP/EP/SP/CP/recompute fields exist but
are validated to be defaults so the simulator can stay simple.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator

PPSchedule = Literal[
    "gpipe", "1f1b", "interleaved_1f1b", "zb1p", "zb2p",
    "dualpipe",
    # **V 修 (2026-05)**: DualPipe-V Cut-in-half (DeepSeek DualPipe repo).
    # V-shape derived from DualPipe via "cut-in-half" procedure。 paper Table 1:
    # - activation memory ↓ ~50% (单 stage activation vs dualpipe 2 stage)
    # - bubble 略大 ~16% on pp=8 (公式 (pp-1)/2 vs dualpipe pp/2-1)
    # - PP p2p comm 加倍 (cut-in-half 让单 rank 跟 2 个 neighbor 通信)
    # EP=1 时进一步退化为 ZB-V (留 Phase F++)
    "dualpipe_v",
]
RecomputeMode = Literal["none", "selective", "sublayer", "full", "fine_grained", "auto"]
# "auto" (Phase 5b, 2026-05) — 最优选择性重计算: 按 (省 activation_bytes /
# 加 recompute_flops) 比值挑「省较多显存又少浪费重算时间」的 op 重算。 op-class
# 粒度的 sweet spot = 重算所有**便宜重算 + 高 activation** 的 vector/逐元素 op
# (rmsnorm/swiglu/rope/residual_add), 但**不**重算昂贵的 gemm / FA (matmul flops
# 大, 且 FA 不物化 s² 重算无收益)。 介于 sublayer 与 full 之间: 比 sublayer 多省
# rope/residual activation (近零额外算力), 又避开 full 的 gemm/FA 重算开销。
# "sublayer" — DSV3 paper §3.5 风格：在 selective 之上额外 recompute
# RMSNorm + pre-MoE Linear + MoE Gating，比 selective 多省 ~40% 激活但比
# full 少一些计算开销。介于 selective 和 full 之间，paper 实测用这个。
AmpDtype = Literal["fp4", "fp8", "bf16", "fp16", "fp32"]
# fp4 模式: DSV4 hybrid (arxiv 2603.02731) — routed expert FFN GEMMs FP4，
# 其他 GEMM (MLA / attention / dense FFN) FP8，attention / norm / lm_head BF16。
# fp8 模式: DSV3 paper §3.3 — 主 GEMM FP8，attention / norm / lm_head / router BF16。
# 见 op_model._amp_to_op_dtype() 的 routing 策略。
ZeroStage = Literal[0, 1, 2, 3]


class ParallelStrategy(BaseModel):
    # ── 集群拓扑（跟 cluster.total_dies 直接挂钩，不变）──
    # **命名**：`attn_dp` = 一个 pp stage 内 attention 的 rank 数（之前叫 `dp`）。
    # 每个 attn rank 持一份 attention 数据（attn_tp=1 时；attn_tp > 1 则在 attn_tp
    # 内复制）。`moe_dp = attn_dp / moe_ep` = MoE 数据组数（moe_ep 个 attn rank
    # 聚成一组共享数据、不同 expert）。详见 doc/modeling/parallel_strategy.md。
    attn_dp: int = 1               # 一个 pp stage 内 attention DP rank 数
    tp: int = 1                    # ranks per (attn_dp,pp,sp) tile，全局 TP
    pp: int = 1
    # **sp** = 序列并行度（独立维度；旧名 `cp`）。sp ranks 持相同 sample 但各
    # 自只算 1/sp 的 seq 切片（ring-attention 风格），activation memory 按 sp 分摊。
    # 2026-05 统一命名 cp → sp：DeepSpeed / FSDP / Ulysses 业界主流叫 SP，
    # Megatron CP 是同一概念的别名。旧 YAML 用 `cp:` 仍可读（validation_alias）。
    sp: int = Field(default=1, validation_alias=AliasChoices("sp", "cp"))
    ep: int | None = None          # 旧字段，向后兼容 yaml；运行时 = moe_ep

    # ── Per-component TP（显式字段，model_validator 自动从 global tp 填）──
    # 用 0 作 "inherit" sentinel：避免 None / int union 让所有读取处都判断；
    # 经过 _resolve_component_tp 之后所有字段都是正整数，consumer 无歧义。
    # 用户也可以显式写 attn_tp=0 表示"跟随 global tp"。
    attn_tp: int = 0               # 0 → tp;   attention QKV/O TP 切 num_heads
    moe_tp: int = 0                # 0 → tp;   intra-expert TP（DSV3=1, Mixtral=8）
    moe_ep: int = 0                # 0 → ep or 1; routed expert EP
    moe_shared_tp: int = 0         # 0 → moe_tp; shared expert TP
    dense_ffn_tp: int = 0          # 0 → tp;   dense (非 MoE) FFN TP

    # MoE-side DP（derived from attn_dp / moe_ep）
    # 例 DSV3 paper：attn_dp=128, moe_ep=64 → moe_dp=2。Attention 跨 128 个 rank
    # 各算各的数据；MoE expert 在 2 组 EP=64 之间复制。
    # 0 = inherit：默认自动从 attn_dp + moe_ep 派生。
    moe_dp: int = 0                # 0 → attn_dp // moe_ep

    pp_schedule: PPSchedule = "1f1b"
    num_chunks: int = 1
    zero_stage: ZeroStage = 0
    recompute: RecomputeMode = "none"
    amp_dtype: AmpDtype = "bf16"

    # Hybrid Sharded Data Parallel (HSDP, PyTorch FSDP HYBRID_SHARD)：
    # 在 dp 维度切两层 — group 内 (size=hsdp_group_size) FSDP；group 间
    # (num_replicas = dp / hsdp_group_size) DDP。仅当 zero_stage=3 时有意义。
    # None = 非 HSDP 模式（纯 FSDP 跨全 dp）。
    hsdp_group_size: int | None = None

    # Activation offload (DeepSpeed / FSDP CPUOffload activations)：
    # forward 每层 activation copy 到 CPU pinned memory，backward 时 prefetch 回。
    # GPU activation 显存压到 ~2 layer prefetch buffer（不是 ALL layers 累加）。
    # 适合显存极紧场景（大模型 + pp=1 + 长 seq）。代价：iter ~5-15% 慢
    # （PCIe transfer 部分跟 compute overlap，但首/末层有 expose）。
    offload_activations: bool = False

    # **HHHH-4 修 (2026-05-29)**: ZeRO-3 bwd AG prefetch 时机。
    # PyTorch FSDP `BackwardPrefetch` enum:
    # - "BACKWARD_PRE" (默认, PyTorch 推荐): layer N bwd_first compute fire 时
    #   已 AG layer N-1 weight, 让 layer N-1 bwd 无 expose。 in-flight = 2 layer
    #   PARAM_FULL 同时持 (内存峰高)
    # - "BACKWARD_POST": 等 layer N+1 完全 bwd 完才 AG layer N。 in-flight =
    #   1 layer PARAM_FULL (内存峰低), 但 bwd 慢 (无 prefetch overlap)
    # - None / "NONE": 不 prefetch (跟 BACKWARD_POST 行为类似, 极慢)
    # 现 simulator BBB-P2 cap=2 已隐式实现 PRE 行为, HHHH-4 加显式 strategy field
    # 让用户可切 POST (用 memory-time trade)。
    backward_prefetch: str = "BACKWARD_PRE"

    # Vocabulary parallel: split LM head along vocab dim
    vocab_parallel: bool | None = None  # None = auto

    # ── Domino EP (2026-05): MoE expert parallel a2a-compute pipeline ──
    # 把 MoE EP 的 dispatch_a2a / expert_matmul / combine_a2a 通过 token 细粒度
    # 切分做 PP-like 流水, 让 compute hide a2a。业界对应 ByteDance Comet
    # (ICLR'25, hide 86.5%) / EPS-MoE / Megatron 1F1B-A2A-Overlap。
    # 真实 simulator 建模: domino_ep=True 时 compute_graph.py 把 EP 节点拆成
    # N=domino_chunks 个 chunk node (dispatch[i] → expert[i] → combine[i]),
    # chunk 间靠 stream-mutex 自然涌现 pipeline (chunk[i+1].dispatch 跟
    # chunk[i].expert 因 NIC vs cube 不同 stream 自然并发)。
    # MoE-only, dense 模型忽略 (moe_ep<=1 时无 a2a 可优化)。
    domino_ep: bool = True             # 默认开 (反映 SOTA: Comet/DSV3 部署)
    domino_chunks: int = 4             # 默认 N=4 (Comet 推荐, hide 0.71-0.76)

    micro_batch: int = 1
    num_microbatches: int = 1
    seq_len: int = 4096
    # 梯度累加步数（外循环）。GBS = MBS × num_mb × DP_data × GAS。
    # 默认 1，paper 通常用 num_microbatches 控制 batch size，GAS 单独时罕见。
    grad_accum_steps: int = 1

    @property
    def total_dies(self) -> int:
        return self.attn_dp * self.tp * self.pp * self.sp

    # Backward-compat: 老代码 `strategy.cp` 仍工作（read-only alias）。
    # 写入仍要用 `strategy.sp = ...`，2026-Q3 后可移除此属性。
    @property
    def cp(self) -> int:
        return self.sp

    @property
    def attn_mbs(self) -> int:
        """Attention-side micro batch size: 每个 attn rank 看到的 sequence 数。
        每个 attn rank 持有自己的 distinct 数据，等价于用户设的 `micro_batch`。"""
        return self.micro_batch

    @property
    def moe_mbs(self) -> int:
        """MoE-side micro batch size: 一个 EP group（moe_ep 个 attn rank）
        通过 a2a 把各自的 distinct 数据 combine 后整组看到的总 sequence 数。

        物理：每个 attn rank 处理自己的 attn_mbs sequences (distinct data)。
        进入 MoE 时，moe_ep ranks 通过 a2a 把 tokens 路由到 expert 持有者，
        所以一个 EP group 整体处理 `moe_ep × attn_mbs` distinct sequences。

        moe_ep 是模型并行（experts 切分），但 group 内 ranks 的输入数据
        本就是 distinct 的 —— a2a 不是为共享数据而是为把 tokens 送到
        对应 expert。

        例：DSV3 MBS=1, moe_ep=256 → moe_mbs = 256（每 EP group 处理 256
        条 distinct sequences）。
        """
        return self.micro_batch * max(self.moe_ep, 1)

    @property
    def gbs(self) -> int:
        """Global Batch Size：cluster 一个 optim step 内 distinct sequence 数。

        **唯一公式（attn / moe 两侧一致）**:
            GBS = attn_mbs × num_mb × attn_dp × GAS
                = moe_mbs × num_mb × moe_dp × GAS
                = MBS × num_mb × attn_dp × GAS
        因为 `moe_mbs × moe_dp = (MBS × moe_ep) × (attn_dp / moe_ep) = MBS × attn_dp`，
        两边 moe_ep cancel。

        例：DSV3 MBS=1, m=32, attn_dp=1024 → GBS=32768 distinct sequences/iter。
        """
        return (
            self.micro_batch
            * self.num_microbatches
            * self.attn_dp
            * self.grad_accum_steps
        )

    @property
    def global_batch(self) -> int:
        """**Legacy alias** for `gbs`。新代码用 `gbs`。"""
        return self.gbs

    @property
    def global_batch_size(self) -> int:
        """**Legacy alias** for `gbs` (paper convention)。新代码用 `gbs`。"""
        return self.gbs

    @property
    def attn_replication_factor(self) -> int:
        """Tile 内复制 attention 的份数 = tp / attn_tp.

        例: tp=8, attn_tp=1 → 8 个 ranks 各自独立计算完整 attention.
        cluster_useful_flops 计算时要除以这个因子避免 over-count。
        """
        return max(1, self.tp // max(self.attn_tp, 1))

    @property
    def moe_shared_replication_factor(self) -> int:
        return max(1, self.tp // max(self.moe_shared_tp, 1))

    @property
    def dense_ffn_replication_factor(self) -> int:
        return max(1, self.tp // max(self.dense_ffn_tp, 1))

    @model_validator(mode="after")
    def _resolve_component_tp(self) -> ParallelStrategy:
        """0 = 'inherit'：自动用 global tp / ep / attn_dp 填。after 这步所有
        *_tp / *_dp 字段都是正整数，consumer 不再判 0/None。"""
        if self.attn_tp == 0:
            self.attn_tp = self.tp
        if self.moe_tp == 0:
            self.moe_tp = self.tp
        if self.moe_ep == 0:
            self.moe_ep = self.ep if self.ep else 1
        if self.moe_shared_tp == 0:
            self.moe_shared_tp = self.moe_tp
        if self.dense_ffn_tp == 0:
            self.dense_ffn_tp = self.tp
        # MoE-side DP（attention 跨整 tile，MoE 跨 EP 之外的份数）
        if self.moe_dp == 0:
            self.moe_dp = self.attn_dp // max(self.moe_ep, 1)
        return self

    @model_validator(mode="after")
    def _check(self) -> ParallelStrategy:
        if self.ep is not None:
            assert self.attn_dp % self.ep == 0, "ep must divide attn_dp"
        assert self.attn_dp >= 1 and self.tp >= 1 and self.pp >= 1 and self.cp >= 1
        # ── per-component 校验 ──
        # 整除 global tp（component TP 必须是 tile 的因子，Tile 内 ranks
        # 复制因子 = tp / component_tp，必须是整数）
        assert self.attn_tp >= 1 and self.tp % self.attn_tp == 0, (
            f"attn_tp={self.attn_tp} must divide tp={self.tp}"
        )
        assert self.moe_tp >= 1 and self.tp % self.moe_tp == 0, (
            f"moe_tp={self.moe_tp} must divide tp={self.tp}"
        )
        assert self.moe_shared_tp >= 1 and self.tp % self.moe_shared_tp == 0, (
            f"moe_shared_tp={self.moe_shared_tp} must divide tp={self.tp}"
        )
        assert self.dense_ffn_tp >= 1 and self.tp % self.dense_ffn_tp == 0, (
            f"dense_ffn_tp={self.dense_ffn_tp} must divide tp={self.tp}"
        )
        assert self.moe_ep >= 1 and self.attn_dp % self.moe_ep == 0, (
            f"moe_ep={self.moe_ep} must divide attn_dp={self.attn_dp}"
        )
        # moe_ep × moe_tp 不能超过 attn_dp × tp 这个 rank space
        assert self.moe_ep * self.moe_tp <= self.attn_dp * self.tp, (
            f"moe_ep×moe_tp = {self.moe_ep * self.moe_tp} exceeds attn_dp×tp "
            f"= {self.attn_dp * self.tp}"
        )
        # MoE-side DP 一致性：moe_dp × moe_ep == attn_dp（恒等关系）
        assert self.moe_dp >= 1
        assert self.moe_dp * self.moe_ep == self.attn_dp, (
            f"moe_dp({self.moe_dp}) × moe_ep({self.moe_ep}) "
            f"= {self.moe_dp * self.moe_ep} must equal "
            f"attn_dp({self.attn_dp})"
        )
        if self.hsdp_group_size is not None:
            assert self.zero_stage == 3, (
                f"HSDP only meaningful with ZeRO-3 (got zero_stage={self.zero_stage})"
            )
            assert self.hsdp_group_size >= 1
            assert self.attn_dp % self.hsdp_group_size == 0, (
                f"attn_dp={self.attn_dp} must be divisible by hsdp_group_size={self.hsdp_group_size}"
            )
        # Domino EP: chunks 范围 [1, 32], 1 等价 off, 2+ 才真拆。Comet 实测 4-8
        # 最优;>16 per-chunk GEMM tile 不饱和反而拖累。
        assert 1 <= self.domino_chunks <= 32, (
            f"domino_chunks={self.domino_chunks} must be in [1, 32]"
        )
        return self
