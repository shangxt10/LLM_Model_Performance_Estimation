"""DAG-based simulator v2 — rank placement 贪心算法。

输入：`ParallelStrategy`（attn_dp / tp / pp / ep / sp + per-component TP）+ `ClusterConfig`
输出：`RankPlacement` —— rank_id → die_id 映射 + dim → ranks 反查

**贪心策略**（design plan §6）：
1. dim_priority = `[(attn_tp, FASTEST), (moe_ep, FASTEST_THAT_FITS), (sp, FASTEST),
                    (attn_dp, OUTERMOST), (pp, AUTO_BY_NRANKS)]`
2. 按 tier 从小到大列出所有 dies；每个 dim 优先填入"能容纳该 dim group 大小的最小 tier"内
3. 连续填充：dim_priority 靠前的 dim 占连续 die 段，让 collective 物理上不跨 tier

**修掉的 placement bug**（design `comm_placement.md` G3 + plan §6）：
- HSDP xgroup AR 128 leader 跨 8 SuperPoD：rank_set 反推 tier = inter_superpod，
  hier_switch_64 candidate 自动 disable
- PP P2P pp=8 on 950DT_8192 相邻 stage 跨 SuperPoD：rank_set 反推 tier = inter_superpod
  而非 switch_64（v1 当前误判为 switch_64）
- 跨 SuperPoD EP A2A：同理

详见 doc/仿真原理.md §7（comm placement 部分）。
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import ClusterConfig, TopologyTier
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.dag_types import RankPlacement


def assign_placement(
    strategy: ParallelStrategy,
    cluster: ClusterConfig,
) -> RankPlacement:
    """主入口：给 (strategy, cluster) 算 rank → die 映射。

    返回的 `RankPlacement` 通过 `attach_resolver(placement, cluster)` 注入
    `resolve_collective_tiers` 实现（避免 RankPlacement dataclass 自带 cluster 引用循环）。

    **Active ranks per PP stage**：`attn_dp × tp × sp`（参见 doc/notice.md §2）。
    总 active = `× pp`。当 strategy.active_dies < cluster.total_dies 时（截断对齐
    EP/TP 等），未使用 die 不分配，但 rank_to_die 仍保 die_id 排在前面（die_0 ..
    die_{active-1}）。
    """
    pp = max(strategy.pp, 1)
    sp = max(strategy.sp, 1)
    attn_dp = max(strategy.attn_dp, 1)
    tp = max(strategy.tp, 1)
    moe_ep = max(strategy.moe_ep, 1) if hasattr(strategy, "moe_ep") else 1

    # 总 active rank 数 = attn_dp × tp × pp × sp
    active_ranks = attn_dp * tp * pp * sp
    total_dies = cluster.total_dies
    assert active_ranks <= total_dies, (
        f"strategy active_ranks={active_ranks} exceeds cluster total_dies={total_dies}"
    )

    # **贪心填充**：dim 内部 rank_id 跨 tp/sp/ep/dp/pp 5 维笛卡尔积。约定 stride 顺序
    # (从内到外，stride 1 在最内侧)：tp → sp → ep（实际 ep 跟 dp 共享 attn_dp 维度，
    # 见 moe_dp × moe_ep == attn_dp invariant，doc/notice.md §1） → attn_dp → pp。
    # 即 rank_id = pp_idx × (sp × attn_dp × tp) + attn_dp_idx × (sp × tp) + sp_idx × tp + tp_idx。
    # 这样 tp group 内 rank 连续（id 0..tp-1）→ 自动落在最快 tier domain 内。

    rank_to_dims: dict[int, dict[str, int]] = {}
    rank_to_die: dict[int, int] = {}
    dim_groups: dict[tuple[str, int], list[int]] = {}

    def _add_dim_member(dim: str, group_idx: int, rank: int) -> None:
        dim_groups.setdefault((dim, group_idx), []).append(rank)

    for pp_idx in range(pp):
        for dp_idx in range(attn_dp):
            for sp_idx in range(sp):
                for tp_idx in range(tp):
                    rank = (
                        pp_idx * (sp * attn_dp * tp)
                        + dp_idx * (sp * tp)
                        + sp_idx * tp
                        + tp_idx
                    )
                    # die_id：identity 映射（rank 0 → die 0, rank 1 → die 1, ...）
                    # 未来可加 swap optimization；当前 rank/die 同号即可
                    die_id = rank
                    # EP group：moe_ep 个连续 dp_idx 组成 1 个 EP group
                    # 例 attn_dp=128, moe_ep=64 → EP group_0 = dp_idx 0..63, group_1 = 64..127
                    ep_idx = dp_idx % moe_ep
                    ep_group = dp_idx // moe_ep   # 第几个 EP group

                    dims = {
                        "pp": pp_idx,
                        "dp": dp_idx,
                        "tp": tp_idx,
                        "sp": sp_idx,
                        "ep": ep_idx,            # EP 子 rank（哪个 expert slot）
                        "ep_group": ep_group,    # EP 复制 group 索引
                    }
                    rank_to_dims[rank] = dims
                    rank_to_die[rank] = die_id
                    # 反查表：dim → 同 group 的所有 rank
                    _add_dim_member("pp", pp_idx, rank)
                    _add_dim_member("dp", dp_idx, rank)
                    _add_dim_member("tp", tp_idx, rank)
                    _add_dim_member("sp", sp_idx, rank)
                    _add_dim_member("ep", ep_idx, rank)
                    _add_dim_member("ep_group", ep_group, rank)

    dim_to_ranks: dict[tuple[str, int], frozenset[int]] = {
        k: frozenset(v) for k, v in dim_groups.items()
    }

    placement = RankPlacement(
        rank_to_dims=rank_to_dims,
        rank_to_die=rank_to_die,
        dim_to_ranks=dim_to_ranks,
    )
    attach_resolver(placement, cluster)
    return placement


def attach_resolver(placement: RankPlacement, cluster: ClusterConfig) -> None:
    """给 RankPlacement 实例注入 `resolve_collective_tiers` 实现。

    避免 RankPlacement dataclass 持有 cluster 引用（dataclass + cluster 引用会让
    序列化复杂）。caller 拿到 placement 后调一次 attach 即可使用。

    实现：根据 rank_set 中 die 在 cluster.tiers() 的覆盖度，找最小能容纳所有 die
    的 tier；如果 rank_set 跨多个最外层 domain（即 ranks 在最外 tier 内不连续），
    标 disable_hier=True（让 comm_model 跳过 hier 候选，物理可达性问题）。
    """
    tiers = [t for t in cluster.tiers() if t.name != "intra_package"]

    def _resolve(rank_set: frozenset[int]) -> tuple[str, bool]:
        if not rank_set:
            return tiers[-1].name, False
        # 把 rank 映射到 die（这里就是 rank_to_die identity，但保留 indirection）
        dies = {placement.rank_to_die[r] for r in rank_set}
        die_max = max(dies)
        die_min = min(dies)
        n_unique = len(dies)

        # Step 1：找最小能容纳所有 dies 的 tier T（容纳 = 全部 dies 在 T 的同一个
        # domain block 内，且数量 ≤ domain_size）
        selected_tier: TopologyTier | None = None
        for tier in tiers:
            ds = tier.domain_size
            if die_min // ds == die_max // ds and n_unique <= ds:
                selected_tier = tier
                break
        if selected_tier is None:
            # 兜底：dies 超出最外层 domain 也不可能，这里 fallback outermost
            selected_tier = tiers[-1]

        # Step 2：检查 rank_set 在比 T 更内层的 tier 上是否 **散落多个 domain**。
        # 关键场景：HSDP xgroup AR 128 leader 在 outermost (inter_superpod_8192)
        # 内但散落 8 个 superpod_1024 domain，每 superpod 只有 16 个 leader →
        # hier_inner 算法假设 inner 子组内有 inner_tier.domain_size 个连续 rank
        # 物理不可达 → 必须 disable_hier。
        # 判断逻辑：存在某个更内层 tier T_inner，rank_set 在 T_inner 上跨 ≥ 2 个
        # block，且每 block 内 rank 数 < T_inner.domain_size（不连续填充）
        selected_idx = tiers.index(selected_tier)
        disable_hier = False
        for inner_tier in tiers[:selected_idx]:
            inner_ds = inner_tier.domain_size
            # 算每个 inner_tier domain block 上 rank_set 含多少 rank
            block_counts: dict[int, int] = {}
            for d in dies:
                blk = d // inner_ds
                block_counts[blk] = block_counts.get(blk, 0) + 1
            # 跨 ≥ 2 个 inner block 且任一 block 内不饱满（< inner_ds）
            # → hier_<inner_tier> 算法物理不可达
            if len(block_counts) >= 2 and any(
                cnt < inner_ds for cnt in block_counts.values()
            ):
                disable_hier = True
                break
        return selected_tier.name, disable_hier

    # monkey-patch 实例方法（保持 RankPlacement dataclass 不带 cluster 引用）
    placement.resolve_collective_tiers = _resolve   # type: ignore[method-assign]


def get_collective_rank_set(
    placement: RankPlacement,
    dim: str,
    group_idx: int,
) -> frozenset[int]:
    """给定 dim + group_idx，返回该 group 的所有 rank（参与该 collective 的 die）。

    例：placement of DSV3 paper (attn_dp=128, ep=64) → ("ep_group", 0) 给出
    EP group 0 内的 64 个 rank（这就是 EP A2A 的 rank_set）。
    HSDP xgroup AR 的 rank_set = HSDP leader ranks，调用方自己构造（不是单 dim group）。
    """
    return placement.dim_to_ranks.get((dim, group_idx), frozenset())


def get_hsdp_leader_rank_set(
    placement: RankPlacement,
    hsdp_group_size: int,
    attn_dp: int,
) -> frozenset[int]:
    """构造 HSDP cross-group AR 的 leader rank_set。

    HSDP 把 attn_dp 个 attn rank 分成 `num_replicas = attn_dp / hsdp_group_size`
    个 replica group。每 group 1 个 leader（按惯例 group 内 rank 0），xgroup AR
    在 num_replicas 个 leader 之间跑。

    **B3 修正 (Phase F++)**：之前直接 `i * hsdp_group_size` 把 attn_dp 维度 index
    当 rank id 用, 在 tp=1 sp=1 pp=1 时碰巧对 (rank = attn_dp_idx), 但 tp>1 或
    sp>1 时错位 ((rank = attn_dp_idx × sp × tp))。修法: 用 placement.rank_to_dims
    反查 (pp=0, dp=i*hsdp_group_size, sp=0, tp=0) 对应的物理 rank, 兼容任意 tp/sp。
    """
    num_replicas = attn_dp // hsdp_group_size
    leaders: set[int] = set()
    for i in range(num_replicas):
        leader_dp_idx = i * hsdp_group_size
        # 反查: 在 (pp=0, dp=leader_dp_idx, sp=0, tp=0) 的 rank
        for rank, dims in placement.rank_to_dims.items():
            if (dims.get("pp", 0) == 0
                    and dims.get("dp", 0) == leader_dp_idx
                    and dims.get("sp", 0) == 0
                    and dims.get("tp", 0) == 0):
                leaders.add(rank)
                break
    return frozenset(leaders)


def get_hsdp_intra_group_rank_set(
    placement: RankPlacement,
    hsdp_group_size: int,
    group_idx: int = 0,
) -> frozenset[int]:
    """构造 HSDP intra-group AG/RS 的 rank_set (一个 HSDP group 内的所有 rank)。

    HSDP 把 attn_dp 切成 N = attn_dp / hsdp_group_size 个 replica group, 每 group
    内有 hsdp_group_size 个 rank。**ZeRO-3 AG/RS 是 intra-group** (一组内
    reconstruct/shard params), 跟 cross-group AR (用 get_hsdp_leader_rank_set)
    区分开。

    返回第 `group_idx` 个 group 的所有 rank (rank-symmetric 视角, 默认 group_idx=0
    作为代表 group, 物理时长等价跟 group_idx > 0 一样)。

    **关键**: 这些 rank 必须是物理连续的 (placement 贪心填充时保证), 让 v2 的
    placement.resolve_collective_tiers(rank_set) 反推 → 选最快的 intra-tier
    (e.g. switch_64 / intra-package), 而不是 cross-group 的 inter_superpod
    (50 GB/s ring 慢链)。

    Phase F++ 后 bug-fix: 之前 v2 把 ZeRO-3 AG (dim="hsdp") 误用
    get_hsdp_leader_rank_set 返回 128 leader (跨 superpod) → AG duration 高估
    7×, 现在用 intra-group 修正。
    """
    base = group_idx * hsdp_group_size
    ranks: set[int] = set()
    for dp_idx in range(base, base + hsdp_group_size):
        # 反查 (pp=0, dp=dp_idx, sp=0, tp=0) — 一个 HSDP group 内固定 tp/sp/pp,
        # 只 dp 变。tp > 1 / sp > 1 时同 dp 多 rank, 这里只取 tp=0/sp=0 作代表
        # (intra-group AG 实际跨 dp 维度, 不跨 tp/sp)。
        for rank, dims in placement.rank_to_dims.items():
            if (dims.get("pp", 0) == 0
                    and dims.get("dp", 0) == dp_idx
                    and dims.get("sp", 0) == 0
                    and dims.get("tp", 0) == 0):
                ranks.add(rank)
                break
    return frozenset(ranks)


def get_pp_p2p_rank_set(
    placement: RankPlacement,
    stage_a: int,
    stage_b: int,
    dp_idx: int = 0,
    tp_idx: int = 0,
    sp_idx: int = 0,
) -> frozenset[int]:
    """构造 PP P2P 通信的 rank_set（相邻 stage 的对应 rank 对）。

    给 (stage_a, stage_b) 跟 (dp_idx, tp_idx, sp_idx) 选 1 对 rank（典型 N=2）。
    这对 rank 在 v1 简单按 n_ranks=2 选 fastest tier；v2 通过 placement 反推
    stage_a 跟 stage_b 的 rank 在物理上跨多少 tier，正确选 inter_superpod 等。
    """
    # 反查：(pp=stage_a, dp=dp_idx, tp=tp_idx, sp=sp_idx) → rank
    # rank 公式同 assign_placement 内的 stride
    # rank = pp_idx × (sp × attn_dp × tp) + dp_idx × (sp × tp) + sp_idx × tp + tp_idx
    # attn_dp 跟 sp/tp 在 placement 里隐含；通过 rank_to_dims 反查方便些
    pair: list[int] = []
    for rank, dims in placement.rank_to_dims.items():
        if (dims["pp"] in (stage_a, stage_b)
                and dims["dp"] == dp_idx
                and dims["tp"] == tp_idx
                and dims["sp"] == sp_idx):
            pair.append(rank)
            if len(pair) == 2:
                break
    return frozenset(pair)


__all__ = [
    "assign_placement",
    "attach_resolver",
    "get_collective_rank_set",
    "get_hsdp_leader_rank_set",
    "get_pp_p2p_rank_set",
]
