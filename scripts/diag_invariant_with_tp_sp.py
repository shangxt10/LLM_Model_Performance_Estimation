"""验证 `moe_dp × moe_ep == attn_dp` 这个 invariant 在 tp/sp 存在时
**到底是字段层面还是物理层面**。

物理 active ranks per PP stage = attn_dp × tp × sp
物理 expert 副本数 = active_per_stage / (moe_ep × moe_tp)

如果 attn_tp ≠ moe_tp 或 sp > 1，moe_dp 字段（= attn_dp/moe_ep）跟物理副本数
就不一样了。下面枚举几个典型 case 把数字打出来。
"""
from __future__ import annotations


def show(label: str, attn_dp: int, tp: int, sp: int, moe_ep: int,
         attn_tp: int, moe_tp: int) -> None:
    moe_dp_field = attn_dp // moe_ep    # 字段定义
    active_per_stage = attn_dp * tp * sp
    expert_replication_phys = active_per_stage // (moe_ep * moe_tp)
    invariant_field = moe_dp_field * moe_ep == attn_dp
    invariant_phys = expert_replication_phys * moe_ep * moe_tp == active_per_stage
    print(f"\n── {label}")
    print(f"   inputs: attn_dp={attn_dp} tp={tp} sp={sp} "
          f"moe_ep={moe_ep} attn_tp={attn_tp} moe_tp={moe_tp}")
    print(f"   active_per_stage         = attn_dp × tp × sp = {active_per_stage}")
    print(f"   moe_dp (field) = attn_dp/moe_ep = {moe_dp_field}")
    print(f"   expert_replication (phys) = active / (moe_ep × moe_tp) = "
          f"{expert_replication_phys}")
    print(f"   field invariant: moe_dp × moe_ep == attn_dp → {invariant_field}")
    print(f"   moe_dp(field) == expert_replication(phys) ? "
          f"{moe_dp_field == expert_replication_phys}")


print("=" * 78)
print("Case A: 纯 attn_dp + ep (tp=1, sp=1, attn_tp=moe_tp=1) —— DSV3 paper 典型")
print("=" * 78)
show("DSV3 paper", attn_dp=128, tp=1, sp=1, moe_ep=64,
     attn_tp=1, moe_tp=1)
show("我们的 autopick", attn_dp=8192, tp=1, sp=1, moe_ep=256,
     attn_tp=1, moe_tp=1)

print()
print("=" * 78)
print("Case B: tp > 1 但 attn_tp == moe_tp (Llama70B 风格 dense TP)")
print("=" * 78)
show("attn_tp=moe_tp=tp", attn_dp=16, tp=8, sp=1, moe_ep=4,
     attn_tp=8, moe_tp=8)

print()
print("=" * 78)
print("Case C: tp > 1 且 attn_tp ≠ moe_tp (Mixtral 风格 attn TP=8, expert TP=1)")
print("=" * 78)
show("attn_tp=tp, moe_tp=1", attn_dp=16, tp=8, sp=1, moe_ep=4,
     attn_tp=8, moe_tp=1)

print()
print("=" * 78)
print("Case D: sp > 1 (长 seq 训练，SP 切 seq 维)")
print("=" * 78)
show("sp=4 长 seq", attn_dp=32, tp=1, sp=4, moe_ep=16,
     attn_tp=1, moe_tp=1)

print()
print("=" * 78)
print("Case E: tp + sp 同开 (DSV3 长 seq 训练假想配置)")
print("=" * 78)
show("tp=4 sp=2", attn_dp=64, tp=4, sp=2, moe_ep=32,
     attn_tp=1, moe_tp=1)

print()
print("=" * 78)
print("结论：")
print("=" * 78)
print("""
1. 字段层面 invariant (moe_dp == attn_dp/moe_ep) 永远成立——这是定义。
   ParallelStrategy._check assert 检查的就是这个，不是物理。

2. 物理 expert 副本数 = (attn_dp × tp × sp) / (moe_ep × moe_tp)
   只在 tp=sp=1 且 attn_tp=moe_tp 时等于 moe_dp 字段。

3. Case C/D/E 显示：tp/sp 存在 + attn_tp ≠ moe_tp 时，moe_dp 字段跟
   物理副本数 **数量级都不一样**——文档/代码任何把 moe_dp 当成"物理 expert
   副本数"的地方都需要复核。

4. ZeRO + EP 切分的物理推导也必须用 `expert_replication_phys` 不是
   `moe_dp` 字段；前面 doc/notice.md §1 "expert / attn_dp" 的物理推导
   只在 Case A (tp=sp=1, attn_tp=moe_tp) 下严格成立。
""")
