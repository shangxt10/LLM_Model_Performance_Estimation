"""Phase A mandatory go/no-go perf gate（plan §7 Q3 + §8 Phase A）。

简化 stub：人造 1000 节点 DAG + 20 active node 跑 1000 次 per-slice fair share
分配，目标 **< 1s/sim**（i.e. avg < 1ms per slice）。

如果失败 → 启动 plan §9 #9 mitigation 三档兜底之前不能进 Phase B：
  1. numpy vectorize（active × resource 矩阵）
  2. numba JIT
  3. 短 op (< 1us) batch 合并
  4. 最坏 fallback：关掉 HBM contention 退化 v1 独占模型

本 stub 不依赖 simulator_dag.py（Phase B 才有），用最小 Python 实现 fair share
跑 benchmark；测算法本身的 raw speed。

性能 budget 估算（plan §7）：
  DSV3 ~3000 nodes + 2-mb 窗 = 6000 events
  per event slice 内 active node ~10-30
  fair share over 4 共享资源 → 6000 × 30 × 4 = 720k 内层算
  Python 1μs/算 → 720ms/sim，超 200ms 目标 3.6× 但可接受到 1s
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import pytest


# ─────────────────────── 简化 fair share 实现 ───────────────────────


@dataclass
class _StubActive:
    """模拟 simulator 主循环中一个 active node 的 demand state。"""
    node_id: str
    remaining: dict[str, float]   # resource_name → remaining_work (bytes / flops)
    original: dict[str, float]    # 初始 demand


def _max_min_fair_share(
    active: list[_StubActive], peak: dict[str, float],
) -> dict[str, dict[str, float]]:
    """简化 max-min fair share：每个资源 R，share[node][R] = peak[R] / N_active_using_R。

    跟 simulator_dag.py (Phase B) 真实实现接口对齐：返回
    `share[node_id][resource_name] = bandwidth_allocated`。
    """
    share: dict[str, dict[str, float]] = {
        a.node_id: {} for a in active
    }
    for r, cap in peak.items():
        users = [a for a in active if a.remaining.get(r, 0) > 0]
        if not users:
            continue
        per = cap / len(users)
        for u in users:
            share[u.node_id][r] = per
    return share


def _demand_proportional_share(
    active: list[_StubActive], peak: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Demand-proportional fair share：share[node][R] = peak[R] × demand[node] / Σ demand。

    Phase F 切默认（plan §2b "简化版用 demand-proportional 更接近真实 NIC/HBM 仲裁"）。
    第一版只调一次，比 max-min 多 1 次 Σ。
    """
    share: dict[str, dict[str, float]] = {
        a.node_id: {} for a in active
    }
    for r, cap in peak.items():
        users = [(a, a.remaining[r]) for a in active if a.remaining.get(r, 0) > 0]
        if not users:
            continue
        total = sum(d for _, d in users)
        if total <= 0:
            continue
        for u, d in users:
            share[u.node_id][r] = cap * d / total
    return share


# ─────────────────────── benchmark ───────────────────────


def _gen_active_set(n: int, rng: random.Random) -> list[_StubActive]:
    """人造 n 个 active node，每个随机用 1-4 个共享资源。"""
    all_res = ["hbm", "pcie", "nic", "tier"]
    out: list[_StubActive] = []
    for i in range(n):
        n_res = rng.randint(1, 4)
        used = rng.sample(all_res, n_res)
        original = {r: rng.uniform(1e6, 1e10) for r in used}
        out.append(_StubActive(
            node_id=f"node_{i}",
            remaining=dict(original),
            original=original,
        ))
    return out


_PEAK = {
    "hbm": 4e12,    # 4 TB/s
    "pcie": 64e9,
    "nic": 50e9,
    "tier": 50e9,
}


@pytest.mark.parametrize("variant", ["max_min", "demand_prop"])
def test_fair_share_perf_gate(variant: str):
    """**Mandatory gate**：1000 次 fair share over 20 active node < 1s/sim。

    跑 1000 次 = 模拟一个 1000-event-slice 的 sim 运行；每次 fair share
    over 20 active node × 4 resource = 80 inner ops。
    Total ops = 1000 × 80 = 80k。Python overhead 1μs/op → 80ms 量级。
    我们留 12× margin 到 1s budget，宽容 GIL / list copy 等开销。
    """
    rng = random.Random(42)
    active = _gen_active_set(20, rng)
    fn = _max_min_fair_share if variant == "max_min" else _demand_proportional_share

    N = 1000
    t0 = time.perf_counter()
    for _ in range(N):
        _ = fn(active, _PEAK)
    elapsed = time.perf_counter() - t0

    avg_ms = elapsed / N * 1000
    print(f"\n[{variant}] {N} iters × 20 active × 4 res = {elapsed*1000:.1f} ms total, "
          f"avg {avg_ms:.3f} ms/slice")

    # gate 阈值：< 1s for 1000 iters（plan §7 mandatory）
    assert elapsed < 1.0, (
        f"[{variant}] fair share 太慢 ({elapsed:.2f}s)，触发 plan §9 #9 mitigation 阶梯："
        "(1) numpy vectorize → (2) numba JIT → (3) batch 短 op → (4) HBM contention off"
    )


def test_fair_share_perf_dsv3_scale():
    """Stress test：DSV3 规模（6000 events × 30 active），完整 simulator 估算。

    实际 simulator 不会跑 6000 次 fair share（每次 event 才切 slice），但作为
    最坏 case 上限：6000 × 30 active × 4 resource = 720k inner ops，
    应该 < 1.5s（plan §9 #9 估算 720ms ~ 1.5s 范围）。
    """
    rng = random.Random(7)
    active = _gen_active_set(30, rng)

    N = 6000
    t0 = time.perf_counter()
    for _ in range(N):
        _ = _max_min_fair_share(active, _PEAK)
    elapsed = time.perf_counter() - t0
    print(f"\n[stress] {N} slices × 30 active × 4 res = {elapsed*1000:.0f} ms")

    # 1.5s 上限：> 这数值就需要立即 mitigation
    assert elapsed < 1.5, (
        f"DSV3 规模 fair share 超 1.5s ({elapsed:.2f}s)，必须先做 numpy/numba 优化"
        " 才能进 Phase B"
    )


def test_correctness_max_min():
    """sanity：max-min share 总分配 ≤ peak（保 capacity 约束）。"""
    rng = random.Random(0)
    active = _gen_active_set(10, rng)
    share = _max_min_fair_share(active, _PEAK)
    for r, cap in _PEAK.items():
        total = sum(s.get(r, 0) for s in share.values())
        assert total <= cap + 1e-6, f"max-min over-allocated {r}: {total} > {cap}"


def test_correctness_demand_prop():
    """sanity：demand-proportional share 总分配 ≈ peak（用满）。"""
    rng = random.Random(0)
    active = _gen_active_set(10, rng)
    share = _demand_proportional_share(active, _PEAK)
    for r, cap in _PEAK.items():
        users_share = [s.get(r, 0) for s in share.values() if s.get(r, 0) > 0]
        if not users_share:
            continue
        total = sum(users_share)
        # 用满 cap（fair share 把全部 cap 分掉）
        assert abs(total - cap) < 1e-6, f"demand-prop sum {total} ≠ peak {cap} for {r}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
