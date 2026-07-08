"""保证 explicit MFU 不会超过算子推演 MFU 的物理上界。

mfu_op_predicted = Σ (op_busy_fraction × op_util)，其中所有 op_util ≤ 1.0。
所以这个值是真实 MFU 的理论上界（assuming 单 stream 串行）。如果
explicit MFU 比这个值高，说明 simulator 在 useful FLOPs / iter_time
计算上有 bug（例如 timeline 缩放扭曲了 duration 但没缩 flops）。

5% 容差：浮点 / 多 stream 微弱并发可以带来一点误差。

**注意**：用 -BF16 variant（不是 -Paper），让 mfu_bf16 跟 op_predicted 在同一
peak normalize 空间下比较。Paper variant 跑 FP8 mixed-precision 时 mfu_bf16
可以接近 1.4-1.6×（因为 FP8 cube peak 是 BF16 peak 的 2×），而 op_predicted
是 dtype-agnostic 的 util 加权——两者不在同一 normalize 空间，不应直接比。
"""

from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation

_CASES = [
    # (model, cluster, schedule)。用 -BF16 variant 确保 mfu_bf16 跟 op_predicted
    # 在相同 peak 空间下比较。
    ("DeepSeekV3-BF16", "Ascend_950DT_8192", "dualpipe"),
    ("DeepSeekV3-BF16", "Ascend_950DT_8192", "1f1b"),
    ("DeepSeekV3-BF16", "NV_H800_IB_2048", "dualpipe"),
    ("DeepSeekV3-BF16", "Ascend_A3_8064", "dualpipe"),
]


@pytest.mark.parametrize("model_name, cluster_name, sched", _CASES)
def test_mfu_le_op_predicted(model_name: str, cluster_name: str, sched: str) -> None:
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick

    m = MODEL_REGISTRY[model_name]
    c = CLUSTER_REGISTRY[cluster_name]
    auto = auto_pick(m, c)
    strategy = auto.strategy.model_copy(update={"pp_schedule": sched})
    cfg = {
        "model": model_name,
        "cluster": cluster_name,
        "strategy": strategy.model_dump(),
    }
    _, _, metrics = run_simulation(cfg)
    upper_bound = metrics.mfu_op_predicted * 1.05
    assert metrics.mfu_bf16 <= upper_bound, (
        f"{model_name}/{cluster_name}/{sched}: "
        f"mfu={metrics.mfu_bf16*100:.2f}% > op_predicted×1.05="
        f"{upper_bound*100:.2f}%, busy_sum={metrics.busy_fraction_sum:.2f}"
    )
