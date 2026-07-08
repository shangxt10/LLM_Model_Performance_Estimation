"""诊断 DSV3-BF16 / 950DT autopick 下 optimizer step 的精度 + emit 详情。

输出：
  1. model.optimizer 字段（adamw / muon / muon_hybrid）
  2. _emit_optimizer_step 调用时 local_params + 所选 path
  3. emit 出来的 optimizer/grad_clip events 列表 + 精度 dtype + 时间
  4. 跟 ZeRO 分片后期望的 local_params 对比
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best
from llmperf.models.memory_model import _count_params

model = MODEL_REGISTRY["DeepSeekV3-BF16"]
cluster = CLUSTER_REGISTRY["Atlas_950DT_8192"]
res = auto_pick_best(model, cluster, seq_len=4096, micro_batch=1)
s = res.strategy
sim = res.sim_result

print(f"model.optimizer       = {model.optimizer}")
print(f"strategy.zero_stage   = {s.zero_stage}")
print(f"strategy.attn_dp×tp   = {s.attn_dp}×{s.tp} = {s.attn_dp * s.tp}")
print(f"strategy.amp_dtype    = {s.amp_dtype}")

from llmperf.models.memory_model import _count_params_expert
total_p = _count_params(model)
expert_p = _count_params_expert(model)
non_expert_p = total_p - expert_p
print(f"total_params          = {total_p/1e9:.2f} B")
print(f"  expert_p            = {expert_p/1e9:.2f} B "
      f"({expert_p/total_p*100:.1f}%)")
print(f"  non_expert_p        = {non_expert_p/1e9:.2f} B")

ep = s.moe_ep or s.ep or 1
if s.zero_stage == 0:
    local_p_simple = total_p / s.tp
else:
    local_p_simple = total_p / (s.attn_dp * s.tp)
print(f"\nlocal_p (按 total/attn_dp，最直观 ZeRO-3 公式)         = "
      f"{local_p_simple/1e6:.2f} M")

# 当前 compute_graph._build_mla_moe_graph 在 ep>1 时实际用的：
local_p_actual = (
    non_expert_p / (s.attn_dp * s.tp)
    + expert_p / (s.attn_dp * s.tp * ep)
)
print(f"local_p (当前代码：expert 又除一次 ep={ep})            = "
      f"{local_p_actual/1e6:.2f} M")

# 物理正确的（EP 不跟 ZeRO 正交）：
local_p_correct = (
    non_expert_p / (s.attn_dp * s.tp)
    + expert_p / s.attn_dp  # expert 在 EP group 内 ZeRO 切，跨 ep 不重复切
)
print(f"local_p (物理：expert/attn_dp，EP 是 attn_dp 的子分组) = "
      f"{local_p_correct/1e6:.2f} M")

local_p = local_p_actual

# expected adamw per-die timing
print()
print("Expected AdamW (fp32) on 1 die：")
flops = 12 * local_p
mem_r = 14 * local_p
mem_w = 12 * local_p
peak_fp32 = cluster.nodes[0].gpu_specs.fp32_tflops * 1e12
peak_bw = cluster.nodes[0].gpu_specs.memory_bandwidth
util = 0.75
t_flops = flops / peak_fp32
t_mem = max(mem_r, mem_w) / peak_bw
dur_exp = max(t_flops, t_mem) / util
print(f"  flops={flops/1e9:.2f} GFLOPS, t_flops={t_flops*1e6:.1f} us "
      f"(peak FP32={peak_fp32/1e12:.0f} TFLOPS)")
print(f"  mem_r={mem_r/1e9:.2f} GB, mem_w={mem_w/1e9:.2f} GB, "
      f"t_mem={t_mem*1e6:.1f} us (peak BW={peak_bw/1e12:.1f} TB/s)")
print(f"  expected duration ≈ {dur_exp*1e6:.1f} us @ util {util}")

# ─── timeline 中的 optimizer / grad_clip events ───
print()
print("Timeline events (phase='optim')：")
opt_events = [e for e in sim.timeline if e.phase == "optim"]
print(f"  total optim events = {len(opt_events)}")
for e in opt_events[:30]:
    dt = (e.end - e.start) * 1e6
    print(f"    {e.op_class:<18} stream={e.stream:<10} "
          f"flops={e.flops_useful:.2e} mem={e.mem_bytes/1e9:.3f} GB "
          f"dur={dt:>8.2f} us  name={e.name}")
if len(opt_events) > 30:
    print(f"    ... and {len(opt_events)-30} more")

# 总和
total_opt_time = sum(e.end - e.start for e in opt_events)
total_opt_flops = sum(e.flops_useful for e in opt_events)
total_opt_mem = sum(e.mem_bytes for e in opt_events)
print()
print(f"Summary across optim events:")
print(f"  total dur   = {total_opt_time*1000:.4f} ms")
print(f"  total flops = {total_opt_flops/1e9:.2f} GFLOPS")
print(f"  total mem   = {total_opt_mem/1e9:.2f} GB")

# ── compare to fully-replicated baseline (zero=0) ──
print()
print("Sanity check: 若是 zero=0 (no sharding):")
local_p_z0 = total_p / s.tp
print(f"  local_params = {local_p_z0/1e9:.2f} B")
flops_z0 = 12 * local_p_z0
mem_r_z0 = 14 * local_p_z0
peak_fp32 = cluster.nodes[0].gpu_specs.fp32_tflops * 1e12
print(f"  flops={flops_z0/1e12:.2f} TFLOPS → t_flops={flops_z0/peak_fp32*1e3:.2f} ms")
print(f"  mem_r={mem_r_z0/1e9:.0f} GB → t_mem={mem_r_z0/peak_bw*1e3:.2f} ms")
