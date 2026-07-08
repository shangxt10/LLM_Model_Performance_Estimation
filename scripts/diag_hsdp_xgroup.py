"""单独查 HSDP cross-group AR 的 mem_bytes / bucket / duration —— 检查是不是
mem_bytes 被低估、还是 simulator overlap 把它藏掉了。"""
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

m = MODEL_REGISTRY["DeepSeekV3-BF16"]
cluster = CLUSTER_REGISTRY["Atlas_950DT_8192"]
res = auto_pick_best(m, cluster)
s = res.strategy
print(f"strategy: zero={s.zero_stage} hsdp_group={s.hsdp_group_size} "
      f"attn_dp={s.attn_dp} pp={s.pp} tp={s.tp} m={s.num_microbatches}")

# Manual 公式
total_p = _count_params(m)
per_rank_grad_bytes = total_p * 2 / (s.tp * s.hsdp_group_size)
per_stage_xgroup_ar = per_rank_grad_bytes / s.pp / s.num_microbatches
num_replicas = s.attn_dp // s.hsdp_group_size
print(f"\n手算 HSDP xgroup AR:")
print(f"  total_params         = {total_p/1e9:.2f} B")
print(f"  per_rank_grad_bytes  = total × 2 / (tp × hsdp_group) "
      f"= {total_p*2/1e9:.2f} GB / {s.tp * s.hsdp_group_size} "
      f"= {per_rank_grad_bytes/1e9:.3f} GB")
print(f"  per_stage_xgroup_ar  = {per_stage_xgroup_ar/1e9:.3f} GB / rank")
print(f"  num_replicas (= attn_dp/hsdp_group) = {num_replicas}")

# 物理估算 AR 时间：跨 num_replicas ranks, ring AR through inter_superpod tier
inter_bw = 50e9       # bytes/s/die per inter_superpod tier
ring_factor = 2 * (num_replicas - 1) / num_replicas
phys_ar_time = ring_factor * per_stage_xgroup_ar / inter_bw
print(f"\n物理估算 ring AR time:")
print(f"  ring factor = 2(N-1)/N = {ring_factor:.4f}")
print(f"  time = ring × bytes / BW = {ring_factor:.2f} × "
      f"{per_stage_xgroup_ar/1e9:.2f} GB / 50 GB/s = "
      f"~{phys_ar_time*1000:.1f} ms")

# comm_model nominal duration
print(f"\ncomm_model nominal AR(21 GB, 128 ranks):")
from llmperf.models.comm_model import CommModel
cm = CommModel(cluster)
est_full = cm.estimate("allreduce", n_ranks=num_replicas,
                       bytes_per_rank=int(per_stage_xgroup_ar))
print(f"  nominal AR full bytes: dur={est_full.duration*1000:.2f} ms "
      f"algo={est_full.algorithm} scope={est_full.scope} "
      f"nominal_bytes={est_full.bytes/1e9:.2f} GB")
# single bucket 25 MB
est_bucket = cm.estimate("allreduce", n_ranks=num_replicas,
                         bytes_per_rank=25_000_000)
print(f"  single bucket 25MB:    dur={est_bucket.duration*1000:.3f} ms "
      f"scope={est_bucket.scope}")
# extras["nominal_bytes"] 是不是 cap 了
print(f"  extras['nominal_bytes'] in timeline:")

# Timeline 实际报告的
print(f"\n实际 timeline 报告：")
for e in res.sim_result.timeline:
    if e.extras and e.extras.get("hsdp_xgroup"):
        d = (e.end - e.start) * 1000
        bc = e.extras.get("bucket_count", "?")
        sbt = e.extras.get("single_bucket_time", 0)
        print(f"  name={e.name}")
        print(f"  mem_bytes={e.mem_bytes/1e9:.3f} GB")
        print(f"  duration ={d:.3f} ms")
        print(f"  n_ranks  ={e.extras.get('n_ranks')}")
        print(f"  bucket_count={bc}")
        print(f"  single_bucket_time={sbt*1000:.3f} ms")
        print(f"  start={e.start*1000:.2f} ms, end={e.end*1000:.2f} ms")
        print(f"  extras nominal_bytes={e.extras.get('nominal_bytes',0)/1e9:.3f} GB")
        print(f"  extras algorithm={e.extras.get('algorithm')}")
        print(f"  extras resolved_scope={e.extras.get('resolved_scope')}")
