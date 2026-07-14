# Ascend_970DT_8192 Long-Sequence Strategy Resweep

Models: 7 BF16 configs; seq_len=[16384, 32768, 65536, 131072]; max full DAG runs per model/seq=8.

The script first validates the full candidate grid, then runs a capped representative subset of legal candidates.

## Best Simulated Strategies

| model | seq | iter ms | MFU BF16 | MBU | HBM peak GB | comm busy | compute busy | strategy |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| DeepSeekV4-Pro-BF16 | 16K | 2989.2 | 44.18% | 13.43% | 284.2 | 52.8% | 47.2% | pp=1 sp=1 dp=8192 ep=128 z=1 rc=sublayer off=False nmb=1 hsdp=None |
| DeepSeekV4-Pro-BF16 | 32K | 12701.4 | 42.33% | 11.95% | 187.1 | 56.0% | 44.0% | pp=1 sp=8 dp=1024 ep=128 z=1 rc=none off=False nmb=2 hsdp=None |
| DeepSeekV4-Pro-BF16 | 64K | 25449.9 | 43.72% | 11.84% | 187.2 | 52.0% | 48.0% | pp=1 sp=16 dp=512 ep=128 z=1 rc=none off=False nmb=2 hsdp=None |
| DeepSeekV4-Pro-BF16 | 128K | 25800.7 | 46.02% | 12.09% | 284.2 | 48.6% | 51.4% | pp=1 sp=8 dp=1024 ep=128 z=1 rc=sublayer off=False nmb=1 hsdp=None |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 16K | 49282.0 | 32.89% | 8.66% | 185.7 | 64.3% | 35.7% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 32K | 95963.8 | 33.97% | 8.83% | 229.3 | 63.2% | 36.8% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 64K | 186911.1 | 35.27% | 9.05% | 204.6 | 62.1% | 37.9% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 128K | 301014.9 | 22.38% | 5.78% | 229.5 | 61.7% | 38.3% | pp=4 sp=16 dp=128 ep=128 z=3 rc=sublayer off=False nmb=4 hsdp=64 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 16K | 43742.0 | 30.24% | 9.06% | 218.0 | 66.0% | 34.0% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 32K | 84703.9 | 31.50% | 9.28% | 262.0 | 64.7% | 35.3% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 64K | 164399.3 | 33.01% | 9.54% | 232.8 | 63.5% | 36.5% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 128K | 259559.3 | 21.59% | 7.40% | 279.4 | 56.5% | 43.5% | pp=4 sp=16 dp=128 ep=128 z=1 rc=full off=False nmb=4 hsdp=None |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 16K | 217049.3 | 23.60% | 7.38% | 218.0 | 71.0% | 29.0% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 32K | 423536.6 | 24.24% | 7.55% | 262.0 | 70.3% | 29.7% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 64K | 818710.0 | 25.19% | 7.81% | 232.9 | 69.4% | 30.6% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 128K | 1270890.2 | 16.37% | 6.07% | 279.5 | 63.3% | 36.7% | pp=4 sp=16 dp=128 ep=128 z=1 rc=full off=False nmb=4 hsdp=None |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 16K | 49282.0 | 32.89% | 8.66% | 186.8 | 64.3% | 35.7% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 32K | 95963.8 | 33.97% | 8.83% | 230.4 | 63.2% | 36.8% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 64K | 187278.4 | 35.20% | 9.04% | 205.7 | 62.3% | 37.7% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 128K | 301326.9 | 22.36% | 5.78% | 230.6 | 61.9% | 38.1% | pp=4 sp=16 dp=128 ep=128 z=3 rc=sublayer off=False nmb=4 hsdp=64 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 16K | 49246.9 | 32.84% | 8.62% | 185.7 | 64.4% | 35.6% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 32K | 95928.5 | 33.89% | 8.79% | 229.3 | 63.2% | 36.8% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 64K | 186687.0 | 35.18% | 9.02% | 204.6 | 62.2% | 37.8% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 128K | 300326.7 | 22.30% | 5.77% | 229.5 | 61.9% | 38.1% | pp=4 sp=16 dp=128 ep=128 z=3 rc=sublayer off=False nmb=4 hsdp=64 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 16K | 49244.9 | 32.79% | 8.60% | 185.7 | 64.4% | 35.6% | pp=4 sp=4 dp=512 ep=512 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 32K | 95852.1 | 33.86% | 8.78% | 229.3 | 63.3% | 36.7% | pp=4 sp=8 dp=256 ep=256 z=1 rc=none off=False nmb=8 hsdp=None |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 64K | 186604.0 | 35.11% | 9.00% | 204.6 | 62.3% | 37.7% | pp=4 sp=16 dp=128 ep=128 z=3 rc=none off=False nmb=8 hsdp=64 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 128K | 299937.9 | 22.26% | 5.76% | 229.5 | 62.0% | 38.0% | pp=4 sp=16 dp=128 ep=128 z=3 rc=sublayer off=False nmb=4 hsdp=64 |

## Feasibility

| model | seq | legal candidates | full DAG runs |
|---|---:|---:|---:|
| DeepSeekV4-Pro-BF16 | 16K | 204/216 | 8 |
| DeepSeekV4-Pro-BF16 | 32K | 204/216 | 8 |
| DeepSeekV4-Pro-BF16 | 64K | 204/216 | 8 |
| DeepSeekV4-Pro-BF16 | 128K | 204/216 | 8 |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 16K | 171/216 | 8 |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 32K | 162/216 | 8 |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 64K | 140/216 | 8 |
| DeepSeekV4-X-20T-v1-BF16（基准模型） | 128K | 95/216 | 8 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 16K | 148/216 | 8 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 32K | 139/216 | 8 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 64K | 122/216 | 8 |
| DeepSeekV4-X-20T-v2-BF16（超稀疏） | 128K | 81/216 | 8 |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 16K | 148/216 | 8 |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 32K | 139/216 | 8 |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 64K | 122/216 | 8 |
| DeepSeekV4-X-20T-v3-BF16（高激活） | 128K | 81/216 | 8 |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 16K | 171/216 | 8 |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 32K | 161/216 | 8 |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 64K | 140/216 | 8 |
| DeepSeekV4-X-20T-v4-BF16（Engram） | 128K | 95/216 | 8 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 16K | 171/216 | 8 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 32K | 162/216 | 8 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 64K | 140/216 | 8 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 128K | 95/216 | 8 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 16K | 171/216 | 8 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 32K | 162/216 | 8 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 64K | 140/216 | 8 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 128K | 95/216 | 8 |

## KV Mirror Winners

| model | seq | reuse | KV-cache saved est GB | attention/KV state saved upper GB | HBM peak GB |
|---|---:|---:|---:|---:|---:|
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 16K | 15.6% | 0.241 | 5.43 | 185.7 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 32K | 15.6% | 0.482 | 5.43 | 229.3 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 64K | 15.6% | 0.965 | 5.43 | 204.6 |
| DeepSeekV4-X-20T-v5-BF16（KV Mirror 15%） | 128K | 15.6% | 1.929 | 6.51 | 229.5 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 16K | 25.0% | 0.386 | 8.68 | 185.7 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 32K | 25.0% | 0.772 | 8.68 | 229.3 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 64K | 25.0% | 1.544 | 8.68 | 204.6 |
| DeepSeekV4-X-20T-v6-BF16（KV Mirror 25%） | 128K | 25.0% | 3.087 | 10.42 | 229.5 |

## Notes

- `sp` is the simulator's current name for sequence/context parallelism; the old `cp` field is an alias.
- `memory_peak_gb` comes from the v2 DAG result when available; validation-only memory estimates are in the candidates CSV.
- Rows are selected by BF16 MFU among the fully simulated representative candidates, not by validation-only estimates.

CSV outputs:
- `output/ascend970dt_longseq_resweep_candidates.csv`
- `output/ascend970dt_longseq_resweep_runs.csv`
- `output/ascend970dt_longseq_resweep_winners.csv`
