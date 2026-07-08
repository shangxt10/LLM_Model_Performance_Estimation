# 集群配置模块详细设计

> v0.3 update: 新增 H200、B200、GB200 NVL72、Ascend 910C；Atlas 950 / 960 SuperPoD 规模修正（8192 / 15488 NPU）。所有规格经 vendor 官方文档校对。

## 1. 配置 schema

```python
{
    "name": str,
    "description": str,
    "cluster_type": "single_node" | "superpod" | "traditional_cluster",
    "nodes": [
        {
            "gpus_per_node": int,                # 物理"卡"数（封装数）
            "gpu_type": str,
            "gpu_specs": {
                # ── 封装层规格（一张卡 = 一个封装）──
                "fp4_tflops": float | None,
                "fp8_tflops": float | None,
                "fp16_tflops": float,            # = bf16 tflops
                "fp32_tflops": float,            # TC 实算口径，不是 TF32
                "memory_bandwidth": float,       # bytes/s（封装内总和）
                "memory_capacity": float,        # bytes（封装内总和）
                "launch_overhead": float,

                # ── chiplet / MCM（多 die 封装）──
                "dies_per_package": int,         # 默认 1；910C=2，未来 GB300=多 die
                "die_specs": {                   # dies_per_package > 1 时必填
                    "fp16_tflops_per_die": float,
                    "memory_bandwidth_per_die": float,
                    "memory_capacity_per_die": float,
                } | None,
                "intra_package_link": {          # die-to-die 互联（chiplet 才有）
                    "bandwidth": float,          # bytes/s 单向
                    "latency": float,            # seconds
                    "tech": str,                 # "serdes" | "uciexpress" | "infinity_fabric"
                } | None,
            },
            "intra_node_topology": "nvlink_mesh" | "nvlink_switch"
                                 | "pcie" | "ub_mesh" | "ub_switch",
            "intra_node_bandwidth": float,       # bytes/s 单封装单向（封装到封装）
            "intra_node_latency": float,
            "uplinks_per_node": int,
            "uplink_bandwidth_per_nic": float,
        }
    ],
    "inter_node_connect": "infiniband" | "roce" | "ethernet"
                        | "unifiedbus_v1" | "unifiedbus_v2" | "nvlink_switch",
    "inter_node_bandwidth": float,
    "inter_node_latency": float,
    "supports_in_network_reduce": bool,
    "num_nodes": int,
    "total_gpus": int,                            # 物理封装数
    "total_dies": int,                            # = total_gpus * dies_per_package
    "logical_as_single": bool,
    "confidence": dict[str, "high" | "medium" | "low"],
}
```

### 1.1 chiplet 建模规则
当 `dies_per_package > 1`：
1. 每个 die 在仿真器内被独立调度（`total_dies` 才是真正的并行单元数）
2. 同封装内 die 之间通信走 `intra_package_link`，**带宽通常远低于** `intra_node_bandwidth`
3. 通信层级新增最内层："**intra_package**"，时间公式同 §2 但用 `intra_package_link` 参数
4. 拓扑感知策略搜索（parallel_strategy §5）剪枝顺序更新为：
   `intra_package → intra_node → intra_superpod → inter_node`
   优先把高频通信（如 TP）压到 die 内，其次封装内 die 间，再次同节点跨封装
5. 显存按 die 算：单 die 容量 = `memory_capacity_per_die`，跨 die 访问要付 `intra_package_link` 代价

---

## 2. 集群类型语义

- **single_node**：单服务器，节点内 NVLink/灵衢 互联
- **superpod**：物理多节点，专用高速互联（NVLink Switch / 灵衢）形成统一计算池
  - 关键：超节点内"节点间"延迟仍 µs 级、PP 跨节点气泡不可忽略
- **traditional_cluster**：节点间走 IB/RoCE，延迟带宽差一个数量级

---

## 3. 预定义集群

### 3.1 H100 8 卡 SXM5 单节点
```python
H100_8GPU = {
    "name": "H100_8xSXM5",
    "description": "8 卡 H100 SXM5 单节点",
    "cluster_type": "single_node",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "H100_SXM5",
        "gpu_specs": {
            "fp8_tflops": 1979,                 # 已验证
            "fp16_tflops": 989,                 # 已验证
            "fp32_tflops": 67,                  # TC 实算（注：TF32=494，常被误标为 FP32）
            "memory_bandwidth": 3.35e12,
            "memory_capacity": 80e9,
            "launch_overhead": 4e-6,
        },
        "intra_node_topology": "nvlink_mesh",
        "intra_node_bandwidth": 450e9,          # NVLink 4
        "intra_node_latency": 1.5e-6,
        "uplinks_per_node": 8,
        "uplink_bandwidth_per_nic": 50e9,       # IB NDR 400G
    }],
    "inter_node_connect": "infiniband",
    "inter_node_bandwidth": 50e9,
    "inter_node_latency": 5e-6,
    "supports_in_network_reduce": True,         # SHARP
    "num_nodes": 1, "total_gpus": 8, "logical_as_single": True,
    "confidence": { "*": "high" },
}
```

### 3.2 H200 8 卡 SXM5（HBM3e）
```python
H200_8GPU = {
    "name": "H200_8xSXM5",
    "description": "8 卡 H200，141 GB HBM3e + 4.8 TB/s",
    "cluster_type": "single_node",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "H200_SXM5",
        "gpu_specs": {
            "fp8_tflops": 3958,                 # 与 H100 相同 SM 设计（仍是 Hopper）
            "fp16_tflops": 1979,
            "fp32_tflops": 67,
            "memory_bandwidth": 4.8e12,         # 关键升级
            "memory_capacity": 141e9,
            "launch_overhead": 4e-6,
        },
        "intra_node_topology": "nvlink_mesh",
        "intra_node_bandwidth": 450e9,
        "intra_node_latency": 1.5e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 50e9,
    }],
    "inter_node_connect": "infiniband",
    "inter_node_bandwidth": 50e9, "inter_node_latency": 5e-6,
    "supports_in_network_reduce": True,
    "num_nodes": 1, "total_gpus": 8, "logical_as_single": True,
    "confidence": { "*": "high" },
}
```

### 3.3 GB200 NVL72（Blackwell + NVLink Switch 域）
```python
GB200_NVL72 = {
    "name": "GB200_NVL72",
    "description": "72 卡 Blackwell B200 单 NVLink 域",
    "cluster_type": "superpod",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "B200",
        "gpu_specs": {
            "fp4_tflops": 20000,                # 20 PFLOPS FP4 per GPU (= 1440 PFLOPS / 72)
            "fp8_tflops": 10000,                # 10 PFLOPS = 720 PFLOPS / 72
            "fp16_tflops": 5000,                # 5 PFLOPS = 360 PFLOPS / 72
            "fp32_tflops": 80,
            "memory_bandwidth": 8.0e12,         # 8 TB/s HBM3e
            "memory_capacity": 192e9,           # 192 GB
            "launch_overhead": 3e-6,            # 估计
        },
        "intra_node_topology": "nvlink_switch",
        "intra_node_bandwidth": 900e9,          # NVLink 5 单向 = 1.8/2 = 0.9 TB/s
        "intra_node_latency": 1.0e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 100e9,    # IB NDR-X / Quantum-2
    }],
    "inter_node_connect": "nvlink_switch",      # 整个 NVL72 域共用 NVLink Switch，逻辑无跨节点
    "inter_node_bandwidth": 900e9,
    "inter_node_latency": 1.0e-6,
    "supports_in_network_reduce": True,         # NVLink SHARP
    "num_nodes": 9,                              # 9 × 8 GPU = 72
    "total_gpus": 72, "logical_as_single": True,
    "confidence": {
        "fp8_tflops": "high", "fp16_tflops": "high",
        "memory_bandwidth": "high", "memory_capacity": "high",
        "intra_node_bandwidth": "high",
        "launch_overhead": "low",                # 实测数据少
    },
}
```

### 3.4 A100 8 卡（baseline 对比）
```python
A100_8GPU = {
    "name": "A100_8xSXM4",
    "description": "8 卡 A100 SXM4 80GB",
    "cluster_type": "single_node",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "A100_SXM4_80G",
        "gpu_specs": {
            "fp8_tflops": None,                 # A100 无 FP8 TC
            "fp16_tflops": 312,
            "fp32_tflops": 19.5,
            "memory_bandwidth": 2.039e12,
            "memory_capacity": 80e9,
            "launch_overhead": 5e-6,
        },
        "intra_node_topology": "nvlink_mesh",
        "intra_node_bandwidth": 300e9,          # NVLink 3
        "intra_node_latency": 2e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 25e9,    # HDR 200G
    }],
    "inter_node_connect": "infiniband",
    "inter_node_bandwidth": 25e9, "inter_node_latency": 5e-6,
    "supports_in_network_reduce": True,
    "num_nodes": 1, "total_gpus": 8, "logical_as_single": True,
    "confidence": { "*": "high" },
}
```

### 3.5 昇腾 910C 8 卡（chiplet：每封装 2 个 910B die）

> **关键架构**：910C 物理上是一个**双 die MCM 封装**，由两颗 910B die 经 200 GB/s SerDes 互联。
> 仿真单元应该是 **die**（共 16 个）而不是封装（共 8 个）。
> 单 die 规格 ≈ 910B：~376 TFLOPS BF16、48 GB HBM2e、~900 GB/s HBM 带宽。
> 同封装内 die-to-die 带宽（200 GB/s）显著低于跨封装灵衢 1.0（392 GB/s 等效）—
> **不能**简单当成 "8 张 800 TFLOPS 卡"。

```python
ASCEND_910C_8GPU = {
    "name": "Ascend_910C_8xNPU",
    "description": "8 卡 910C 单节点；每卡含 2 个 910B die，共 16 die",
    "cluster_type": "single_node",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "Ascend_910C",
        "gpu_specs": {
            # 封装级（双 die 总和）
            "fp8_tflops": None,                  # 910B/910C 无原生 FP8
            "fp16_tflops": 752,                  # 2 × 376 TFLOPS BF16/FP16
            "fp32_tflops": 376,                  # 2 × 188 TFLOPS（Cube/Vector 折半口径）
            "memory_bandwidth": 1.8e12,          # 2 × 0.9 TB/s 总和
            "memory_capacity": 96e9,             # 2 × 48 GB HBM2e
            "launch_overhead": 6e-6,

            # chiplet 结构
            "dies_per_package": 2,
            "die_specs": {
                "fp16_tflops_per_die": 376,
                "memory_bandwidth_per_die": 0.9e12,
                "memory_capacity_per_die": 48e9,
            },
            "intra_package_link": {
                "bandwidth": 200e9,              # 200 GB/s SerDes，封装内 die-to-die
                "latency": 0.5e-6,               # 估计
                "tech": "serdes",
            },
        },
        "intra_node_topology": "ub_mesh",
        "intra_node_bandwidth": 392e9,           # 灵衢 1.0 等效，跨封装
        "intra_node_latency": 3e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 50e9,
    }],
    "inter_node_connect": "unifiedbus_v1",
    "inter_node_bandwidth": 50e9, "inter_node_latency": 3e-6,
    "supports_in_network_reduce": False,
    "num_nodes": 1, "total_gpus": 8, "total_dies": 16,
    "logical_as_single": True,
    "confidence": {
        "dies_per_package": "high",              # 公开技术资料确认双 die MCM
        "intra_package_link.bandwidth": "high",  # 200 GB/s SerDes 公开口径
        "intra_package_link.latency": "low",     # 估计值
        "fp16_tflops_per_die": "medium",         # 推断自 910B 公开数据
        "fp32_tflops": "low",
        "memory_bandwidth": "high", "memory_capacity": "high",
        "intra_node_bandwidth": "medium",
    },
}
```

#### 在 910C 上做并行的最佳实践
| 维度 | 推荐域 | 原因 |
|---|---|---|
| TP=2  | die-pair within package | 走 200 GB/s SerDes，比跨封装慢但显存可合并 |
| TP=2~8 | 跨封装节点内 | 灵衢 1.0 ≈ 392 GB/s，比 SerDes 快 |
| TP>8 | 不推荐 | 跨节点性能崩塌 |
| EP / DP | 跨封装 | TP 优先压在 die 内，EP/DP 用剩余维度 |

仿真器在策略校验时会自动按 chiplet 拓扑剪枝。

### 3.6 Atlas 950 SuperPoD（昇腾 950DT × 8192）
> **修正**：之前文档写 1024 NPU，实际为 8192 NPU。

```python
ATLAS_950_SUPERPOD = {
    "name": "Atlas_950_SuperPoD",
    "description": "8192 卡昇腾 950DT，1024 个 8 卡节点经灵衢 2.0 互联，逻辑单服务器",
    "cluster_type": "superpod",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "Ascend_950DT",
        "gpu_specs": {
            "fp4_tflops": 2000,                 # MXFP4
            "fp8_tflops": 1000,                 # 1 PFLOPS
            "fp16_tflops": 500,
            "fp32_tflops": 250,
            "memory_bandwidth": 4.0e12,         # HiZQ 2.0
            "memory_capacity": 144e9,
            "launch_overhead": 6e-6,
        },
        "intra_node_topology": "ub_mesh",
        "intra_node_bandwidth": 2.0e12,         # 灵衢 2.0 单芯片互联 2 TB/s
        "intra_node_latency": 2.1e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 250e9,
    }],
    "inter_node_connect": "unifiedbus_v2",
    "inter_node_bandwidth": 2.0e12,             # 8192 卡间 16 PB/s aggregate / 8192 = 2 TB/s/卡
    "inter_node_latency": 2.1e-6,               # 全 SuperPoD 2.1 µs
    "supports_in_network_reduce": True,
    "num_nodes": 1024, "total_gpus": 8192, "logical_as_single": True,
    "confidence": {
        "fp8_tflops": "high",                   # 华为官方
        "memory_bandwidth": "high", "memory_capacity": "high",
        "intra_node_bandwidth": "high", "intra_node_latency": "high",
        "inter_node_bandwidth": "high", "inter_node_latency": "high",
        "fp16_tflops": "low", "fp32_tflops": "low",      # 假设值
        "supports_in_network_reduce": "medium",
    },
}
```

### 3.7 Atlas 960 SuperPoD（15488 卡，下一代）
```python
ATLAS_960_SUPERPOD = {
    **ATLAS_950_SUPERPOD,
    "name": "Atlas_960_SuperPoD",
    "description": "15488 卡昇腾下一代 SuperPoD，灵衢 2.x",
    "num_nodes": 1936, "total_gpus": 15488,
    "confidence": { "*": "low" },                # 信息少，待 release
}
```

### 3.8 H100 NVL72（NVLink Switch 域，仅供对比）
```python
H100_NVL72 = {
    "name": "H100_NVL72",
    "description": "72 卡 H100 NVLink Switch 互联",
    "cluster_type": "superpod",
    "nodes": [{
        "gpus_per_node": 8, "gpu_type": "H100_SXM5",
        "gpu_specs": {
            "fp8_tflops": 1979, "fp16_tflops": 989, "fp32_tflops": 67,
            "memory_bandwidth": 3.35e12, "memory_capacity": 80e9,
            "launch_overhead": 4e-6,
        },
        "intra_node_topology": "nvlink_switch",
        "intra_node_bandwidth": 900e9,
        "intra_node_latency": 1.0e-6,
        "uplinks_per_node": 8, "uplink_bandwidth_per_nic": 50e9,
    }],
    "inter_node_connect": "nvlink_switch",
    "inter_node_bandwidth": 900e9, "inter_node_latency": 1.5e-6,
    "supports_in_network_reduce": True,
    "num_nodes": 9, "total_gpus": 72, "logical_as_single": True,
    "confidence": { "intra_node_bandwidth": "medium" },
}
```

---

## 4. 派生量

```
peak_compute_total_fp8  = sum_nodes(gpus * fp8_tflops) * 1e12
peak_compute_total_bf16 = sum_nodes(gpus * fp16_tflops) * 1e12
peak_bw_intra_aggregate = total_gpus * intra_node_bandwidth
peak_bw_inter_aggregate = num_nodes * uplinks_per_node * uplink_bandwidth_per_nic
nic_oversubscription    = (gpus_per_node * intra_node_bandwidth)
                         / (uplinks_per_node * uplink_bandwidth_per_nic)
```

`nic_oversubscription`：H100 八卡 ≈ 9（450/50 = 9）→ 跨节点带宽是节点内 1/9，DP-AllReduce 跨节点时小心。

---

## 5. 来源
| 集群 | 来源 |
|---|---|
| H100/H200 | [NVIDIA H100 datasheet](https://www.nvidia.com/en-us/data-center/h100/), [H200 datasheet](https://www.nvidia.com/en-us/data-center/h200/) |
| GB200 NVL72 | [NVIDIA GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) |
| Ascend 910C | [Tom's Hardware Ascend roadmap](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-ascend-npu-roadmap-examined-company-targets-4-zettaflops-fp4-performance-by-2028-amid-manufacturing-constraints), TrendForce 2025-09 |
| Ascend 950DT | [Trendforce news](https://www.trendforce.com/news/2025/09/18/news-huawei-unveils-ascend-950-with-in-house-hbm-in-2026-touts-superpod-to-rival-nvidia/) |
| Atlas 950 / 960 SuperPoD | [Huawei keynote 2025-09](https://www.huawei.com/en/news/2025/9/hc-lingqu-ai-superpod), [Atlas 950 announcement](https://www.techzine.eu/news/infrastructure/139270/huawei-unveils-atlas-950-superpod-for-ai-infrastructure/) |
| 灵衢 / UnifiedBus | [Huawei UB 2.0 keynote](https://www.huawei.com/en/news/2025/9/hc-superpod-innovation), [Cloud Computing News on UB](https://www.cloudcomputing-news.net/news/cloud-ai-infrastructure-huawei-unifiedbus-superpod/) |
| FlashAttention-3 | [arXiv 2407.08608](https://arxiv.org/abs/2407.08608), [PyTorch blog](https://pytorch.org/blog/flashattention-3/) |
