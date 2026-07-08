# Models / Clusters / GPU specs — YAML 配置目录

**E (2026-05) 重构**: 把 model / cluster / GPU spec 从 hardcoded Python 改成 yaml
文件加载。 加新模型 / 集群只需要扔个 yaml 文件, **不用合入代码**。

## 目录布局

```
llmperf/configs/yaml/
├── gpu_specs/    # 共享 GPUSpec (per-die compute / memory / pcie)
│   ├── H800_SXM5.yaml
│   ├── Ascend_950DT.yaml
│   └── ...
├── models/       # 一个 model 一个 yaml
│   ├── DeepSeekV3-Paper.yaml
│   ├── GLM-5.1.yaml
│   └── ...
└── clusters/     # 一个 cluster 一个 yaml
    ├── NV_H800_IB_8192.yaml
    ├── Ascend_950DT_8192.yaml
    └── ...
```

文件名 (去 `.yaml` 后缀) = `MODEL_REGISTRY[<name>]` / `CLUSTER_REGISTRY[<name>]`
的 key。 dashboard 选择器 / API 用这个 key 引用。

## 加新模型 (示例)

新建 `llmperf/configs/yaml/models/MyNewModel.yaml`:

```yaml
name: MyNewModel
attn_type: gqa                  # mha / gqa / mla / mla_dsa / irope / csa_hca
hidden_size: 4096
num_layers: 32
num_attention_heads: 32
num_kv_heads: 8                 # GQA
vocab_size: 128256
max_seq_len: 8192
ffn_hidden_size: 14336
paper_amp_dtype: bf16
confidence:
  '*': high
```

字段定义见 `llmperf/configs/model_configs.py::ModelConfig` (Pydantic schema)。
Save 后 dashboard 重启即可见。

## 加新集群 (示例)

新建 `llmperf/configs/yaml/clusters/MyCluster.yaml`:

```yaml
name: MyCluster
description: "...自由文本..."
cluster_type: traditional_cluster      # single_node / superpod / traditional_cluster
nodes:
  - gpus_per_node: 8
    gpu_type: H800_SXM5
    gpu_specs_ref: H800_SXM5           # 引用 gpu_specs/H800_SXM5.yaml
    intra_node_topology: nvlink_mesh
    intra_node_bandwidth: 4.0e11
    intra_node_latency: 1.5e-6
    uplinks_per_node: 8
    uplink_bandwidth_per_nic: 5.0e10
inter_node_connect: infiniband
inter_node_bandwidth: 5.0e10
inter_node_latency: 5.0e-6
supports_in_network_reduce: true
num_nodes: 128
total_gpus: 1024
logical_as_single: false
confidence:
  '*': medium
# Optional: 显式 topology_tiers (默认自动从 intra/inter 派生 2-tier)
# topology_tiers:
#   - name: intra_node
#     domain_size: 8
#     ...
```

字段定义见 `llmperf/configs/cluster_configs.py::{ClusterConfig, NodeSpec}`。
`gpu_specs_ref` 引用 `gpu_specs/<name>.yaml` (共享, 不重复定义); 也可 inline
`gpu_specs: {...}` 直接给 dict。

## 加新 GPU spec (示例)

新建 `llmperf/configs/yaml/gpu_specs/MyNewGPU.yaml`:

```yaml
name: MyNewGPU
fp16_tflops: 500
fp32_tflops: 30
fp8_tflops: 1000
memory_bandwidth: 3.0e12
memory_capacity: 1.0e11
pcie_bandwidth: 6.4e10
dies_per_package: 1
```

字段定义见 `llmperf/configs/cluster_configs.py::GPUSpec`。

## 用户额外目录 (公司内部 spec 不入仓)

设环境变量 `LLMPERF_EXTRA_CONFIG_DIR` 指向额外目录, loader 自动合并两源:

```bash
export LLMPERF_EXTRA_CONFIG_DIR=/path/to/private/configs
# 目录结构同上 (gpu_specs/ models/ clusters/)
```

公司内部 yaml 文件可以放私有目录, 不污染开源仓 PR, 但 dashboard 可见。

## 实现入口

- `llmperf/configs/_yaml_loader.py`: loader + `_LazyRegistry` 实现
- 上方 README 描述的语义全部在 `MODEL_REGISTRY` / `CLUSTER_REGISTRY` dict-like API 透出
- 老 Python `ModelConfig` / `ClusterConfig` 类不变, yaml 直接反序列化成它们
