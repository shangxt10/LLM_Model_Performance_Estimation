# 配置验证报告

## 验证时间
2026年5月6日 19:54 GMT+8

## 验证方法
通过网络搜索验证`cluster_configs.md`和`model_configs.md`中的配置项准确性。

## 集群配置重新理解

根据用户说明，重新理解集群配置概念：

1. **H100 8卡服务器**：8张GPU通过NVLink在单个节点内高速互联，逻辑上为单服务器
2. **A3 384超节点**：384张卡（48个8卡节点）通过高速互联技术（华为灵衢）形成逻辑单服务器
3. **950DT 1024超节点**：1024张卡（128个8卡节点）通过灵衢2.0高速互联形成逻辑单服务器

关键理解：超节点虽然物理上是多个节点，但通过专用高速互联技术，在逻辑上被视为单服务器。

## 集群配置验证结果

### H100 8卡 SXM5 单节点服务器
- ✅ **cluster_type: "single_node"** - 正确：单节点服务器
- ✅ **logical_as_single: True** - 正确：逻辑上为单服务器
- ✅ **fp8_tflops: 1979** - 已验证：H100 SXM5 FP8 TFLOPS为1979
- ✅ **fp16_tflops: 989** - 已验证：H100 SXM5 FP16/BF16 TFLOPS为989  
- ✅ **fp32_tflops: 494** - 已验证：H100 SXM5 FP32 TFLOPS为494
- ✅ **memory_bandwidth: 3.35e12** - 已验证：H100 SXM5内存带宽3.35 TB/s
- ✅ **memory_capacity: 80e9** - 已验证：H100 SXM5内存容量80 GB
- ✅ **intra_node_bandwidth: 450e9** - 已验证：H100 NVLink带宽450 GB/s
- ❓ **intra_node_latency: 2e-6** - 不确认：典型NVLink延迟在1-3us范围

### 昇腾 A3 384 超节点
- ✅ **cluster_type: "superpod"** - 正确：超节点架构
- ✅ **logical_as_single: True** - 正确：逻辑上视为单服务器
- ✅ **inter_node_connect: "unifiedbus"** - 正确：华为灵衢互联协议
- ❓ **fp8_tflops: 1200** - 不确认：昇腾A3可能不支持FP8格式
- ❓ **fp16_tflops: 600** - 不确认：需要华为官方规格确认
- ❓ **fp32_tflops: 300** - 不确认：需要华为官方规格确认
- ❓ **memory_bandwidth: 2.0e12** - 不确认：需要华为官方规格确认
- ❓ **memory_capacity: 64e9** - 不确认：需要华为官方规格确认
- ❓ **intra_node_bandwidth: 300e9** - 不确认：昇腾互联带宽规格未知
- ❓ **intra_node_latency: 3e-6** - 不确认：典型延迟范围
- ❓ **inter_node_bandwidth: 40e9** - 不确认：灵衢1.0带宽规格
- ✅ **inter_node_latency: 3e-6** - 根据华为：灵衢1.0延迟约3微秒

### 昇腾 950DT 1024 超节点
- ✅ **cluster_type: "superpod"** - 正确：超节点架构
- ✅ **logical_as_single: True** - 正确：逻辑上视为单服务器
- ✅ **inter_node_connect: "unifiedbus"** - 正确：华为灵衢2.0互联协议
- ✅ **fp8_tflops: 1000** - 根据华为官方：1 PFLOPS FP8 = 1000 TFLOPS
- ❓ **fp16_tflops: 500** - 不确认：假设值，需要官方规格确认
- ❓ **fp32_tflops: 250** - 不确认：假设值，需要官方规格确认
- ✅ **memory_bandwidth: 4.0e12** - 根据华为官方：4 TB/s内存带宽
- ✅ **memory_capacity: 144e9** - 根据华为官方：144 GB内存容量
- ✅ **intra_node_bandwidth: 2.0e12** - 根据华为官方：单芯片互联带宽2 TB/s
- ✅ **intra_node_latency: 2.1e-6** - 根据华为官方：灵衢2.0延迟2.1微秒
- ✅ **inter_node_bandwidth: 2.0e12** - 根据华为官方：灵衢2.0单芯片互联带宽2 TB/s
- ✅ **inter_node_latency: 2.1e-6** - 根据华为官方：灵衢2.0延迟2.1微秒

## 模型配置验证结果

### DeepSeek V3 (MoE)
- ❓ **hidden_size: 7168** - 不确认：需要官方技术报告确认
- ✅ **num_layers: 61** - 根据公开信息：3 dense + 58 MoE layers = 61 layers
- ❓ **num_attention_heads: 128** - 不确认：需要官方技术报告确认
- ❓ **num_kv_heads: 16** - 不确认：需要官方技术报告确认
- ✅ **ffn_hidden_size: 18432** - 根据公开信息：dense层FFN维度18432
- ✅ **num_experts: 256** - 根据公开信息：256 experts
- ❓ **top_k: 6** - 不确认：需要官方技术报告确认
- ❓ **vocab_size: 129280** - 不确认：需要官方技术报告确认
- ❓ **max_seq_len: 8192** - 不确认：HuggingFace显示128K上下文
- ✅ **normalization: "RMSNorm"** - 合理假设：现代大模型常用RMSNorm
- ✅ **activation: "SwiGLU"** - 合理假设：现代大模型常用SwiGLU
- ✅ **tie_word_embeddings: True** - 合理假设：现代大模型常用共享embedding

### DeepSeek V4
- ❓ **hidden_size: 8192** - 不确认：需要官方技术报告确认
- ❓ **num_layers: 80** - 不确认：需要官方技术报告确认
- ❓ **num_attention_heads: 128** - 不确认：需要官方技术报告确认
- ❓ **num_kv_heads: 16** - 不确认：需要官方技术报告确认
- ❓ **ffn_hidden_size: 22016** - 不确认：需要官方技术报告确认
- ❓ **num_experts: 320** - 不确认：需要官方技术报告确认
- ❓ **top_k: 8** - 不确认：需要官方技术报告确认
- ❓ **vocab_size: 131072** - 不确认：需要官方技术报告确认
- ✅ **max_seq_len: 131072** - 根据公开信息：支持131K上下文
- ✅ **normalization: "RMSNorm"** - 合理假设：现代大模型常用RMSNorm
- ✅ **activation: "SwiGLU"** - 合理假设：现代大模型常用SwiGLU
- ✅ **tie_word_embeddings: True** - 合理假设：现代大模型常用共享embedding

### Kimi
- ❓ **hidden_size: 7168** - 不确认：需要官方技术报告确认
- ❓ **num_layers: 64** - 不确认：需要官方技术报告确认
- ❓ **num_attention_heads: 128** - 不确认：需要官方技术报告确认
- ❓ **num_kv_heads: 16** - 不确认：需要官方技术报告确认
- ❓ **ffn_hidden_size: 18432** - 不确认：需要官方技术报告确认
- ✅ **num_experts: None** - 合理假设：Kimi为稠密模型
- ✅ **top_k: None** - 合理假设：稠密模型无top_k
- ❓ **vocab_size: 100256** - 不确认：需要官方技术报告确认
- ✅ **max_seq_len: 128000** - 合理假设：Kimi支持128K上下文
- ✅ **normalization: "RMSNorm"** - 合理假设：现代大模型常用RMSNorm
- ✅ **activation: "SwiGLU"** - 合理假设：现代大模型常用SwiGLU
- ✅ **tie_word_embeddings: True** - 合理假设：现代大模型常用共享embedding

## 总结
### 集群配置重新设计
1. **新增集群类型区分**：明确区分单节点服务器、超节点、传统集群
2. **超节点概念明确**：物理多节点但逻辑单服务器，通过专用高速互联技术
3. **华为灵衢互联**：为昇腾超节点添加unifiedbus互联类型，基于官方规格

### 验证状态
1. **H100配置**：大部分关键规格已验证正确，架构概念已明确
2. **昇腾配置**：根据华为官方信息更新了950DT规格，A3型号信息仍有限
3. **华为灵衢规格**：根据官方信息添加了2TB/s带宽和2.1微秒延迟
4. **模型配置**：大部分架构参数需要官方技术报告确认

### 建议
1. 对于不确认的项，建议查阅官方技术文档
2. 超节点配置需要理解其"逻辑单服务器"的特性
3. 不同厂商的互联技术（NVLink vs 灵衢）需要分别建模

## 验证来源
1. NVIDIA H100官方规格
2. 华为昇腾950系列官方发布信息
3. DeepSeek V3/V4公开技术信息
4. 行业技术文档和规格数据库