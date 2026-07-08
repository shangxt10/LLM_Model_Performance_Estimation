# 下一步实施路线图

按优先级与依赖关系排序，每阶段对应一个可独立验收的里程碑。

## P0 — 核心建模正确性（v0.1，2-3 周）
1. 项目骨架：configs / core / models / metrics / visualization 目录与最小 API 契约
2. `op_model.py`：平滑 roofline + util 默认表 + kernel launch；优先实现 GEMM、FA、RMSNorm、SwiGLU、AdamW
3. `op_model.py` 反向公式（含 FA 反向重算 25% 额外 FLOPs）
4. `comm_model.py`：Ring / RHD / DBT / NVLS AllReduce + AllGather + ReduceScatter + a2a 含 skew
5. `parallel_mapper.py`：TP 列/行 + SP + DP；含 `tp ≤ num_kv_heads` 校验
6. `memory_model.py`：含 master weights、1F1B 激活峰值、PP embedding 不均衡
7. `simulator.py`：多 stream 事件驱动 + 动态重叠
8. golden case：Llama-3-70B on H100×8、DeepSeek-V3 on Ascend_950DT_1024，输出 MFU 在合理区间

## P1 — DeepSeek 系列与高级特性（v0.2，3-4 周）
9. MLA 注意力建模（op_model）
10. MoE FFN 含共享专家 + 路由专家 + load balance（op_model + comm_model）
11. PP 调度：1F1B / Interleaved / ZB1P / ZB2P / DualPipe
12. CP（Context Parallelism）+ Ring-Attention
13. ZeRO 1/2/3 切分 + activation offload swap 模型
14. 拓扑感知策略搜索剪枝
15. 验收：DeepSeek-V3 全配置仿真，与公开论文 MFU 对齐 ±15%

## P2 — Self-sufficient 模式 + 校准（v0.3，2-3 周）
16. `calibration/builtin/` 基准库初版（H100/H200/A100/Ascend）
17. shape 分桶 + KV 三层查询（user → builtin → extrapolation → analytical）
18. `calibration/extrapolation.py` 新硬件/新模型自适应外推
19. （可选）`calibration/trace_parser.py` torch / Nsight / msprof / NCCL 解析
20. 端到端 golden_runs 回归 + CI
21. P50 / P95 jitter 输出
22. confidence 字段全链路传播

## P3 — 用户体验 + 模块独立调试（v0.4，2-3 周）
23. CLI + YAML 配置 DSL
24. Sweep / diff 模式（一键扫策略 + 双策略对比表）
25. 全链路可视化：五轨时间线 + 拓扑分布图 + roofline 散点
26. 报告导出（HTML / Markdown / PNG）
27. **每模块独立 dashboard（v0.3 新需求）**：op / comm / memory / pp / strategy / simulator / calibration / sweep
28. dashboards smoke test + 联动跳转

## P4 — 扩展与维护（持续）
29. 已含模型：DeepSeek V3 / V3.2-DSA / Kimi K2 / Qwen3 / Llama 3 / Llama 4 iRoPE
30. 已含硬件：A100、H100、H200、GB200 NVL72、Ascend 910C / 950DT、Atlas 950 SuperPoD
31. 待加：MI300X、Mistral / Mixtral、GPT-OSS
32. 推理场景模块（KV cache、prefill/decode 分离、speculative decoding）
33. 异构集群支持
34. 失败注入 / 弹性训练评估
35. builtin 基准库季度刷新（manifest version 更新 + golden_runs 回归）

## 验收口径
每个阶段必须包含：
- 单元测试覆盖率 ≥ 80%
- golden case 误差在该阶段目标范围内
- 文档同步更新（设计 + API + 示例）
- 至少一个 calibration trace 入库（P2 起）
