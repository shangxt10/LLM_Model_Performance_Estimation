# 可视化模块详细设计

## 1. 输出形态
| 形态 | 用途 |
|---|---|
| 交互式 HTML（Plotly/Dash） | 浏览、缩放、悬停查看 |
| Markdown 报告 | PR / 邮件 / 归档 |
| PNG / PDF 导出 | 文档与汇报 |

---

## 2. 性能指标汇总看板

### 首屏核心
| 指标 | 单位 | 说明 |
|---|---|---|
| iter_time (P50 / P95) | s | 区间显示 |
| MFU / HFU / MBU | % | 三利用率并列 |
| throughput | tokens/s, samples/s | tokens 默认按 active params 算 |
| 显存占用峰值 / P95 | GB / % | 标注 swap / OOM 距离 |
| confidence 标签 | high/medium/low | 突出可视化 |

### 次屏瓶颈
| 类别 | 占比 | 说明 |
|---|---|---|
| TC compute | % | 矩阵乘类 |
| Vec compute | % | element-wise / norm / softmax |
| Intra-node comm | % | NVLink / 灵衢域内 |
| Inter-node comm | % | IB / 灵衢跨节点 / NVLink Switch |
| Bubble | % | 流水气泡 |
| Memcpy | % | activation offload / swap |
| Host | % | dataloader / optimizer pre-step |
| 最瓶颈算子 | — | 关键路径上贡献最大的 op type |
| 最瓶颈 GPU | rank | busy_time 最长 |

---

## 3. 三轨时间线（替代旧"单轨"设计）

按硬件资源分轨，更贴近 Nsight Timeline 直觉。

| 轨道 | 颜色 | 包含算子 |
|---|---|---|
| 🟦 TensorCore | 蓝系 | GEMM / FlashAttention / MLA 上下投影 |
| 🟩 Vector / CUDA Core | 绿系 | RMSNorm / SwiGLU / Softmax / Optimizer / Router |
| 🟥 Comm | 红系 | AllReduce / AllGather / ReduceScatter / a2a / P2P |
| 🟧 Memcpy | 橙系 | activation offload / swap |
| ⬜ Host | 灰系 | dataloader / checkpoint async |

X 轴时间（ms），Y 轴 GPU rank。每个事件矩形支持悬停查看 `(name, dtype, shape, FLOPs, bytes, util, duration_p50/p95)`。

**关键路径高亮**：决定 `iter_time_p50` 的最长路径上算子加描边。

**重叠展示**：通信与计算同一 GPU 不同轨道并行，半透明重叠层指示 `overlap_factor`
（v2 从 timeline 几何反推的实际重叠比例，见 comm_model.md §7）。

---

## 4. 并行策略拓扑分布图

左→右展示模型层 → 并行切分 → GPU 拓扑映射：

```
模型层                  并行映射                      GPU 拓扑
[Embedding]   ──→   [PP=0, TP+SP]   ──→   GPU 0..tp-1
[Layer 0..n]  ──→   [PP=k, TP+SP+EP] ──→  GPU k*group_size..(k+1)*group_size-1
   ...
[LM head]     ──→   [PP=last, TP]    ──→  GPU (pp-1)*group..total-1
```

附加标注：
- 每 GPU：显存占用 / busy 占比 颜色编码
- 通信链路：带宽 / 延迟 / 总通信量 标签
- DP / TP / PP / EP / SP / CP / ZeRO 关键参数突出
- 高亮显存最高 GPU、通信量最大链路

---

## 5. Roofline 散点（每个算子一个点）
横轴：arithmetic intensity (FLOPs/byte)；纵轴：实测/预测 throughput (TFLOPS)。
画上硬件 roofline 折线（compute-bound 与 memory-bound 区段），按算子类别上色。
快速识别"哪些算子还有提升空间，哪些已贴顶"。

---

## 6. Sweep / Diff 视图

### Sweep
表格 + 平行坐标图，支持按 MFU / 吞吐 / 显存 / 单 iter 时间多轴排序。每行点击下钻到该策略的完整时间线。

### Diff
两个策略并列时间线 + 算子级差异表（按 critical-path 贡献排序），直观展示"加速来自哪里"。

---

## 7. 不确定性可视化
- 主指标显示 P50 + P50→P95 区间条
- confidence=low 字段名加红色提示
- 报告底部"敏感字段清单"：列出对当前结果影响最大的低置信度参数

---

## 8. 技术实现
- 数据接口：与 `simulator.SimulationResult.timeline` 直接对接
- 前端：Plotly + Dash；可降级为静态 matplotlib 输出
- 大事件量（10⁵+）：时间线图按需加载，默认折叠到 GPU 层级
- 报告模板放 `visualization/templates/`，支持自定义品牌
