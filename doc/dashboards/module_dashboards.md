# 模块独立可视化（Module Dashboards）设计

## 0. 目的
**每个核心模块拥有独立的 Web 调试 / 可视化页面**，使得：
1. 模块可以单独开发、单独测试、单独验证
2. 评审者能直接看到该模块在不同输入下的输出，不必跑全链路仿真
3. 校准与排错收敛速度更快（可视对比 builtin vs analytical vs user-override）
4. 与全链路报告（visualization.md）解耦——后者面向最终用户，前者面向开发者/评审

每个 dashboard 都是独立的 Streamlit / Dash 应用，端口分开。共享 `viz/common.py` 提供主题、颜色、组件库。

---

## 1. 模块仪表盘清单

| 模块 | 文件 | 端口 | 主要交互 |
|---|---|---|---|
| op_model | `dashboards/op.py` | 8501 | 输入 (op, shape, dtype, hw) → 输出 (FLOPs, mem, time, util)；roofline 散点 |
| comm_model | `dashboards/comm.py` | 8502 | 输入 (collective, M, n, link) → 各算法对比 + 时间曲线 |
| memory_model | `dashboards/memory.py` | 8503 | 输入 (model, strategy, cluster) → 显存堆叠条 + OOM/swap 标识 |
| pp_schedule | `dashboards/pp.py` | 8504 | 输入 (pp, m, recompute, schedule) → 气泡可视化 + 时间线 |
| parallel_strategy | `dashboards/strategy.py` | 8505 | 输入 (model, cluster) → 合法策略矩阵 + 显存预估 |
| simulator | `dashboards/simulator.py` | 8506 | 单 iter 完整时间线（与 visualization.md 一致） |
| calibration | `dashboards/calibration.py` | 8507 | 浏览 builtin 数据库 + diff user override + trace 上传/解析 |
| sweep | `dashboards/sweep.py` | 8508 | 多策略扫描 + Top-N 排名 + 平行坐标 |

启动入口：`python -m dashboards.<name>` 或 `dashboards/launch_all.sh` 同时拉起。

---

## 2. op_model dashboard 详细设计

### 输入面板（侧边栏）
```
[ Op class ]   下拉：gemm | flash_attn | dsa | sliding_attn | mla_attn |
                     rmsnorm | swiglu | embedding | optimizer
[ Hardware ]   下拉：从 cluster_configs 取所有 GPU 类型
[ Dtype ]      下拉：fp32 | bf16 | fp16 | fp8 | mxfp8 | mxfp4
[ Fused ]      checkbox

[ Shape inputs ] (按 op_class 动态变化)
  GEMM:        M, N, K (log slider)
  FlashAttn:   B, H, S, d_h, causal
  DSA:         B, H, S, d_h, index_topk
  Sliding:     B, H, S, W, d_h
  ...
```

### 输出面板（主区）
```
[ 标量 ]
  FLOPs         | 12.3 TFLOPs
  HBM bytes     | 4.5 GB
  arith_intensity (FLOP/byte) | 2730
  util          | 0.78  (来源：builtin H100 BF16)
  est. duration | 1.42 ms
  confidence    | high
  source        | builtin | extrapolated | analytical

[ Roofline plot ]
  X: arithmetic intensity (log)
  Y: throughput TFLOPS (log)
  ── 当前算子点（红）
  ── 同 op_class 内置 anchors（蓝）
  ── 硬件 roofline 折线（黑）

[ Util 曲面 ]
  3D 图：固定一维（如 K）后 util(M, N) 等高线
  叠加 builtin anchors

[ 对比表 ]
  分别用 user / builtin / extrapolated / analytical 计算结果，并列展示差值
```

### 验证用例
- 滑动 M 看 util 曲线是否符合"小 M 低 util"
- 切换 fp8/bf16 看 throughput 是否按峰值比例缩放
- 切换 hw 看是否近邻外推合理
- DSA：固定 S 看 index_topk 调小时 attention time 线性下降

---

## 3. comm_model dashboard

### 输入
```
[ Collective ]   allreduce | allgather | reducescatter | a2a | broadcast | p2p
[ Link ]         nvlink4 | nvlink5 | unifiedbus_v1 | unifiedbus_v2 |
                 ib_ndr | roce | pcie5
[ Msg size ]     log slider 1KB - 100GB
[ N ranks ]      slider 2 - 8192
[ Inter/Intra ]  toggle
```

### 输出
```
[ 算法对比表 ]
  Algorithm    | t_us    | bw_eff | applicable
  ring         | 142     | 350GB/s| ✓
  rhd          | 95      | 240GB/s| ✓
  dbt          | 78      | 320GB/s| ✓
  nvls         | 22      | 700GB/s| ✓ (M ≥ 4MB 才启用)
  → auto select: nvls

[ Time vs Msg size ]
  X: msg size, Y: t_us, 多算法叠加曲线

[ Time vs N ranks ]
  X: n, Y: t_us
```

### 验证用例
- 小 msg：rhd 应胜出（α 主导）
- 大 msg：nvls 应胜出（β 优势）
- 跨节点：dbt 应胜出（log n 优势）

---

## 4. memory_model dashboard

### 输入
```
[ Model ]                 下拉
[ Cluster ]               下拉
[ Strategy ]              dp/tp/pp/ep/sp/cp/zero/recompute 滑块
[ Microbatch / Global ]   数字
[ Seq len ]               滑块
[ AMP dtype ]             下拉
```

### 输出
```
[ 单卡显存堆叠条 ]
  ─ Param shard      | 24 GB
  ─ Grad shard       | 24 GB
  ─ Optim state      | 24 GB
  ─ Master weight    | 12 GB
  ─ Activation       | 36 GB
  ─ Comm buffer      |  4 GB
  ─ Fragmentation    |  3 GB
  ─ ───────────────────────
  total              | 127 / 144 GB (88%)
  状态：safe | swap | OOM

[ Stage 不均衡分布 ]
  Stage 0 (含 embedding):   132 GB
  Stage 1..n-1 (中间):      120 GB
  Stage n (含 lm_head):     138 GB

[ 改 strategy 滑块的实时联动 ]
```

### 验证
- ZeRO-3 应让 param 项缩小到 1/(dp*tp*ep)
- 开 SP 应让 activation 项 ÷ tp
- 切重计算模式应让 activation 项按比例缩小

---

## 5. pp_schedule dashboard

### 输入
```
pp_size          | slider 2-32
num_microbatches | slider 1-128
schedule         | gpipe | 1f1b | interleaved | zb1p | zb2p | dualpipe
recompute        | none | selective | full
t_fwd, t_bwd     | 单 microbatch 时间（合成或来自 op_model）
```

### 输出
```
[ 流水时间线甘特图 ]
  Y: stage, X: time
  色块：fwd（蓝）/ bwd_input（橙）/ bwd_weight（绿）/ p2p（红虚线）
  气泡区灰色阴影

[ 关键指标 ]
  total iter time     | 142 ms
  bubble ratio        | 23%
  in-flight microbatches peak | 4

[ 调度对比表 ]
  schedule    | iter_time | bubble% | mem_factor
  gpipe       | 168 ms    | 35%     | ×8
  1f1b        | 142 ms    | 23%     | ×4
  zb1p        | 128 ms    | 14%     | ×4
  dualpipe    | 118 ms    | 8%      | ×8
```

---

## 6. parallel_strategy dashboard

### 输入
```
model + cluster + (可选 fixed dims) + 搜索目标
```

### 输出
```
[ 合法策略矩阵 ]
  对每个 (tp, pp, ep, dp) 组合：
    cell 颜色：绿色 = safe，黄色 = swap，红色 = OOM，灰色 = topology illegal
    cell 数字：预测 MFU

[ 拓扑感知剪枝可视化 ]
  GPU 网格图（节点 → 卡）
  叠加 TP / PP / DP / EP 域颜色

[ Top-N 推荐 ]
  按 MFU / throughput / mem 多目标排序
```

---

## 7. simulator dashboard

复用 `visualization.md` 的全链路 5 轨时间线 + 拓扑图，作为完整端到端展示。每个事件可点击跳转到对应模块（op / comm）的 dashboard 查询详情，形成调试闭环。

---

## 8. calibration dashboard

### 浏览模式
```
[ Builtin DB 树 ]
  hw → dtype → op_class → shape_bucket → 曲线参数 + anchor 列表

[ 单条记录详情 ]
  曲线公式 + 拟合质量 + 数据来源链接
  diff: user_override vs builtin vs analytical 的预测对比

[ Trace 上传 ]
  上传 Nsight / torch / msprof 文件
  自动分桶 + 写 user_overrides/
  报告：覆盖了多少桶、最大 / 平均偏差
```

### 验证模式
跑 `golden_runs` 集合：
```
test                          | predicted | measured | error
llama3_70b_h100x8             | 51.0%     | 51.2%    | -0.4%
deepseekv3_h800x256           | 33.7%     | 34.2%    | -1.5%
gpt3_175b_a100x1024           | 43.5%     | 44.0%    | -1.1%
qwen3_235b_h100x16            | 47.3%     | 46.5%    | +1.7%
```

---

## 9. 公共组件（`dashboards/common.py`）

- 颜色主题：与 visualization.md 五轨色系对齐
- 模型/集群下拉：自动从 `configs/` 加载
- 单位格式化：`format_flops`, `format_bytes`, `format_time`
- 置信度徽章：high/medium/low 彩色 chip
- 来源徽章：user/builtin/extrapolated/analytical 彩色 chip
- 复用 plotly 图表组件：roofline、流水甘特、堆叠条、3D 等高线

---

## 10. 启动与部署

### 开发模式
```
pip install streamlit plotly
python -m dashboards.op            # 单模块
./dashboards/launch_all.sh         # 一次拉起全部端口
```

### 集成模式
所有 dashboard 嵌进一个总入口（FastAPI + iframe 或 Streamlit multipage app）：
```
http://localhost:8500/             # 总入口
  ├── /op         (8501 转发)
  ├── /comm       (8502 转发)
  ├── /memory     (8503 转发)
  └── ...
```

CI 中每个 dashboard 跑 smoke test：启动 → 访问根 URL → 断言无 5xx。

---

## 11. 设计纪律

- **每个 dashboard 必须能 standalone 跑**，不依赖其他模块的运行时实例
- **所有输入/输出尽量复用模型契约**（`op_model.estimate`、`comm_model.t_collective` 等），不在 dashboard 里重复实现公式
- **不引入新的真相源**——dashboard 只是查询与可视化，逻辑全在被调模块里
- **页面响应 < 200ms**（除 Trace 上传），便于交互调参
