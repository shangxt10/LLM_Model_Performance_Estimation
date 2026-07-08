# `llmperf` — LLM 训练性能仿真器

**Analytical-roofline simulator** for estimating LLM training performance on GPU / Ascend clusters — 不实际跑训练，秒级算出 MFU / HFU / MBU、iter_time、瓶颈类别、显存占用。

针对超大模型（DeepSeek-V3/V3.2/V4 系列，37-671B params）和大集群（H800 ×2048 / Atlas 950DT ×8192 等）的 **decision support tool**：选型、调参、采购建模一站式覆盖。

[![Latest Release](https://img.shields.io/github/v/release/ai-v5/LLM_Model_Performance_Estimation?include_prereleases)](https://github.com/ai-v5/LLM_Model_Performance_Estimation/releases/latest)

---

## 🎯 这是个什么工具，能用来做什么

| 场景 | 用法 |
|---|---|
| 🔬 **采购评估** | 同一个 DSV3 模型在 H800 / B300 / Atlas 950DT / Atlas 960 上分别能跑多少 MFU？ |
| ⚙️ **策略调优** | 给定 (model, cluster)，多维 sweep (pp × zero × recompute × tp × offload × HSDP × MBS) 找最优策略 |
| 📊 **MFU 拆解** | 模型每个模块（Embedding / Dense / MoE / LM head）对全局 MFU 的贡献？哪个算子是 bottleneck？ |
| 🧠 **算子建模** | 每个算子的 shape / FLOPs / duration / MFU / MBU 单独看；区分 matmul / vector / comm / 融合算子 |
| 🕐 **时间轴可视化** | DualPipe / 1F1B / ZB-1P / ZB-2P 调度的 fwd / bwd / comm 时间轴 + bubble / straggler / HBM 抢占分解 |
| 📡 **通信建模** | 多 tier 拓扑（intra_package / switch_64 / superpod_1024 / IB）的 AllReduce / AlltoAll / AllGather / ReduceScatter 算法选择 + 带宽利用率 |
| 💾 **显存评估** | 参数 / 梯度 / 优化器 state / 激活 / KV cache / 通信缓冲分解；ZeRO-1/2/3 + HSDP + activation offload |

**与实测对照**：DSV3 paper H800×2048 报告 FP8 MFU ~33-34%，simulator 跑 BF16 36%（peak ratio 修正后吻合 paper）。

---

## ✨ 核心功能

### 1. 算子级 Roofline 建模

支持 16 种算子类，分四档建模：

| 类别 | 算子 | 流水 / utilization |
|---|---|---|
| **Matmul (Tensor Core)** | gemm, lm_head, flash_attn, mla_attn | 平台特定 util table（H100/H800/B200/B300 = 0.70；Atlas 950DT cube = 0.95, FA = 0.85） |
| **Vector (CUDA core)** | rmsnorm, swiglu, rope, add, mul, loss, embedding | memory-bound roofline，util 0.50-0.85 |
| **MoE 专用** | moe_router (sigmoid / softmax), moe_dispatch, moe_combine, moe_alltoall_compute | 含 **moe_imbalance** 不均衡建模（默认 0.20） |
| **Optimizer** | AdamW, Muon (Newton-Schulz) | 区分 cube / vector 路径 |
| **反向独立建模** | gemm bwd × 2.0、flash_attn bwd × 2.5、**FAG (FA bwd) util 独立**（Ascend 950/960 = 0.6） | 加上 `backward_factor` + per-op MFU 拆 fwd/bwd |

### 2. 并行策略

- **DP / TP / PP / EP / CP** 全部独立 component 化（`attn_tp` / `moe_tp` / `moe_ep` / `dense_ffn_tp` / `moe_shared_tp`）
- **ZeRO 1/2/3 + HSDP**（自动按 cluster topology 选 group_size）
- **PP schedules**：1F1B / interleaved 1F1B / ZB-1P / ZB-2P / DualPipe（DeepSeek V3）/ GPipe
- **Recompute**：none / selective / sublayer (DSV3 §3.5) / full / fine_grained
- **Activation offload**（CPU pinned memory，PCIe 真实 BW 建模）

### 3. 通信建模

- **多 tier 拓扑**：intra_package (NVLink/HBM) / intra_node / switch_64 / superpod_1024 / IB
- **算法选择**：ring / RHD / NVLS / 2-tier hier / naive，按算法实际带宽利用率打折
- **Vendor 偏好**：NCCL > HCCL > generic，做 tiebreaker
- **流水重叠**：cube ∥ FA ∥ vector ∥ comm；DualPipe 双向流水 + B/W stuffing

### 4. 系统级修正

iter_time 不仅是 compute + comm：
- **PP bubble**（与 schedule 相关）
- **Straggler tax**（按 log10(n_gpus) scale）
- **HBM 带宽抢占**（comm vs compute 同时占用）
- **Kernel launch overhead**（host-side dispatch ~5μs/op）

DSV3 × Ascend_950DT_8192 典型分布：bubble ≈ 0%, straggler ≈ 8%, HBM ≈ 1%, kernel launch ≈ 1%；总 overhead ~10% iter_time。

### 4b. 仿真路径：v2（DAG）唯一活跃，v1（hide-ratio）已弃用

**Phase 1（2026-05）起 v2 DAG 仿真器为唯一活跃路径**：CLI 与 dashboard 默认都走
`v2_latest`（`DEFAULT_VERSION`，见 `llmperf/core/simulator_versions.py`）。显式
`simulator_version: "v1"` **直接报错**（v1 已移出 `KNOWN_VERSIONS`，`resolve_version`
不再认）。v1（曾在 `core/simulator.py` 的 hide-ratio 模型）已于 Phase 2 物理删除。

**v2（唯一活跃）= `simulator_dag.py` + `outer_schedule.py`** 的关键特征：**事件驱动 DAG**
（overlap 从多 stream 并发**涌现**、不乘 hide-ratio 系数）、inner（单 stage 单 mb DAG）+
outer（1F1B/ZB/DualPipe 闭式）两层解耦、可选 per-tensor MemoryObject lifecycle（FSDP 显存更精确）。

> 历史备注：v1 = `simulator.py` 的分阶段 hide-ratio 解析模型（通信重叠用静态系数近似、单层流水公式、
> aggregate bytes 显存），已于 Phase 2 物理删除、仅存于 git 历史。

> 物理原理详见 [`doc/modeling/simulator.md`](doc/modeling/simulator.md)（§1 v2 DAG 架构，§2–§3 显存 / FSDP）。

### 5. Dashboard（11 个 tab，分 3 组）

单一前端 `llmperf/dashboards/`（`llmperf-dashboard` 启动），走 **v2** DAG 仿真器
（`_runtime` 注入 contention / lifecycle 等 dashboard 默认）。Phase 1 已删除旧 v1 前端、
把原 `dashboards_v2/` 改名为 `dashboards/`，全仓只剩这一套 UI。

**📊 汇总展示**
- 🏆 **模型 × 集群总览**：全集群矩阵对比（auto-best 策略）

**🔧 模型 × 集群 仿真运行**（单一 model × cluster × strategy 跑完整结果）
- 🧮 **仿真器**：iter_time / MFU / 瓶颈类别 / 完整指标
- 💾 **显存分解**：参数 / 梯度 / 优化器 state / 激活 / 通信缓冲细分
- 📡 **通信分解**：tier × collective × 算法选择
- 🕐 **Timeline**：fwd / bwd / comm 多 stream 时间轴 + bubble / straggler / HBM 抢占分解
- 📊 **算子利用率**：每算子 MFU / MBU / CBU 排序
- 🧬 **模型分解**：按模块拆 MFU 贡献 + fwd/bwd 拆分 + 算子调用图（viz.js 缩放）

**📖 静态展示**（与 strategy 无关的模型 / 集群 / 算子 / 通信参考）
- 📊 **模型对比** / 📊 **集群对比**：多选对比表（只选 1 个即单点详情）
- 🟦 **算子建模** / 🔴 **通信建模**：算子 roofline / 通信算法静态曲线

> 旧版 README 列的「策略矩阵 / 策略扫描 / PP 调度对比 / 集群对比拆解」四个 tab 已于
> 2026-05 按反馈下线（底层 `.py` 仍保留，可单独 `streamlit run` 接回）。

### 6. CLI 工具

- `llmperf run --config xxx.yaml` — 单次仿真
- `llmperf-dashboard` — 启动 streamlit dashboard
- `llmperf-export-html` — 导出整套静态 HTML 报告（无需 streamlit，可离线分发）

### 7. 支持的模型 / 集群

**模型**（registry in `llmperf/configs/model_configs.py`）：
- DeepSeek: DeepSeekV3-Paper / -BF16, DeepSeekV3.2-Exp, DeepSeekV4-Flash-Paper / -BF16, DeepSeekV4-Pro-Paper / -BF16
- 其它: GLM-5.1, Kimi-K2.6, fake-kimi-10T（10T 超大模型压测桩）
- `-Paper` = 复现 paper 配置（含 FP8 口径），`-BF16` = BF16 变体

**集群**（17 个，registry in `llmperf/configs/cluster_configs.py`）：
- NVIDIA: NV_H800_IB_2048, NV_H800_IB_8192, NV_H200_IB_8192, NV_B300_IB_8192
- Atlas A3: Ascend_A3_384, Ascend_A3_8064
- Atlas 950DT: _1024 / _8192 / _144G_8192 / -DY_8192
- Atlas 950PR: _8192_378T / _8192_432T / _SRV16_8192_378T / _SRV16_8192_432T
- Atlas 960: POD72_9T0_270G / POD72_2T4_192G
- 其它: HWJ_690_8192

---

## 📦 安装

### 方式 1：从 Release 直接装 wheel（推荐）

任何装了 Python 3.10+ 的机器：

```bash
# 最新 release 的 wheel（每次新 release 自动构建）
pip install https://github.com/ai-v5/LLM_Model_Performance_Estimation/releases/download/v0.1.0-202605191032/llmperf-0.1.0-202605191032-py3-none-any.whl

# 或先去 https://github.com/ai-v5/LLM_Model_Performance_Estimation/releases/latest 看最新 tag 替换
```

依赖（自动装）：numpy ≥1.26, scipy ≥1.12, pydantic ≥2.6, click, plotly, streamlit (1.32-1.49)。

### 方式 2：从源码 build + install

```bash
git clone git@github.com:ai-v5/LLM_Model_Performance_Estimation.git
cd LLM_Model_Performance_Estimation
pip install -e .                  # editable，方便改代码
# 或 build wheel
pip install build
python -m build --wheel
pip install dist/llmperf-0.1.0-py3-none-any.whl
```

### 方式 3：开发模式（uv）

```bash
uv sync --extra dev               # 装运行依赖 + pytest / ruff / mypy
uv run pytest                     # 跑测试（680 unit + 15 golden + 5 perf）
```

---

## 🚀 启动

### Dashboard（浏览器交互）

```bash
llmperf-dashboard
# 浏览器自动打开 http://localhost:8501（走 v2 DAG 仿真器，唯一活跃路径）
# 换端口：llmperf-dashboard --server.port 8600
```

如果终端提示 `llmperf-dashboard: command not found`（多见于装 wheel 后 Python `Scripts/` 没加入 PATH 的环境），可改用等价的 module 启动方式 —— 不依赖任何 bin 入口：

```bash
python -m llmperf.cli.dashboard
# 换端口：python -m llmperf.cli.dashboard --server.port 8600
```

> 同理 CLI 也可以用 `python -m llmperf.cli.run --config examples/xxx.yaml` 跑。

侧边栏选 model + cluster + strategy（auto-pick / 手动），右侧切 11 个 tab 看不同维度。

**Windows 用户**：双击 `restart_dashboard.bat`（自动 kill 旧进程 + 重启，方便改代码后刷新）。

### CLI — 跑单个 YAML 配置

```bash
llmperf run --config examples/deepseekv3_h800x2048.yaml
```

输出 iter_time / MFU(BF16/FP8) / 6N MFU / MBU / tokens/sec / 瓶颈类别 / 显存 / 通信分解。

预置 yaml 在 [`examples/`](examples/)：DeepSeek V3 paper config、Llama-3-8B golden case 等。

### Python API

```python
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.core.strategy_search import auto_pick_best

# 多维 sweep 找最优策略（跟 dashboard 同一套算法）
res = auto_pick_best(
    MODEL_REGISTRY["DeepSeekV3-Paper"],
    CLUSTER_REGISTRY["Ascend_950DT_8192"],
    seq_len=4096,
    # 可选：覆写模型属性（如不均衡度）
    model_overrides={"moe_imbalance": 0.20},
)
print(res.rationale)               # "auto-best pp=1 z=3 rc=sel ✓ (MFU=67.87%)"
print(f"MFU = {res.metrics.mfu*100:.2f}%")
print(f"iter = {res.sim_result.iter_time*1000:.2f} ms")
print(f"candidates: {res.candidates_summary}")
```

### 离线 HTML 报告（无需 streamlit）

```bash
llmperf-export-html --offline                                    # 默认全量
llmperf-export-html --models DeepSeekV3 --clusters NV_H800_IB_2048  # 限定子集
# 输出 output/html/index.html，打开浏览器看
```

---

## 🏗️ 项目架构

```
llmperf/
├── configs/                   # 注册表 + schema
│   ├── model_configs.py       # MODEL_REGISTRY: DSV3, DSV3.2-Exp, V4-Flash, V4-Pro
│   ├── cluster_configs.py     # CLUSTER_REGISTRY: 17 个 GPU/Ascend 集群
│   ├── parallel_configs.py    # ParallelStrategy schema
│   └── autopick_candidates.py # auto-pick sweep 的候选枚举
├── models/                    # 物理建模（无状态算子/通信/显存公式）
│   ├── op_model.py            # 算子级 roofline (gemm/fa/mla_attn/rmsnorm/...)
│   ├── memory_model.py        # 显存分解（param+grad+optim+activation+buffer）
│   ├── comm_model.py          # 通信带宽 + collective 算法选择
│   └── comm_breakdown.py      # 通信按 tier × 算法分解
├── core/                      # 仿真器引擎
│   ├── compute_graph.py       # 模型 → 算子图（fwd + bwd mirror，v1 用；v2 走 compute_graph_v2）
│   ├── compute_graph_v2.py    # v2: per-layer DAG 节点 + 依赖边
│   ├── simulator.py           # ⚠️ v1 仿真器（hide-ratio，已弃用、不可达；Phase 2 删）
│   ├── sim_result.py          # TimelineEntry / SimulationResult schema（v1/v2 共用）
│   ├── simulator_dag.py       # v2 仿真器（事件驱动 DAG，多 stream，可选 HBM 争抢）
│   ├── outer_schedule.py      # v2 inner/outer 两层调度（PP bubble 闭式公式）
│   ├── resource_pool.py       # v2 资源池（stream 占用 / HBM fair-share）
│   ├── memory_object.py       # v2 per-tensor MemoryObject lifecycle（FSDP 显存）
│   ├── dag_types.py           # DAG 节点 / ResourceDemand 类型
│   ├── simulator_versions.py  # 版本路由（v2_latest 唯一活跃；v1 报错）
│   ├── parallel_mapper.py     # strategy → 每 stage 的 graph + 通信注入
│   ├── rank_placement.py      # rank → 拓扑 tier 放置
│   ├── strategy_search.py     # auto_pick + auto_pick_best (multi-dim sweep)
│   └── strategy_validator.py
├── metrics/                   # 指标
│   ├── mfu.py                 # MFU / HFU / 6N MFU / MBU
│   └── bottleneck.py          # 瓶颈类别分类
├── dashboards/                # Streamlit UI（走 v2 DAG 仿真器；Phase 1 由 dashboards_v2 改名）
│   ├── app.py                 # 顶层 nav (11 tabs / 3 组)
│   ├── _runtime.py            # 注入 v2_latest + contention/lifecycle dashboard 默认
│   ├── overview.py / simulator.py / memory.py / timeline.py / ...
│   └── common.py              # 共享 sidebar
└── cli/                       # 入口
    ├── run.py                 # llmperf run (默认 v2_latest；--simulator-version v1 报错)
    ├── dashboard.py           # llmperf-dashboard (启 dashboards/ = v2)
    └── export_html.py         # llmperf-export-html
```

详细文档在 [`doc/`](doc/README.md) 目录 (含中文入门 [`doc/仿真原理.md`](doc/仿真原理.md) +
设计 specs 子目录 `overview/` / `modeling/` / `configs/` / `calibration/` /
`dashboards/` / `roadmap/`)。

---

## 🧪 开发

```bash
uv sync --extra dev
uv run pytest                          # 全部 680 unit tests (+15 golden +5 perf)
uv run pytest tests/unit/test_*.py -v  # verbose 模式
uv run ruff check llmperf/             # lint
uv run mypy llmperf/                   # type check
```

---

## 📈 Project status

| Milestone | Scope | Status |
|---|---|---|
| ✅ **M0** | 项目骨架，GEMM/FA/RMSNorm/SwiGLU/AdamW，Ring/RHD/DBT AllReduce，TP+DP only，单流水 simulator，Llama-3-8B golden | done |
| ✅ **M1** | MLA, MoE (routed + shared + capacity)，EP, AlltoAll, NVLS，1F1B PP，recompute，多流水 (TC/Vec/Comm)，P95 jitter，4 dashboards，DeepSeek-V3 H800×2048 smoke | done |
| ✅ **M2** | DualPipe / ZB-1P / ZB-2P，straggler + HBM contention，topology-aware auto-pick，8 dashboards (+ overview/simulator/strategy/sweep)，DSV3 tightened golden | done |
| ✅ **M2.5** | Vector op 全套补全，MFU 校正（matmul-only），FAG util 独立，moe_imbalance 建模，模型分解 dashboard，auto_pick_best 顶层 API | done |
| ✅ **M3** | Builtin calibration library + self-sufficient 模式，golden_runs CI（15 golden smoke），全链路 confidence | done |
| ✅ **M4 (v2 DAG)** | 事件驱动 DAG 仿真器 `simulator_dag.py` + inner/outer 两层调度 `outer_schedule.py`，overlap 从多 stream 涌现（不再用 hide-ratio 系数），dashboard 默认 `v2_latest` | done |
| ✅ **M4.5 (显存 lifecycle)** | per-tensor MemoryObject lifecycle + FSDP 显存精确建模（NCCL transient buffer / optim state / reshard_after_forward / backward_prefetch / multi-mb inflight scale） | done |
| ✅ **M4.6 (v2 唯一路径 · Phase 1)** | CLI + dashboard 默认全切 `v2_latest`，`simulator_version:"v1"` 报错；result schema 抽到 `sim_result.py`；v1 消费者（comm_breakdown / PP 阶梯）迁 v2；删旧 v1 dashboards、`dashboards_v2/`→`dashboards/`。v1 代码暂留弃用，Phase 2 物理删 | done |
| 🔄 M5 | FSDP-no-PP overlap 保真度（comm fair-share / prefetch channel 竞争 / grad-accum no_sync）—— 评估路线见 [`doc/roadmap/fsdp_no_pp_gaps.md`](doc/roadmap/fsdp_no_pp_gaps.md) | planned |

完整 roadmap 见 [`doc/roadmap/next_steps.md`](doc/roadmap/next_steps.md)。

---

## 🛠️ Release 流程

```bash
# 1. PR 合并到 main
gh pr merge <N> --merge

# 2. 打 tag（pattern: v0.1.0-YYYYMMDDHHMM Beijing time）
TS=$(TZ=Asia/Shanghai date +%Y%m%d%H%M)
git fetch && git tag -a "v0.1.0-$TS" origin/main -m "Release v0.1.0-$TS"
git push origin "v0.1.0-$TS"

# 3. 发 GitHub release（触发 .github/workflows/release.yml 自动 build + 上传 wheel）
gh release create "v0.1.0-$TS" --target main --title "..." --notes "..."
```

每次 release 自动有 `llmperf-0.1.0-YYYYMMDDHHMM-py3-none-any.whl` 附件。

---

## License

MIT.
