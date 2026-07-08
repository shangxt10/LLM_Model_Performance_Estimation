# 代码目录结构

```
LLM_Model_Performance_Estimation/
├── doc/                             # 文档目录（本目录, RR 修 2026-05-27 合并 design+doc）
├── README.md
├── pyproject.toml
├── configs/
│   ├── __init__.py
│   ├── model_configs.py             # 模型库（含 MLA/MoE/MTP，带 confidence）
│   ├── cluster_configs.py           # 集群库（含灵衢/NVLink Switch，带 confidence）
│   └── parallel_configs.py          # 并行策略预设
├── core/
│   ├── __init__.py
│   ├── compute_graph.py             # 计算图构建（fwd/bwd/recompute 节点）
│   ├── parallel_mapper.py           # 并行映射（TP/SP/CP/PP/EP/ZeRO）
│   ├── strategy_validator.py        # OOM / 拓扑 / 整除性等校验
│   ├── strategy_search.py           # 拓扑感知搜索剪枝
│   ├── simulator_dag.py             # v2 inner：单 stage 单 mb DAG 事件驱动
│   ├── outer_schedule.py            # v2 outer：跨 mb 调度（1F1B/ZB/DualPipe）
│   ├── sim_result.py                # SimulationResult / TimelineEntry schema
│   └── simulator_versions.py        # 版本路由（仅 v2_latest）
├── models/
│   ├── __init__.py
│   ├── op_model.py                  # 平滑 roofline + util(shape) + 反向
│   ├── attention/
│   │   ├── mha.py
│   │   ├── gqa.py
│   │   └── mla.py                   # MLA 独立模块
│   ├── moe.py                       # 共享/路由专家 + load balance
│   ├── comm_model.py                # Ring/RHD/DBT/NVLS + DualPipe 气泡 + a2a skew
│   └── memory_model.py              # master weight / 1F1B 峰值 / swap 折损
├── calibration/
│   ├── __init__.py
│   ├── builtin/                      # 随系统发布的基准库（self-sufficient mode 核心）
│   │   ├── manifest.yaml
│   │   ├── op_curves/                # h100_bf16_gemm.json 等
│   │   ├── comm_curves/              # nvlink4_allreduce.json 等
│   │   ├── pp_schedules/             # 1f1b/zb1p/dualpipe 拟合参数
│   │   └── golden_runs/              # 端到端锚点
│   ├── extrapolation.py              # 新硬件 / 新模型自适应外推
│   ├── trace_parser.py               # Nsight / torch.profiler / msprof / NCCL log
│   ├── shape_bucket.py
│   ├── db.py                         # 三层查询：user_overrides → builtin → analytical
│   └── fitter.py
├── dashboards/                       # 每个模块独立 web 调试页（v0.3）
│   ├── __init__.py
│   ├── common.py                     # 主题 / 颜色 / 公共组件
│   ├── op.py                         # 8501
│   ├── comm.py                       # 8502
│   ├── memory.py                     # 8503
│   ├── pp.py                         # 8504
│   ├── strategy.py                   # 8505
│   ├── simulator.py                  # 8506
│   ├── calibration.py                # 8507
│   ├── sweep.py                      # 8508
│   └── launch_all.sh                 # 一键拉起所有端口
├── metrics/
│   ├── __init__.py
│   ├── mfu.py                       # MFU / HFU / MBU
│   ├── throughput.py                # active vs total params
│   └── bottleneck.py                # 关键路径分析
├── visualization/
│   ├── __init__.py
│   ├── timeline_plot.py             # TC / Vec / Comm 三轨
│   ├── topology_plot.py             # 模型 ↔ GPU 映射
│   ├── roofline_plot.py             # 算子 roofline 散点
│   └── summary_report.py            # HTML / Markdown 报告
├── cli/
│   ├── __init__.py
│   ├── run.py                       # 单次仿真入口
│   ├── sweep.py                     # 多策略扫描
│   └── diff.py                      # 双策略对比
├── examples/
│   ├── deepseekv3_ascend950dt.yaml
│   ├── deepseekv3_h100nvl72.yaml
│   ├── llama3_70b_h100x8.yaml
│   └── qwen3_235b_h100x16.yaml
└── tests/
    ├── unit/                         # 算子 / 通信 / 显存公式单元测试
    ├── golden/                       # MFU 已知的回归用例
    └── calibration/                  # trace 解析与拟合测试
```

## 模块依赖（高层）
```
configs ──────────┐
                  ↓
core/strategy_validator ←─ models/{op,comm,memory}
                  ↓
core/parallel_mapper ←─── models/attention, models/moe
                  ↓
core/compute_graph
                  ↓
core/simulator ←──────── calibration（查询）
                  ↓
metrics + visualization
                  ↓
cli / examples
```
