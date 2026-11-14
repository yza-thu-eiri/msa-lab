# P3-C04 S05 · Stage B2 G2 Preparation Report

## 结论

`READY_FOR_SEPARATE_G2_AUTHORIZATION`

本轮只完成 CPU-only 工程准备与 plan-only 验证，没有 import PyTorch/Triton/CUDA binding，没有创建 CUDA Context，也没有运行 Benchmark、JIT、NCU target、NSYS target 或 Graph Replay。

## Timing 合同修复

`benchmark_isolated_suite.py` 的真实顶层 Summary 使用 `objects.<name>.sample_count`，旧 validator 只接受顶层 `sample_count`。新合同同时接受：

1. 单对象 Summary 的顶层 `sample_count`；
2. Suite Summary 的非空 `objects` map，并逐对象要求正整数 `sample_count`。

回归测试直接只读解析历史 `stage_a_20261113_231843_isolated_zsMGin/results/summary.json`，确认五对象共 300 samples；再从同一真实内容构造单对象临时 scene，validator 确认 Main 60 samples 和对象身份。历史文件 mtime 保持不变。

## NCU 定向 Profile

本机 `/home/ziang/.local/bin/ncu` 版本为 2025.1.1.0。`ncu --list-sections` 实际列出 24 个 identifier，G2 固定选择其中八个：

- `LaunchStats`
- `Occupancy`
- `SchedulerStats`
- `WarpStateStats`
- `InstructionStats`
- `ComputeWorkloadAnalysis`
- `MemoryWorkloadAnalysis`
- `SpeedOfLight`

计划命令逐个使用 `--section`，不使用 `--set full`。NCU raw CSV 回读必须包含目标 Kernel 名与正整数 `profiler__replayer_passes`；details 必须观察到八个 section 的 display name。缺 section 会标记为 silent metric reduction 并使 validation FAIL。

## 高开销安全边界

- 一次命令只执行一个固定 task；没有批量 G2 execute 入口。
- checkout 级非阻塞文件锁拒绝并发 G2 任务。
- 任何 target、post-export 或 validation 失败均以非零退出；不重试、不删除现场、不继续其它 task。
- 完整 `command.txt`、合并 stdout/stderr、exit code、source identity、environment、raw report、derived export 和 validation 都保留。
- 执行前至少需要 8 GiB 可用空间；NCU report 上限 2 GiB，NSYS report 上限 1 GiB。大小越界 fail-closed，文件不删除。
- NCU 实际 Replay Pass 从 raw CSV 保存，不用预计值替代；section 缺失不静默接受。

## NSYS SQLite 派生摘要

`nsys_export.py` 以 SQLite read-only URI 打开报告并执行 `quick_check`，保留原生 `.nsys-rep` 与 `.sqlite`。派生目录包含：

- `kernels.csv`：实际 Kernel、Graph/Node ID、start/end/duration、Stream、launch/resource 字段；
- `graph_nodes.csv`：Graph/Node 创建事件与身份；
- `nvtx_ranges.csv`：NVTX 名称与时间边界；
- `diagnostics.csv`：采集诊断与 severity；
- `summary.json`：Kernel/Graph/Node/Stream/NVTX 身份、时间范围、row counts 与 dropped/lost-event 诊断索引。

Mock SQLite 覆盖导出与损坏/缺字段验收；另以 G1 真实 SQLite 在临时目录完成只读导出回归，不修改历史 raw evidence。

## G2 固定矩阵

| Task ID | 工具 | 对象 | N | Ksel |
|---|---|---|---:|---:|
| `main-n8192-k8` | NCU directed | Main | 8192 | 8 |
| `main-n8192-k32` | NCU directed | Main | 8192 | 32 |
| `selection-n8192-k32` | NCU directed | Selection | 8192 | 32 |
| `index-n8192-k8` | NCU directed | Index | 8192 | 8 |
| `dense-n8192` | NCU directed | Dense Flash | 8192 | 8（占位 geometry；Dense 不消费 Ksel） |
| `joint-n8192-k32-nsys` | NSYS | Joint Graph | 8192 | 32 |

推荐获得单独授权后的首个实测命令：

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh \
  g2-task main-n8192-k8 --acknowledge-g2
```

理由：G1 已验证 Main Kernel 的实际 filter 与报告链路；N8192/K8 是当前理论名义工作量与实测端到端倍率差距最明显的代表 case。先观察其真实 Replay Pass、报告大小、warnings 和完整性，再决定是否继续第二项。

## 风险

- 八个定向 sections 仍可能产生显著 replay 次数与运行时间；Preparation 无法 CPU-only 预测准确 pass 数。
- `--cache-control all` 会改变每次 replay 的缓存条件；NCU duration 不是 Hot Graph Benchmark latency。
- N8192/K32 Selection 可能因 Kernel 时间和 replay 数产生最长 NCU 任务，应后于首个 Main/K8 审查。
- Dense vendor kernel 名受 PyTorch/CUDA build 影响；现有 regex 必须由真实报告再次确认，不能用 Main G1 结果代替。
- NSYS Node trace 是 software-instrumented，存在明显 tracing overhead；只用于时间线/身份，不用于替代 GPU Event latency。
- Joint NCU Graph、Cache Control 对照、Source/SASS correlation 仍为 Optional `NOT_READY`，不属于本轮 G2 六任务。

## CPU-only 验证结果

- `.venv/bin/python -m unittest ...`：26/26 PASS，覆盖真实历史 Suite Summary、NCU section/Replay Pass/metric-reduction 警告、单任务锁、失败停止、报告大小与 NSYS mock 导出。
- `run_preflight.py`：PASS；61 个 enabled plans、历史 Timing 30/30、六个 G2 plans、本机 24 个 NCU section 中八个 required 全部存在、四个 Optional `NOT_READY`、`gpu_actions_executed=0`。
- `g2-plan`：只生成六条独立命令；五条 NCU 命令各含八个 `--section`，均不含 `--set full`；没有执行入口被触发。
- `py_compile`、`bash -n`、四份 JSON 解析与 `git diff --check`：PASS。
- G1 真实 NSYS SQLite 只读临时导出：3 个 Kernel rows、3 个 Graph-node rows、1 个 NVTX range、14 条 diagnostics；恢复 `sparse_main_forward_kernel`、Graph 2、Node 8589934592、Stream 7、NVTX `b2/main/n1024/k8`，源 SQLite SHA-256 与 mtime 保持不变。
