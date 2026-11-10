# P3-C03 S05 Timing Validation

## 测量目的与边界

本实验补齐 `main (N=1024)` 与 `n2048 (N=2048)` 上 Index BK64/BK128、Selection 4W、
Joint BK64/BK128 的严格配对计时。它只复用既有 S03/S04 Kernel，不修改 Kernel、P2
Reference、正确性标准、课程状态或 Gate。

两种计时模式的含义不同：

- `normal_event`：CUDA Event 包围 Python 循环，循环逐次提交 200 次普通 Triton launch；
  Event 结果除以 200。该区间可能包含 GPU stream 等待 CPU 继续供给 launch 的空档，不能称为
  纯 Kernel 执行时间。
- `cuda_graph_amortized`：先在 Graph 中捕获 200 次逻辑调用，计时时只做一次 Graph replay，
  Event 结果除以 200。Joint 的每次逻辑调用都依次记录 `Index → Selection`，Selection 消费
  同一次 Index 写出的 Midx；Replay 期间没有 Python Kernel launch 循环。

每个 case 运行 3 轮，每轮每个对象/模式 50 个样本；10 个对象/模式组合在同轮内交错测量并
轮换首对象。每个 case 因而保存 1,500 行 raw sample，两个 case 合计 3,000 行。Normal 与
Graph 的差值只能描述两个测量边界的可观测差异，不能直接认定为精确的 CPU Launch 开销。
本轮没有新增 Host Wall 或 NCU Replay 数据：Host Wall 是 CPU 计时器包围 API 与同步的端到端
边界；NCU Replay 是 profiler 重放边界，两者都不能与这里的 CUDA Event 数值混用。旧 S05
证据继续保留在原报告和原始目录中。

## 实现与执行命令

测量脚本：`runs/p3_c03_s05_performance/benchmark_timing_validation.py`。薄 wrapper 保存命令、
环境、运行前后 `nvidia-smi`、源码快照、完整日志和退出码：
`runs/p3_c03_s05_performance/run_timing_validation.sh`。

正式运行使用提交 `7b9adea9026238130aaf3af8f5cb78a2146793a8` 中的脚本：

```bash
runs/p3_c03_s05_performance/run_timing_validation.sh \
  --case all \
  --rounds 3 \
  --samples 50 \
  --normal-repeats 200 \
  --graph-repeats 200 \
  --capture-warmup 20 \
  --round-warmup-cycles 5
```

环境为 WSL2、RTX A4000 16 GB / SM86、driver 572.16、CUDA runtime 12.8、
PyTorch 2.11.0+cu128、Triton 3.6.0。运行前查询为约 670 MiB 显存、P8、低 GPU 利用率，
`nvidia-smi` 未列出计算进程；运行后为 P0。完整快照以 raw run 中的 `environment.txt` 为准。

## Correctness

`main` 和 `n2048` 的 Normal 与 Graph 五个对象全部通过：

- Index BK64/BK128 与冻结 P2 Index 保持既有 `rtol=atol=2e-2` 合同，最大有限绝对误差
  分别为 `0.0008118153` 和 `0.0008150339`，无 NaN。
- Selection 4W 与 Joint BK64/BK128 的 metadata 均在对应同一份 Triton Midx 上与冻结 P2
  Selection 精确一致，`mismatch_rows=0`。

## 正式数值

下表使用三轮合并后的 150 个样本，单位均为 µs/逻辑调用，顺序为 `P10 / Median / P90`。

### Main（N=1024）

| 对象 | Normal Event | CUDA Graph amortized |
|---|---:|---:|
| Index BK64 | 18.093 / 25.459 / 36.500 | 16.318 / 17.114 / 19.047 |
| Index BK128 | 16.055 / 19.450 / 35.347 | 13.859 / 14.402 / 15.970 |
| Selection 4W | 14.912 / 22.348 / 36.727 | 2.794 / 2.933 / 3.118 |
| Joint BK64 + Selection 4W | 31.210 / 52.654 / 71.336 | 19.194 / 20.040 / 21.616 |
| Joint BK128 + Selection 4W | 30.549 / 48.687 / 67.028 | 16.732 / 17.449 / 18.937 |

### N2048（N=2048）

| 对象 | Normal Event | CUDA Graph amortized |
|---|---:|---:|
| Index BK64 | 73.103 / 74.864 / 77.686 | 72.202 / 73.646 / 76.385 |
| Index BK128 | 60.526 / 61.757 / 64.757 | 59.399 / 60.759 / 63.871 |
| Selection 4W | 15.297 / 20.746 / 37.332 | 8.795 / 8.950 / 9.146 |
| Joint BK64 + Selection 4W | 86.427 / 88.931 / 91.655 | 77.539 / 81.987 / 85.555 |
| Joint BK128 + Selection 4W | 68.567 / 70.151 / 72.765 | 65.125 / 66.719 / 69.301 |

三轮逐轮结果保存在 `summary.csv`，没有只保留合并统计。每行 raw sample 还记录 `round`、
`sample`、轮换后的 `order_position`、mode、object、repeats 与单次摊销时间，因此配对关系可复查。

## 原始结果入口

正式 run：`runs/p3_c03_s05_performance/timing_validation_20261110_174300/`

- `raw_results.json`：完整环境、正确性、shape/grid、计时合同和 3,000 个 raw samples。
- `summary.csv`：每轮 50 样本及三轮合并统计。
- `commands.txt`：完整启动命令。
- `environment.txt`：Git、软件环境及运行前后 GPU 状态。
- `run.log` / `exit_code.txt`：完整 stdout/stderr 与 exit code 0。
- `*.snapshot`：实际测量脚本、旧 Benchmark、S03 和 S04 源码快照。

提交前诊断 run `timing_validation_20261110_174012/` 同样保留；其 Git HEAD 尚未包含新增脚本，
因此另有 `diagnostic_provenance.txt` 和源码快照，不能替代上述正式 run。

## 数据质量、异常与未解决问题

- 正式 run 的 Graph 三轮分布明显窄于 main Normal Event；main Normal Event 的中位数和 P90
  在本次正式复跑中也明显高于提交前诊断 run。这是旧 Normal 边界容易受供给空档或设备状态
  影响的实际证据，但本实验没有证明唯一原因。
- N2048 Normal Index/Joint 相对稳定，Selection 仍有较宽上尾；Graph Selection 分布较窄。
  不同模式的差值没有被解释为精确的 CPU Launch 成本。
- 新 main Graph BK128 的 Index/Selection/Joint 中位数为 `14.402 / 2.933 / 17.449 µs`；
  旧 run 为 `17.033 / 2.699 / 19.351 µs`。两次采集的重复数、交错集合和设备状态不同，只能
  作为历史对照，不能混成同一受控分布。
- 本机 PATH 中没有 `nsys`，所以未生成 Nsight Systems timeline；原因记录在
  `nsys_status.txt`。未安装新工具，也未重复 NCU。
- 本报告只固定证据和测量边界，不替 learner 完成进一步性能归因，不关闭 C03 Gate。
