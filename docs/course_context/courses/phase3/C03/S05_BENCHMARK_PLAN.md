# P3-C03 S05 Benchmark 计划

## 测量问题

本轮只观测已经通过 correctness 的 S03 Index BlockMax 与 S04 Selection，不改 Kernel 算法。
目标是把下面四种边界分开：

1. `Index`：预分配 `Midx` 后的一次 S03 Kernel launch。
2. `Selection`：固定 `Midx`、预分配 metadata 后的一次 S04 Kernel launch。
3. `Joint`：同一 CUDA stream 上连续发射 S03 与 S04；必须单独计时。
4. `P2 Reference`：冻结 PyTorch Index + Selection callable；保留其内部 materialization、分配和多算子调度。

## 固定输入与 Case

| case | B | N | Hkv | didx | block_size | k_sel | seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast_only | 1 | 9 | 2 | 32 | 4 | 3 | 20261108 |
| main | 1 | 1024 | 4 | 32 | 64 | 8 | 20261105 |
| n2048 | 1 | 2048 | 4 | 32 | 64 | 8 | 20261109 |

所有方案共享同一份 FP16 `Qidx/Kidx`。S03 输出为 FP32 `Midx`。`BLOCK_M=16`、
`num_warps=4` 固定；Index 只比较已验证的 `BLOCK_K=64/128`。Selection 首先以
`num_warps=4` 为基线；只有其占 Joint 的比例值得分析时才保留 4/8-Warp 对照。

## Correctness 先行

- 每个 Index 变体与冻结 P2 Index 使用既有 `rtol=atol=2e-2` 对照，并检查无 NaN。
- 每个 Selection 变体在同一份 Triton `Midx` 上与冻结 P2 Selection 精确对照。
- Joint 的 Selection correctness 仍按“同一 Midx”判断；S03 FP32 与 P2 FP16 producer
  的跨路径支持集合差异单独统计，不错误归因给 Selection。

## 计时口径

- `kernel_event`：输出预分配、输入固定，JIT 与 warmup 在计时前完成；每个对象保存 50 个
  CUDA Event 原始样本。六个 Triton 对象按轮次交错采样，每个样本包含 200 次正常 launch
  并报告单次平均值；P2 每个样本包含 20 次 callable。最后报告 median/P10/P90。它排除
  Python 计时器和显式同步的 wall time，
  但仍包含正常 CUDA launch 对 GPU 时间线的影响。
- `host_wall`：现有 Host API 每次自行分配输出，`perf_counter` 包围 callable 与
  `torch.cuda.synchronize()`；保存 30 个样本。P2 结果只能和这一明确口径一起解释。
- `cuda_graph`：只用于主场景的微秒级 Triton 路径交叉验证；每张 Graph 内重复 20 次，
  每次 replay 的 Event 时间除以 20。它是 launch-amortized 边界，不替代正常 Event。
- NCU replay duration 只用于 profiler 归因，不进入上述 timing 分布。

## Profiler 假设与采集

先由 CUDA Event 决定重点，再采集少量代表性配置。初始假设是：

- Index 的 Q×K 点积与多 CTA 数量可能主导 Joint；`BLOCK_K=128` 减少 Grid，但可能增加
  每个 Program 的资源和无效/重复物理工作。
- Selection 可能由重复 argmax/sort 的片上指令与 launch 固定成本共同决定；4/8-Warp
  只有在 Event 显示成本有意义时比较。
- `Midx` 逻辑字节量很小，不等于实际 L1/L2/DRAM 流量；是否值得融合必须结合时间和 NCU。

NCU 优先复用 C02 S05 的 LaunchStats、Occupancy、SpeedOfLight、SchedulerStats、
WarpStateStats、InstructionStats 与 MemoryWorkloadAnalysis，保留 `.ncu-rep`、CSV、details、
命令和失败输出。

## 完成边界

S05 可以形成 Gate 准备材料，但不能代替 learner 对成本归因的解释，也不能自动关闭 C03。
