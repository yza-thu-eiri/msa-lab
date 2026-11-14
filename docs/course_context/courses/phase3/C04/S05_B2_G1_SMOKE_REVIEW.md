# P3-C04 S05 · Stage B2 G1 GPU Smoke Review

## 结论

**G1 固定 N1024/K8 Main smoke：PASS。** 三个子进程都以 exit 0 结束，raw evidence 完整且可读取；Compile、NCU basic、NSYS 三条路径的目标身份和 G1 所需关键字段已经从实际产物回读确认。

这个结论只放行“证据可供 learner/独立审查”。它不自动启动 G2/G3，不改变 `CURRENT_STATE.md`，也不代表完成性能归因、Optional Profiling 或 C04 Chapter Gate。

## 执行基点与固定对象

- 执行 Git：`a458dea1737aebcf135bea6eedc707814e9dbefb`
- GPU：NVIDIA RTX A4000，SM86
- 固定 workload：`N=1024`、`Ksel=8`、`object=main`、`case=b2_n1024_k8_main`
- correctness SHA-256（三组相同）：`5fceb13e…`
- metadata snapshot SHA-256（三组相同）：`fadcd3e…`
- 六个 source snapshot SHA-256：均与执行 checkout 当前文件一致

原始目录：

1. `b2-20261114T062201.799931Z-compile-n1024-k8-main-default-35483ab4`
2. `b2-20261114T062250.072644Z-ncu-n1024-k8-main-default-498ec482`
3. `b2-20261114T062257.071836Z-nsys-n1024-k8-main-default-71f57e5b`

## 四层验收

| 模式 | 文件存在 | 报告可读取 | 目标身份已验证 | G1 关键字段已验证 |
|---|---|---|---|---|
| Compile | PASS | PASS | PASS | PASS |
| NCU basic | PASS | PASS | PASS | PASS |
| NSYS | PASS | PASS | PASS | PASS |

raw `validation.json` 保留 validator 当时的机器判定，不做事后改写。表中后两层的 PASS 来自本轮对原始编译产物、NCU CSV/details 和 NSYS SQLite 的只读回读。

## Compile 回读

- artifact index 共 28 个唯一条目；TTIR、TTGIR、LLVM IR、PTX、cubin 各 3 份，另有 metadata/source/launcher 等产物。
- 目标 Main 产物链完整；PTX target 为 `sm_86`，entry 为 `sparse_main_forward_kernel`，`.reqntid 128`。
- Triton metadata：`num_warps=4`、`num_ctas=1`、`num_stages=3`、dynamic shared memory `10752 B`。
- correctness 也编译 Index/Selection producer，因此目录中存在三个 Kernel 的编译产物是预期行为；Profiler range 的目标仍是 Main。

## NCU basic 回读

- `report.ncu-rep` 可由 NCU 导出；CSV 只有一个 Kernel data row，目标名为 `sparse_main_forward_kernel`。
- launch：grid `(4096,1,1)`、block `(128,1,1)`；registers/thread `64`；dynamic shared memory `10.752 KB/block`；8 profiler passes。
- basic 指标可读取：SM throughput `77.00%`、memory throughput `77.00%`、DRAM throughput `6.12%`、L1/TEX `77.89%`、L2 `41.17%`；theoretical occupancy `66.67%`、achieved occupancy `64.36%`。
- profiler duration `431.232 µs` 只描述 NCU replay 下本次 Kernel，不是正式 Benchmark latency，不能与 Hot Graph GPU Event 数值直接替换。
- NCU 给出 occupancy 受 registers/shared memory 限制的提示；这只是后续归因线索，不在 G1 直接得出优化结论。

## NSYS 回读

- `report.nsys-rep` 和 SQLite 均可读取，SQLite `quick_check=ok`。
- `CUPTI_ACTIVITY_KIND_KERNEL` 有 3 行，均为 `sparse_main_forward_kernel`，对应固定的 3 次 Graph replay；三行共享 `graphId=2` 和同一个 `graphNodeId`。
- 每次 launch 均为 gridX `4096`、blockX `128`、registers/thread `64`、dynamic shared `10752 B`，与 Compile/NCU 交叉一致。
- NVTX range 为 `b2/main/n1024/k8`，覆盖三次目标 Kernel；runtime manifest 的 Graph node count 为 1。`CUDA_GRAPH_NODE_EVENTS` 的 3 条创建事件不能误读为“每个 Graph 有 3 个 node”。
- 当前平台不支持 CUDA hardware tracing，报告采用 software-instrumented Node trace。Unified Memory 无法 trace 的 warning 与本次无 Unified Memory 分析的目标无关；未观察到 dropped-event error。

## 尚未解决的边界

- G1 没有证明正式性能稳定性、端到端加速或具体根因；这些仍需 learner 结合理论模型和原始 evidence 分析。
- Optional NCU Joint Graph、Cache Control、Source/SASS Variant 仍为 `NOT_READY`，必须在 G3 前单独实现和验证。
- 本轮不运行 G2/G3，不修改 Kernel，不推进课程动态状态。
