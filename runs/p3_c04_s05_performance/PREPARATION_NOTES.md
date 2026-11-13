# P3-C04 S05 Stage A Preparation Notes

> 本文件只记录 Stage A 工程准备与静态证据。没有运行 GPU、CUDA 编译、Benchmark 或 Profiler。

## 目标

- 复用 C03 已有的预分配 launch 与 Normal / Graph 计时边界。
- 为 Main-only、Dense SDPA、Index-only、Selection-only、Full Joint 准备 Host。
- 将 Hot、eviction attempt、Normal rotating inputs 明确分开。
- 用 raw-run wrapper 保存命令、环境、源快照、原始样本、正确性与退出码。

## 阶段

- [x] 核对原 checkout、分支、dirty worktree 与远端差异。
- [x] 安全 fast-forward 到远端 S05 文档基线。
- [x] 只读调查 C03 计时工具、C04 Host 与本机 PyTorch/Triton API。
- [x] 只读核验 S04 Case E/F raw-run 完整性。
- [x] 实现 Stage A Host、cache helpers 与 raw runner。
- [x] 仅执行静态检查并审计保护边界：py_compile、bash -n、CLI `--help`、git diff --check 均为 0；protected diff 为空。

## 不变量

- learner-owned C04 Kernel、C03 Index/Selection Kernel、C02 Dense FA2 Kernel 不修改。
- frozen Reference/support、历史 raw-run、既有 C03 benchmark 脚本不修改。
- 不运行任何 GPU、CUDA JIT、Benchmark、Profiler 或 SDPA CUDA 调用。
- Dense backend、Graph capture、eviction effectiveness 均须留给 learner 的 GPU 预检确认。

## 错误记录

- 第一次执行 `sha256sum --check` 时错误地 `cd` 到 raw-run 目录，而清单中的路径以仓库根为基准，导致 9 个文件均显示找不到；该结果不代表快照缺失。后续从仓库根用清单路径重新核验。
- 第一次组合执行 CUDAGraph API 搜索与 `--help` smoke 时，前置 `rg` 无匹配返回 1，`&&` 使后续静态命令没有执行；已拆开重跑，不复用该失败命令。

## 已确认的复用边界

- C03 `launch_index` / `launch_selection` 直接调用既有 Kernel，输出均由调用者预分配；新 Stage A 适配必须把数学 `block_size` 固定为 16，并保留 Index `BLOCK_K=64`。
- C03 Event 与 Host Wall 是独立样本，Normal 连续提交、Single Graph、Batched Graph 不可互相冒充同一计时口径。
- 旧 `run_timing_round2.sh` 的 `PIPESTATUS[0]`、失败证据保留、命令/环境/源码快照机制可复用；本轮不能继承它强制设置 `CUDA_VISIBLE_DEVICES=0` 的行为，也不能把旧 block_size=64 的结果搬来。
- 本机 Triton 3.6.0 `do_bench` 在每个正式样本前调用 driver cache clear，`do_bench_cudagraph` 不做同样 clear；两者原始单位都是 ms，本轮单独保存并转换为 µs。
- Dense 仅在 `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 上下文中运行，输入只做 BNHD→BHND permute view，不显式 repeat K/V；A4000/GQA/stride/Graph 是否被该 backend 接受必须由 N1024 GPU preflight 决定。
- CUDA Graph 使用 `keep_graph=True`，通过本环境已有的 `cuda.bindings.runtime.cudaGraphGetNodes` 读取真实节点数，再显式 instantiate；每个 Graph 在正式计时前执行 sentinel overwrite/replay 检查。
- N4096 的单个完整预分配 state 静态预算约 54.875 MiB（其中 Midx 16 MiB）；默认 4-slot state pool 约 219.5 MiB。Rotating 的 raw 字段只统计对象实际读取的输入：Dense 约 80 MiB，Main 再包含 metadata；运行时要求该 active pool 大于动态识别/显式提供的 L2。

## S04 raw-run inventory

- `s04_20261113_160517_real_c03_to_c04_1JhA15`：command/environment/stdout+stderr/exit=0/nvidia-smi/source snapshot/source SHA256 均存在；9 个 snapshot hash 全匹配；日志含 Selection、两份 Oracle、Kernel O/LSE mismatch=0 和 Case PASS。
- `s04_20261113_160628_full_support_to_dense_JjRgLz`：同样完整；9 个 snapshot hash 全匹配；日志含 full-support mask、两份 Oracle、Kernel O/LSE mismatch=0 和 Case PASS。
