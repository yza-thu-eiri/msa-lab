# P3-C02 S05 · Dense FA2 4/8-Warp 受控对照

本目录只对已通过 S04 correctness 的 learner-owned Kernel 做 Host 侧观测，不修改 Kernel body。

固定合同：

```text
Q[1024,64] FP16
K[1024,64] FP16
V[1024,32] FP16
O[1024,32] FP16
LSE[1024] FP32
BLOCK_QO_ROWS=16
BLOCK_KV_ROWS=32
BLOCK_QK_COLS=64
BLOCK_VO_COLS=32
grid=(64,)
num_warps=4 vs 8
```

运行：

```bash
bash runs/p3_c02_s05_warp_comparison/run_warp_comparison.sh
```

顺序与边界：

1. 预分配固定 Q/K/V 和两组 O/LSE。
2. 独立 PyTorch FP32 Score/Softmax/累加 Reference。
3. 4/8-Warp 分别做完整 O/LSE correctness；任一 assert 失败就在 timing 前停止。
4. correctness/JIT 之后交错预热 25 轮。
5. 交错收集 50 个 CUDA Event 样本；每个样本包含 20 次 Kernel Launch，记录每次 Launch 平均毫秒数。
6. 计时区间不包含 JIT、Tensor 分配、Reference 或 Host 摘要。

每次运行创建新的时间戳目录，保存 `command.txt`、`nvidia_smi.log`、完整 `stdout_stderr.log` 和 `exit_code.txt`。CUDA Event 实验自身不运行 Profiler；计时差异只能与已有编译/资源证据共同解释。

定向 Nsight Compute 对照：

```bash
bash runs/p3_c02_s05_warp_comparison/run_ncu_comparison.sh
```

该入口分别捕获 4/8-Warp 在 warmup 后的一个目标 Kernel Launch，保存完整
`.ncu-rep`、原始 metric CSV、完整 details、命令、环境和退出码。它不修改
learner-owned Kernel，也不使用 `--set full`。
