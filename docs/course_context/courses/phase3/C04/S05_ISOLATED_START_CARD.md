# P3-C04 S05 · 当前 Start Card：N8192/Ksel8 正式独立进程 Benchmark

> **N8192/Ksel8 Smoke 已执行并通过人工 Review。** 证据 `runs/p3_c04_s05_performance/stage_a_20261113_230843_isolated_EiBYHg/`，详情 [Smoke Review](S05_B5_N8192_K8_SMOKE_REVIEW.md)。五独立进程Correctness/Graph全PASS，未发现编译或显存容量障碍；但Smoke仅有正确性/资源证据，没有GPU计时。

## 本轮唯一目标

在N8192/K8通过Smoke的基础上，正式完成五个独立进程的Hot CUDA Graph GPU Event Benchmark。对比此前N1024/N4096的K8五对象数据，观察Index/Selection随N增长的成本能否被稀疏Main的低密度优势抵消。**不修改算法/Kernel，不强制跨运行重复，不允许把不同数学支持集视作等价输出。**

### 唯一本地执行命令

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 8 \
  --objects index,selection,main,joint,dense \
  --acknowledge-large-n
```

**不要再加 `--smoke-only`**，否则不会采样。Shell会自动单分支fetch/fast-forward、检查源码clean、进行CPU-only CLI plan检查，随后为每个对象单独启动Python/CUDA Context和自身Graph预热10s、3×20样本（每样本10 Graph Replay摊销GPU Event）并仅归档本次run，自动Commit+Push；失败保留现场，不重试。

### Reviewer回来后看什么

- 外层 `exit_code.txt`、五个 `child_exit_codes.json`、correctness/Graph sentinel，确保确实有300条raw samples而非另一轮Smoke；核对执行源码 SHA。
- 各对象3轮的median/P10/P90与全部60条raw样本、GPU P-state/SM clock和组内阶跃；轮间存在波动时如实描述，不因此机械复测整个矩阵。
- Index、Selection、Main的独立进程成本只能作描述性分段比较；**Joint是直接测出的真实完整链路**，不能用三段中位数相加替代。
- N8192/K8有效支持密度Smoke为2.920%，但实际Joint/Dense性能谁更快尚未知；不先验宣称稀疏一定胜出。

**本配置成功 Review 后，下一步才是 N8192/Ksel32 单独 `--smoke-only`；Ksel32 尚未获正式计时放行。Stage C/Chapter Gate继续 pending。**

完整协议：[ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。
