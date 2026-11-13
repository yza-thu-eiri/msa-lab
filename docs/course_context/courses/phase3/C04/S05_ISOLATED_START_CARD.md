# P3-C04 S05 · 当前 Start Card：N8192/Ksel8 资源与正确性 Smoke

> 2026-11-13 更新。**N1024/4096 × Ksel8/32 四配置×五对象的独立进程探索性 Scaling 已全部执行与 Review**，详见 [N4096/K32 Review](S05_B4_N4096_K32_REVIEW.md) 与先前 S05_B0/B1/B2/B3 Review。**现在不再执行默认 N4096/K8 B0，不重复既有四配置。**

## 下一轮唯一目标

检查 N8192/Ksel8 在 A4000 16GB、SM86 下是否能完成 Index/Selection/Main/Joint/Dense 的初始化、必要张量分配、编译、正确性验证、Graph Capture/Sentinel 和资源记录。

**本轮只 Smoke，不采集延迟**：`--smoke-only` 跳过各对象10秒预热、3×20 GPU Event 计时，也不会对性能打 Gate。N8192的 Selection 使用全张量metadata invariants + 选定行独立检查；不进行代价高昂的全部 Frozen Python Reference。

本地单条命令（Shell自行Fetch+fast-forward、CLI Plan 检查、归档本轮目录、Commit/Push）：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 8 \
  --objects index,selection,main,joint,dense \
  --smoke-only
```

## Review 要求

- 每个子进程 Exit=0、Correctness/Graph node/sentinel PASS；如编译、显存、原生SIGSEGV失败，保存现场、**不要自动重试或降低测试要求**。
- 审查 `results/{object}/manifest.json` 的 `resource_smoke`（GPU free/total memory和PyTorch peak reserved）、`results/{object}/correctness.json`、`results/child_exit_codes.json`、`stdout_stderr.log`、环境与源码快照。
- N8192时 `Midx: [1,8192,4,512]` FP32约64MiB，Index Grid约262144 CTA，Selection `BLOCK_NB=512`。只是静态预测，不替代Smoke。
- **Smoke PASS 只允许进入人工审查**。审核通过后，下一轮单独给出 `--acknowledge-large-n` 的N8192/K8正式采样指令；K32也要单独Smoke。Stage C/Chapter Gate pending。

测量隔离与归档协议详见 [ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。历史B0一键默认命令仍可用，但不再是当前任务。
