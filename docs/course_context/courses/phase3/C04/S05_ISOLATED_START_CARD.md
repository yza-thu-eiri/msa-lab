# P3-C04 S05 · 当前 Start Card：N8192/Ksel32 Smoke-only

> **N8192/K8 正式Benchmark已完成并Review。** 原始证据 `runs/p3_c04_s05_performance/stage_a_20261113_231843_isolated_zsMGin/`，见 [N8192/K8 Review](S05_B6_N8192_K8_BENCHMARK_REVIEW.md)。五进程正确性/Graph PASS，Hot CUDA Graph摊销时间 Joint约3834.86µs、Dense Flash约5464.27µs，首次在长序列K8配置观察到完整Joint约1.425×描述性GPU性能优势。**不同数学Support、不同输出合同，不是等语义/模型质量证明。**

## 下一轮唯一目标

**N8192/Ksel32 的资源、编译、正确性、Graph Smoke-only**：K32拥有更大Selection选择预算与更宽的Selected Main，对A4000的资源风险不能由此前K8 Smoke代替。先不计时，等Review再单独决定是否启动N8192/K32正式Benchmark。

本地命令（原 Shell 可自动Fetch/fast-forward、源码状态检查、单独归档本次run与Push）：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 32 \
  --objects index,selection,main,joint,dense \
  --smoke-only
```

本次不需要也不允许 `--acknowledge-large-n` 正式计时；在选定的Smoke下，由Harness只执行配置初始化、必要Kernel、有限正确性校验、Graph Capture/Sentinel及资源记录，**没有10秒预热、没有3×20正式样本**。

## Smoke后的审查

- 五独立子进程及外层Exit；Index的独立6 query/hkv行BlockMax、Selection全张量结构约束和6行独立选块、Main/Joint9行O/LSE、Dense causal9行；Graph nodes 1/1/1/3/1 和 Sentinel。
- 每对象 `resource_smoke` 的GPU总量/剩余、PyTorch peak reserved、源码sha/原始日志。注意Midx `[1,8192,4,512]` ~64MiB，Selection `BLOCK_NB=512`、Ksel32候选实现可能暴露额外Triton编译/寄存器开销；**只依据真实运行判断**，不可假设Smoke必过。
- 成功后由Reviewer审核，再放行单独的 `--acknowledge-large-n` 五对象正式测量；若任何子进程失败，归档现场、不自动降级、不盲目重跑。无需重新跑N8192/K8，也不自动启动Stage C。

Stage C的TTGIR/PTX/NCU、S05 Gate和C04 Chapter Gate仍pending。测量详情参见 [ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。
