# P3-C04 S05 · 参数化单对象 Benchmark Start Card

**本轮唯一目标：验证统一 Harness 的首次 GPU 执行。** 默认只测 N4096/Ksel8 的 Main/Dense/Joint，三者分别独立 Python/CUDA Context，各自正确性/Graph/sentinel、自身10秒预热、3轮×20样本。**不设置 B0-R 必须跨运行重复；不在当前命令里自动启动 Stage B 六配置。**

## 本地唯一入口

首次同步：

```bash
git pull --ff-only origin learn/phase3
```

以后每次只需运行（脚本会先 pull、静态检查，再测试，自动归档本次目录并 push）：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh
```

默认 `isolated --n 4096 --k-sel 8 --objects main,dense,joint`。**新参数化代码尚未在 A4000 实际编译/测试；首次运行相当于 Host/GPU Smoke。** 任何失败请直接保留日志，不自动重跑；尤其是原生 exit139 复现时须停下定位。

## Review 与放行

核对独立进程 Exit、源码快照和实际 SHA、各对象 Correctness/Graph、3×20 原始 GPU Event 样本、各 Round median/P10/P90、GPU 状态、有无阶跃。每条样本是10次单逻辑调用 Graph Replay 的摊销时间，Hot 同地址，**不是独立请求 latency，也不证明全链路显著加速**。

如果每个对象的本次三轮有可解释的稳定性，**直接认可这一个配置并准备下一个 N/Ksel**；不设常规跨运行重复 Gate。异常只针对有问题的对象定位，结论接近噪声时明说不可分辨。

Stage B 仍使用**同一 Harness、每次一个配置**：

```bash
# 示例：N1024/K8，另外纳入 Index/Selection 两个独立对象
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 1024 --k-sel 8 --objects index,selection,main,joint,dense
```

N8192 必须先 `--smoke-only`，分析成功后再用 `--acknowledge-large-n` 显式放行正式计时；不允许直接一键跑六配置。

完整设计见 [ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md) 与 [Stage B/C Audit](S05_STAGE_B_C_EXECUTION_AUDIT.md)。C04 Chapter Gate 仍 pending。
