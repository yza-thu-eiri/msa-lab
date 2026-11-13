# P3-C04 S05 · 当前 Start Card：N8192/Ksel32 正式 Benchmark

> **N8192/K32 Smoke 已完成并经 Reviewer 审查放行正式计时**，证据 `runs/p3_c04_s05_performance/stage_a_20261113_232714_isolated_n3REWA/`，详见 [S05_B7_N8192_K32_SMOKE_REVIEW.md](S05_B7_N8192_K32_SMOKE_REVIEW.md)。五独立进程资源/正确性/Graph PASS；没有任何性能计时样本。这次Smoke的自动Push曾因SSH代理198.18.0.59:443失败，但本地GPU结果成功，learner随后已手动补齐Commit/Push并经远端核实。

## 下一轮唯一目标

完成N8192/Ksel32五对象正式性能测量，补齐当前N1024/4096/8192 × Ksel8/32计划矩阵的最后一组。同样的独立CUDA Context、自身10s Hot Graph预热、3轮×20 GPU Event样本×10次Graph Replay摊销。**不重跑此前已PASS的Smoke，不修改Kernel/Reference，不自动进行跨运行复测。**

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 32 \
  --objects index,selection,main,joint,dense \
  --acknowledge-large-n
```

**不要添加 `--smoke-only`**，否则不产生正式性能样本。Suite会在每个对象的独立Python进程计时，预计共300条raw samples。与K8一样，Index/Selection/Main三段的跨进程独立median不可作为严格可加的Joint时间，Joint应以自身Graph实测为准；Dense Flash与Sparse支持集不同，不得宣称同语义加速或模型质量收益。

## Reviewer检查项

- 5个子进程exit、Correctness/Graph/sentinel、完整Raw、环境与运行源码快照；
- Index/Selection/Main/Joint/Dense的三轮median/P10/P90与原始组内瞬态，N8192/K32对比N8192/K8和N4096/K32的Scale及density；
- 全链路Joint与Dense实测，是否大幅胜出以及结论幅度是否超过设备状态波动；不强制整个Suite跨运行重复；
- **若运行后第4/5步再次因SSH网络问题失败，不要重跑GPU。** 保留本轮 `stage_a_*`目录，恢复网络后按手动归档程序只提交该新目录；勿将已有S04 staged raw-run或`.vscode`混入。

正式测量Review后，Stage B完成计划矩阵，再进入Stage C定向IR/PTX/NCU机制分析。S05 Gate/C04 Chapter Gate仍pending。
