# P3-C04 S05 · N4096 固定顺序诊断 Review（2026-11-13）

> 对应 commit `f359117fa5b29484b5cd05ceaff4054be41b824a`，执行证据 `runs/p3_c04_s05_performance/stage_a_20261113_202336_n4096_stage_a_MwHiAp/`。导师直接重新归组计算 2160 条 raw_samples.csv；未运行 GPU。此文档是性能 Review，不等于 Chapter Gate 已通过。

## 执行真实性与改动

- `benchmark_stage_a.py:882` 将 `grouped_units` 固定为 `units`，不再反转奇数轮，实际三轮 18 unit 顺序与代码一致；仍在正式采样前完成 10 s Main prewarm（11305 launches）。exit_code 0、Graph 数量7、correctness PASS、2160 raw samples。
- 本 commit **还新增 89 行** `run_stage_a_and_push.sh` 自动归档推送助手；这不是原本计划的“一行固定顺序对照”变更，不能把它等同被本轮 GPU 运行验证的功能，不建议自动启用。使用前须另行审查推送范围、凭据扫描与异常路径。原有 Kernel、冻结 Oracle 未更改。
- **源码归属小瑕疵**：运行时 git_sha 仍记为旧 HEAD `94a4c9126a8dc13675b7b25ff9632f03e513b523`，且 `benchmark_stage_a.py` 为 dirty；归档 `source_snapshot` 与本 commit 最终文件**只差第882行一个末尾空格**，语义与实际 unit 固定顺序由 raw samples 独立支持。此次证据可读，但下次应先 commit 测量脚本再运行，避免 manifest/git_sha 所指代码版本歧义。

## 样本统计：Hot Normal GPU Event Round Median（µs）

| Object | Round1 | Round2 | Round3 | max/min |
|---|---:|---:|---:|---:|
| Main | 757.696 | 746.912 | 789.472 | **1.057** |
| Dense | 1137.472 | 1378.224 | 1383.312 | **1.216** |
| Joint | 1269.664 | 1302.016 | 1296.384 | **1.025** |
| Index | 364.544 | 371.712 | 373.744 | 1.025 |
| Selection | 173.568 | 193.536 | 195.584 | 1.127 |

Single Graph Hot GPU Event：

| Object | Round1 | Round2 | Round3 | max/min |
|---|---:|---:|---:|---:|
| Main | 866.304 | 882.688 | 857.840 | **1.029** |
| Dense | 1350.640 | 1375.696 | 1392.544 | **1.031** |
| Joint | 1300.336 | 1306.624 | 1326.448 | **1.020** |

原 10s 反序实验 Main Normal 为 `793.408 / 876.544 / 741.376 µs`，固定顺序后 `757.696 / 746.912 / 789.472 µs`，先前“第二轮 Main 始终偏慢”的现象显著减轻，**关联测试顺序但未证明底层缓存/时钟机制**。

三轮开始快照：P2、MemClock 6500 MHz；SM Clock `1605 / 1740 / 1515 MHz`，说明“频率完全固定”仍不成立。

## 未完全消失的异常及边界

- Dense Normal Round1 原始 20 样本：前16条约 1091.6–1168 µs，最后4条 `1359.6, 1396.7, 1384.4, 1364.6 µs`；同 unit 内部出现明显阶跃。其 Round1 Median `1137.472 µs` 明显低于 Round2/3 `1378/1383 µs`，不应把 **pooled Dense Normal** 作为高精度稳态基线。
- Joint Single Graph Round2 的原来前15条 ≈1.10ms、后5条 ≈1.34ms 的状态切换本次未复现；本次三轮中位集中于1.30–1.33ms，但存在少数尖峰约 1.83–1.86ms，不妨碍 median，不代表不存在外部干扰。
- 本次 pooled Normal Median Main `765.232`，Dense `1362.096`，Joint `1291.776 µs`；Dense/Main≈1.78×、Dense/Joint≈1.054×，均为**描述性值而非稳态/因果加速证明**。Single Graph 分轮更稳定，推荐后续规模扫描把 Single Graph 作为**主要对照口径**，Normal 保留并诊断异常条件。
- Sparse Main 与 Dense support/输出工作量不同（Main 额外 LSE，Dense API 分配 O），基线非同计算等价；Eviction 仍仅为 attempt，不宣称 Cold；首次 N1024 exit139 根因未知。

## Review 决策

- Stage A **正确性、Graph Capture/Replay 与功能性测量执行 PASS**；固定顺序诊断达到目标，Main 的 18% 轮间区间降到约 5.7%，可以**停止围绕 prewarm 和反序反复重跑**。
- 不宣称所有 Normal timing 稳态，也不按当前约 5% pooled Joint vs Dense 宣称确定加速；保留 Dense Normal Round1 异常。
- 建议在 learner 确认后进入 **Stage B 探索性规模扫描准备**，以前述稳定性较好的 Single Graph 与真实连续 Joint 为重点，并继续记录每轮原始样本/P-state；不是 Stage B 已获授权，也不是 C04 Gate PASS。若 Stage B 的关键结论依赖小于噪声的端到端差异，应针对异常补更窄的控制实验，而非立刻扩大测试框架。
