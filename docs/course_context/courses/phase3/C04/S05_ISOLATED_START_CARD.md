# P3-C04 S05 · 当前 Start Card：Stage B已完成，准备Stage C机制分析

> **2026-11-13正式交接。** N1024/4096/8192 × Ksel8/32 六组配置的五对象 A4000独立进程GPU Hot Graph探索性Benchmark全部执行、Review和Git归档。最新 [N8192/K32 Review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md)；此前 [N8192/K8 Review](S05_B6_N8192_K8_BENCHMARK_REVIEW.md)。**不再重复Stage B配置、不自动运行GPU、不因Stage B PASS关闭S05或C04 Chapter Gate。**

## 本轮唯一学习目标

先完成用户此前提出但尚未正式课堂回答的**理论计算量加速比**：分别推导
1. Dense causal QKᵀ/softmax/PV 的有效 token-pairs/FLOPs；
2. Sparse Main **在固定实际selected support**下的QK/PV理论算量上限，结合每配置真实`effective_support_density`（注意有效causal denominator，不是总N²）；
3. **完整动态链路**的Index低维BlockMax近二次搜索、Selection Top-k及metadata、Sparse Main：区分算术FLOPs、非FLOP比较/规约、内存搬运、CTA布局和真实wall/GPU-time。不要把`1/density`直接称为Joint理论加速，也不要把Sparse与Dense当作相同数学support/质量。

先由learner理解、推导和质疑，再从Stage B实测中选定一个值得做Stage C的核心瓶颈，设计**少量定向**的TTGIR/PTX/register/shared/CTA Warp检查，必要时才准备NCU；不做NCU全配置矩阵或提前修改learner-owned kernel。

## 已验证的Stage B结果（单位µs，每对象独立进程，Hot单逻辑Graph replay摊销GPU Event）

| N | Ksel | Density | Index | Selection | Main | Joint | Dense | Joint/Dense时间比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 22.15% | 24.339 | 11.162 | 188.550 | 229.069 | 108.632 | 2.109× |
| 1024 | 32 | 74.24% | 20.275 | 15.667 | 618.035 | 672.307 | 105.574 | 6.368× |
| 4096 | 8 | 5.80% | 326.030 | 125.429 | 861.901 | 1356.427 | 1379.328 | 0.983× |
| 4096 | 32 | 23.11% | 327.614 | 440.829 | 3053.347 | 3903.219 | 1435.074 | 2.720× |
| 8192 | 8 | 2.92% | 1344.717 | 550.704 | 1839.309 | 3834.862 | 5464.269 | 0.702× |
| 8192 | 32 | 11.94% | 1340.672 | 1931.469 | 6609.753 | 10078.259 | 5480.243 | 1.839× |

**解释边界**：Joint是直接3-kernel Graph测得；Index、Selection、Main各自独立进程中位数不能机械相加；GPU不锁频、有少量组内尖峰；Sparse选中支持集与Dense全causal不同，Sparse额外返回LSE。N8192的Reference只做selected rows和全metadata invariants，非全面parity。K8下N8192 Joint/Dense有效的描述性Hot GPU时延改善约29.8%；N8192/K32 Joint显著更慢。

## 具体下一步，不执行GPU

1. 阅读 [TASK.md](TASK.md) Chapter Gate、[Stage B/C Audit](S05_STAGE_B_C_EXECUTION_AUDIT.md) Stage C条款、[B8 Review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md)，**先完成理论算量练习**；
2. 针对实测选择1个机制问题，并明确需要证明/推翻的假说与最小IR/资源证据。可备选N8192/K8的Index O(N²)和Selection成本，或N8192/K32的Main有效稀疏但慢于Dense；由learner选择，不提前锁定；
3. 只有learner确认之后，才准备Stage C一次最小定向分析流程。不得开始C05优化、融合Kernel或更换算法。

**当前状态：Stage B 完成，Stage C ready_not_active，S05和C04 Chapter Gate pending。**
