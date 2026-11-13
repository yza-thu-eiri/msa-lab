# P3-C04 S05 · 当前 Start Card：理论计算量已归档，Stage C 定向机制学习准备

> **2026-11-13 更新**：Stage B已完成全部 N1024/4096/8192 × Ksel8/32 六配置五对象GPU实验，最后一组 [N8192/K32 Review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md)。六组理论计算量、名义Tile Dot、Selection比较工作量及实测倍率已计算并归档：[S05_THEORETICAL_WORK_AND_HEADROOM.md](S05_THEORETICAL_WORK_AND_HEADROOM.md)，[可复算标准库脚本](../../../../../runs/p3_c04_s05_performance/theory_cost_model.py)，[六行29列CSV](../../../../../runs/p3_c04_s05_performance/THEORY_COST_SIX_CASES.csv)。

## 当前任务：先由Learner Review理论模型，再确定Stage C唯一证据目标

**不是新的GPU Benchmark，也不自动启动Stage C。** 先带Learner对比三个口径：
- `1/causal_effective_support_density`：Main有效QK/PV的理想算术量倍率，不包含Index/Selection/Tile padding。
- `F_dense/(F_index_full+F_main_tiled)`：按当前源码Index完整N² Dot、Main每selected block两次16×16×64Dot的**名义算术工作量**比，不包含Selection/Softmax/Gather/真实GPU执行效率。
- `T_dense/T_joint`：独立进程、Hot CUDA Graph每样本10次Replay摊销的**实测GPU时间比**，Dense与Sparse并不同数学支持集。

## 最重要的两个真实Case

| N8192 | Ksel8 | Ksel32 |
|---|---:|---:|
| 有效支持密度 | 2.920% | 11.937% |
| Dense有效Dot | 274.911 GF | 274.911 GF |
| Index全N² Dot | 17.180 GF | 17.180 GF |
| Main有效Dot | 8.028 GF | 32.816 GF |
| Main当前Tile Dot | 17.062 GF | 66.639 GF |
| Joint当前名义Dot | 34.242 GF | 83.819 GF |
| Main有效理想倍率 | 34.24× | 8.38× |
| Joint名义Dot等吞吐率假设倍率 | 8.03× | 3.28× |
| 实测Full Joint加速比 | 1.425× | 0.544× |

**解释**：Main的`BLOCK_M=16`对应实际8个Query Heads，存在填充和local causal mask的名义Dot开销；Index在Dot之后才Mask，实际全N²分块；Selection有重复Top-k ArgMax与排序等非FLOP成本。上表的理论倍率**不是实际可达到的性能上限或确定的优化空间**，必须由Stage C采集的真实IR/资源/必要NCU证据验证瓶颈。

建议下一次让Learner亲自重算 N8192/K8 的 `selected_block_loops=260352` 和 `E=3919872`，区分有效主计算与当前Tile计算；然后从Index的全未来Dot与大量CTA、Selection的多轮ArgMax、Main的GQA Head Tile Padding/Gather等候选中**只选一个**做定向Stage C。不要启动全矩阵NCU，不修改learner-owned Kernel，不提前进入C05优化。

S05与C04 Chapter Gate仍**pending**。本地旧S04 staged raw-run、`.vscode`不因本课程笔记被自动提交。
