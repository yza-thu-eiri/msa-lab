# P3-C03 Gate 关闭与 P3-C04 交接

**Gate：PASS；日期：2026-11-10；learner 已在对话中完成 A01/A02/B01/C01/D01 复核，并明确同意本章停止精细优化、进入后续学习。** 本文是稳定的章节收口入口；动态进度唯一真源为 [CURRENT_STATE](../../../CURRENT_STATE.md)。C04 在本次 Git 整理中仅标为下一章，**尚未启动 GPU 实现或 C04 Gate**。

## 本章交付与数学合同

```text
Qidx [B,N,Hkv,didx], Kidx [B,N,1,didx]
  -> tile QK^T + causal mask + blockwise max
  -> Midx [B,N,Hkv,Nb] FP32, Nb=ceil(N/block_size)
  -> canonical Selection
  -> block_ids [B,N,Hkv,k_sel], valid_count [B,N,Hkv]
  -> P3-C04 Sparse Main consumer（下一章）
```

S03 采用 learner-owned Triton Index Kernel，`grid=(ceil(N/BLOCK_M),ceil(N/BLOCK_K),B*Hkv)`；`BLOCK_K` 是计算 Tile 宽，`block_size` 是数学 Block 宽，当前要求整除，`R=BLOCK_K//block_size`。不把完整 `[B,N,Hkv,N]` Token Score 物化至显存；跨 Kernel 保留较小的 Midx。

**输出合同不可因优化而削弱**：每个有效 Midx 坐标必须写入确定值；完全 future-only 的 Block 必须是 `-inf`，不能直接跳过 store 留下旧值或 NaN。并发 CTA 不能各自用普通 store 写同一归约结果（write-write race）；跨 CTA 归约必须显式解决所有权和同步。

Selection 保持 P2-C02 冻结语义：local block 必须入选并占预算、只选可见有效块、tie 时小 block ID 优先、有效前缀按 block ID 排序、尾部 `-1` padding 与 `valid_count` 一致。

## 正确性与数值边界

- S03：A4000 上 early/future/partial、主场景与尾块、BK64/BK128 均在现有 `rtol=atol=2e-2` 合同下无 mismatch、无 NaN 漏写；**不等于 bitwise parity**。
- S04：fast-only、tail、tie、small-margin、main 等 case，Selection 在**同一输入 Midx** 上与 P2 Selection 精确一致；非连续 strides / 保护区诊断通过。
- **跨 producer 差异保留**：Triton Index 输出 FP32 Midx，而 P2 Index 的 FP16 数值路径可在很小 margin 处改变离散 Top-k；S04 同一 seed 主场景观测到 10/4096 行 support 不同。不能将“Selection 对同一 Midx 精确一致”误写为“整条不同精度 producer 路径的离散 support 必然完全一致”。

详细可核验记录：[progress](progress.md)、[findings](findings.md)、[Learner Notes](../../../../learning/phase3/C03_LEARNER_NOTES.md)、[S05 Local Review](S05_LOCAL_CODEX_REVIEW.md)。

## 性能证据：两层结论，不能混用口径

- **正式时序复测**：独立对象的重复 CUDA Graph 测量在 N=1024/BK128/W4 的 Index、Selection、Joint 中位数分别为 **14.402 / 2.933 / 17.449 µs**；N=2048 为 **60.759 / 8.950 / 66.719 µs**。这是相应 Graph 的摊销口径，既不等于常规逐次 Python API 延迟，也不是 Joint 内各 Kernel 的单独 in-situ 时长。
- **实调用复测**：单次调用、单 Joint Graph 和 200-Joint Graph 的 Host Wall/GPU Event 进一步检验了提交开销、Graph 重放和静态/更新输入边界；数值及顺序见 [S05 Timing Round 2](S05_TIMING_ROUND2.md)。早期单次 Event/顺序采样漂移实验保留为**失败诊断**，不混入正式决策。
- **NCU profile replay**：BK128 相比 BK64，主场景 Index Grid 4096→2048、warp-level instructions 3.285M→2.279M，而 shared memory/CTA 5→9 KiB、occupancy 基本相同；Index 的 NCU duration 40.22→33.79 µs。Selection 8W 比 4W occupancy 更高，但额外指令和片上协作开销更大、NCU replay 更慢。NCU replay 时间不能当常规 latency。
- **Midx 逻辑账**：N=1024 时写 256 KiB、Selection 读 128 KiB；N=2048 时写 1 MiB、读 768 KiB。它们是逻辑字节数，并非实测 DRAM 交易量；现有证据**没有证明 Midx 访存已成为主要瓶颈**。

上述数值见 [S05 Timing Validation](S05_TIMING_VALIDATION.md)、[S05 Timing Round 2](S05_TIMING_ROUND2.md)、[Cost Ledger](S05_COST_LEDGER.md)、[NCU Findings](S05_PROFILER_FINDINGS.md)。原始 evidence 分别位于 `runs/p3_c03_index_blockmax_learner/`、`runs/p3_c03_selection_learner/` 和 `runs/p3_c03_s05_performance/`，包括运行命令、源代码快照、原始样本与 NCU 报告。失败运行和 source snapshots 保留；相同 Git blob 本身已被 Git 去重。

## Gate 复核结论与能力边界

learner 完成的实际 Review：

1. A01：future-only 可以省算，但仍需按合同产生 `-inf`；
2. A02：跨 CTA partial max 不能竞争性普通 store 覆盖；
3. B01：BK128 是 CTA 数量/资源/物理指令的复合效应，不可外推 BK256；
4. C01：Normal Event 与 Graph 的执行上下文不同，不可从短 Kernel 的 Normal Event 比例推导其纯计算瓶颈；
5. D01：本章目标是正确性、编程模型和初步证据判断，停止精细优化并保留 Baseline。

**Gate 通过表示课程章节达到当前目标**，不等于掌握生产级最优 Kernel、独立从零完成陌生 NCU 调查、绝对硬件归因或完整 MSA 前后向。下一次真实性能问题继续训练 learner-led 的“原始证据→假设→排除→取舍”。

## 冻结配置、延期优化与 C04 输入

当前可复用的学习 Baseline：**Index BK128 + Selection 4-Warp**；冻结 P2 Reference 与已验证 S03/S04 Kernel 不改。待未来精细优化单列实验：

- Future-only CTA 的计算裁剪，同时保证 Midx `-inf` 全写；
- BK256 等更大 Tile 的资源/并行/延迟权衡；
- 4W/8W reduction 的具体编译指令与跨 Warp 协作；
- Midx 物化、额外 Launch、部分融合/完全融合对 CTA ownership 和并行性的取舍；
- 长上下文及真实生产调度下重新验证效益。

**给 C04 的接口**：输入 canonical `block_ids` 与 `valid_count`，按 block→token 地址收集 K/V，结合 causal、tail、padding mask 执行 QK→Softmax→PV。C04 在自己的设计 Gate 中确认 Hq→Hkv 映射与 Sparse Main 输出/数值合同；**不因本章关闭而预先认定融合最优或提前实现 C04**。

最后的 Git 收口只整理文档、同步分支、去除确认字节相同的派生重复文件；不修改冻结 Reference、Kernel 或 raw run。
