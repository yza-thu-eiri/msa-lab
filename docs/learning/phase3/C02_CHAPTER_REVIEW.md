# P3-C02 联合章节复习｜从 Triton Tile 到可解释的 GPU 成本

> 2026-11-05 Gate 通过。此页是快速恢复的 **Review**，不是原始日志、副本教材或第二个动态状态真源。事实与指令以 [C02 Learner Notes](C02_LEARNER_NOTES.md)、[C02 HANDOFF](../../course_context/courses/phase3/C02/HANDOFF.md) 和原始 runs 为准。

## 一条机制链

1. **程序实例拥有工作，不是拥有 SM。** 在 RTX A4000 本章普通单 CTA Triton 模式下，Program Instance 对应 CTA；Tile 是逻辑数据元素集合，`BLOCK` 不是 CUDA Thread 数；`num_warps=4` 则 CTA 有 128 Threads。
2. **地址、有效性和替代值分离。** `offset = row*stride_row+col*stride_col`；逻辑指针 Tensor 可广播构建。Load/Store Mask 管实际访问，`other=0` 是逻辑槽位参与后续算术的中性值；Score 无效 Key 必须置 `-inf`。
3. **归约先区分通信边界。** `tl.sum` 是一个 Program 的 Tile 归约。S03 的跨 CTA Sum 用 Stage 1 各自产生 `partial[pid]`，Stage 2 按 `num_partials` 再合并；编译期 Tile 形状不同于运行时有效数据长度。
4. **Dense FA2 是跨 Tile 的状态机。** 一个 Query Tile 的 `m/l:[BM]`、`acc:[BM,Dv]` 随 Key Tile 循环更新：`m'=max(m,rowmax(S))`、`alpha=exp(m-m')`、`l'=alpha*l+sum(exp(S-m'))`、`acc'=alpha*acc+exp(S-m')@V`；最终 `O=acc/l`、`LSE=m+log(l)`。实际实现送入 PV 的权重转换 FP16，`acc` 保持 FP32。
5. **代码性能由实际编译和测量裁决。** Source→TTIR→TTGIR→LLVM IR→PTX→CUBIN/SASS；逻辑工作量不等于执行的 Warp-level 指令数。Normal CUDA Event 与 NCU replay duration 不是同一测量分布。

## 两个应当记住的实测反例

- **Late-max：** 后续 Key Tile 的 Score 从 `-1000→0→1000`，必须把旧 `l/acc` 换到新最大值标尺；实验 O=3，LSE≈1001.79175，Reference parity。
- **4/8 Warp：** 同一 `Grid=64`、同一 Tile、同一输出，8-Warp 的 Occupancy 上升，但指令总数从约 1.73M 升到 3.07M（+77.18%），等待更重；Event median 从 `36.27 us` 变 `50.35 us`（+38.8%）。不能仅凭“更多 Warp”或“更高 Occupancy”推速度。

## 实际学习卡点与可恢复方法

- `m/l` 曾被视作 Tile 共享标量，`acc` 的二维广播曾不稳；以后先列每个中间 Tensor 的 Shape、Reduction Axis，再写代码。
- `k_start` 曾混淆 Tile 编号和元素起点；以后先明确循环变量单位。
- `K^T` 是本轮的逻辑索引排列，不是额外显存转置；`-inf` 不能直接塞入参与 `tl.dot` 的无效输入值以免 NaN。
- 阅读 IR/Profiler 时先用最小语法恢复数据／执行对象、单位与来源；**raw-first 不等于 blind-first**。
- Gate 最后一次口头迁移检查中，learner 对基础二维 stride 运算无实质障碍；简略回答和偶发范围表述偏差不应被自动当作机制不懂。

## 没有证明什么？下一次在哪里复用？

没有证明生产级优化、Backward、Causal、GQA、Sparse Main 或独立无提示复杂 profiling。C03 要自然复用 **BlockMax 的 reduction/Mask**、**Index 生产者与 Selection 消费者之间的元数据合同**和 **Index+Selection 的真实延迟账本**，不要专门重跑 C02 旧题。
