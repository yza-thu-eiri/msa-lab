# Scan：数学 Work / Span 和通信成本

**核心命题（math / teaching-example）**：数学上做更少加法，并不必然让 GPU Scan 更快。跨 Lane、跨 Warp、跨 Block 通信以及 Barrier、launch 的成本必须纳入。

counts `[2,0,3,1]` 的 Exclusive Scan 是 `[0,2,2,5]`，为每个生产者分配互不重叠的输出起始位置。

Hillis–Steele 通过距离 1,2,4,... 的前缀传播，Work `O(n log n)`、Span `O(log n)`；Blelloch 通过 Up-sweep 的旧左区间和 `Σ(left)` 在 Down-sweep 中计算 `P(right)=P(parent)+Σ(left)`，Work `O(n)` 但轮数及移动可能更多。

**成本示意**：`T≈T_launch+T_IO+N_barrier·t_barrier+N_round·t_round+W/R_add`。不同实现不共享一组固定的真实参数。教学中的 3µs launch、70ns barrier 等是**人为假设而非 A4000/A6000 实测**，且一些开销可能重叠。

**关联**：[Sparse 执行成本](execution-cost.md)；后续 P4 的变长 worklist / metadata 构建会重新使用 count→scan→scatter。

**来源**：[P3-C01 S08 Teaching Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)（`math` + `teaching-example`）。