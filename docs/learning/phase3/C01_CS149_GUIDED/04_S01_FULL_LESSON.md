# P3-C01 / S01 完整教案：从“增加处理器”到真正的并行思维

对照 Stanford CS149 Fall 2025 Lecture 1: *Why Parallelism? Why Efficiency?*。**原创教案，不复印官方 86 页 slides。**

## 一、课堂目标（不是背名词）

完成后可解释：
1. 为什么 fast ≠ efficient；同一 workload 迁到更大的机器，何时收益低于资源成本；
2. 从 serial、parallel、communication/synchronization 三类代价推导 speedup；
3. 识别算法固有依赖上界与当前实现偶然造成的串行部分；
4. 用 Work/Span 描述“拥有无限处理器也不能消失”的时间；
5. 把以上方法应用到 Index → Selection → Main，而不是简单估算 FLOPs。

## 二、正式教学流程：教师先讲 ①，学员回答，然后讲 ②

### ① 给定机器，不先讲术语

假设你有 100 个互相独立、每个耗时 1ms 的任务，只有 1 个处理器时需要 100ms；有 10 个完全相同的处理器，是否一定 10ms？

讲清两个额外假设：任务能平均分配、没有通信和任务创建成本。因此 10ms 是理想时间，而非“硬件一定做到”。

然后将任务改为：前 80 个相互独立，完成后由一个处理器串行完成 20ms 的最终工作。现在 10 核时，即使调度完美，也要 `80/10+20=28ms`。理论 speedup `100/28≈3.57`，效率 `3.57/10≈35.7%`。

**此时停下来提问**：你能指出机器多出的 6.4 个核值不值得吗？“值不值得”究竟需要考虑什么资源和目标？不要只用 speedup 回答。

### ② 处理器翻倍的收益和上界

由上述例子抽象 `s` 为固定串行时间比例，`1−s` 为可理想均分比例：
`T_P/T_1 = s+(1-s)/P`，`S_P=1/[s+(1-s)/P]`。

这里 `s` 是 **建模假设**。若采取不同算法重排，所谓串行部分可能变化；若 P 增大时通信成本也增加，单一 Amdahl 公式没有完整涵盖它。把额外的 `T_overhead(P)` 写回 `T_P=sT_1+(1-s)T_1/P+T_overhead(P)`，让结论与现实区分。

**第二问**：若 serial 20ms、parallel 80ms，再增加固定 8ms 额外通信，P=8 时完整运行时间、speedup 和效率分别是多少？这 8ms 能否靠无限核心消失？

### ③ 只看串行比例仍然不够

把任务描述为 DAG：scoreA、scoreB、scoreC、scoreD 各 4ms，并行完成后才能执行 selection(2ms)，最后执行 Main(6ms)。求：

- `Work W = 4×4+2+6 = 24ms`（把所有节点计算时间加起来）。
- `Span D = 4+2+6 = 12ms`（沿最长依赖链执行多久）。
- P=4 时两条下界：`W/P=6ms` 与 `D=12ms`，故 `T_P ≥ 12ms`。本例存在 12ms 的可行安排，故下界可达。
- P=100 时 work bound 下降为 0.24ms，但 span 仍为 12ms。并行性不足并不靠硬件数量解决。

**第三问**：假设 Score 部分被拆成 100 个 tiles，它们独立运行，Selection 还是需要所有 tile 的候选结果。能否在第一个 tile 返回后直接启动使用最终 Top-k 的 Main？为什么？考虑如果提前启动的是 speculative Main 又如何？

### ④ 将成本边界迁移到 GPU，但不讲具体 SM 结构

P1 的 Transparent Sparse Reference 可能创建多次 PyTorch op、发起多个 GPU kernels、等待 host 同步。相较于本节的理想节点模型，我们实际需要新加至少三个具体成本：

- GPU kernel launch & host scheduling；
- device 内部不同 kernel 的工作分配、内存和计算效率；
- CPU/GPU 之间的同步和数据移动。

这里不能先把这三种代价统称“GPU 利用率低”；否则无法提出区分性实验。下一阶段的 CS149 L2–L7 将逐项回答。

### ⑤ 本节退出条件和提交物

学员不看公式可以正确解释：
- `speedup`、`efficiency` 的不同；
- Amdahl 假设和适用边界；
- work 与 span 的单位、何时支配；
- 为什么“多算一点”有可能比“极多小 kernel”快；
- MSA 中每一个 `Index / Selection / Main` 的必要依赖。

不做 GPU 实验，不默认本次能完成所有问题；课堂可因独立问题深入而延长。

## 三、教师纠错路由

- **若把 T1/Tp 写反**：先让学员用 P=1 得 S=1、Tp 越小 S 越大校验公式。
- **若认为 P 核即可 P×**：举出串行 20ms 的上界，先算 P→∞，再回到 P=8。
- **若把 Work 与 Span 混淆**：画 4 分支→merge 的 DAG，沿路径求 Span，求总和得 Work。
- **若认为 score tile 产生即可 Main**：让学员构造后到 score 更大的反例，检查 Selection 的算法正确性。
- **若把速度和资源利用率混淆**：对照一个任务 10ms 使用 1 核 vs 9ms 使用 32 核，在相同机器和电费条件下讨论目标。

## 四、学习来源及界限

本讲围绕 Stanford L1 三个主题：parallel decomposition/assignment/communication、hardware performance、speed vs efficiency；使用的分数、任务图及 MSA top-k 例子是本课程原创扩展。Work/span 是随后并行算法与调度章节的分析工具，不声称 Stanford L1 的原版 slides 完全按上述课堂编排。

官方 Slides： https://gfxcourses.stanford.edu/cs149/fall25/lecture/efficiency/