# W07 · P3-C01 深度机制复习（W07 正式候选）

**目标：在忘记部分实现细节时，迅速恢复到当时能够解释 CUDA 算法、读懂代码、判断正确性和分析性能的水平。**

**定位（先说动作，再给名字）**：GPU 会同时安排很多线程，每个线程有自己持有的值。32 个线程组成一组（Warp），组内可用 Shuffle 读取其他线程的寄存器值；不同组需要共享中间结果时，还要指定谁写入、谁读取、何时等待。我们不会重讲整套 CUDA 入门课，但会先交代当前代码里每个 Thread（线程）、Warp（32 线程组）和 Block（共同使用一块 Shared Memory、可以做块内同步的线程集合）**具体做什么**，再进入原语和公式。对于难点，必须展示数据怎样逐轮变化、哪一步可能读到新旧不一致的值以及为何算错。原来六张浅层卡不作为正文依据。

**覆盖边界**：P3-C01 的 S01–S07 在冻结状态中记为“已经涉及”，但没有逐单元独立回答原文；S08 有 2026-10-30 当场学习笔记；S09、连续/跨步访存 GPU 实验与 C01 Gate 尚未完成。本稿里的代码与算例用于恢复与推演，**不能**作为你已独立编码或实测通过的证据。

> **阅读分层（手机验收后的修订）**：**§1–§5 是核心复习正文**：Warp Reduce → Block Reduce → Hillis–Steele → Blelloch → 实际成本判读；不需要先复习 Thread/Warp/Block 的定义。§6 是可跳过的 MSA 迁移实例；**§7–§14 属选读/附录**，只有遇到跨章节问题、需要诊断入口或想自测时再打开，**不是核心复习必读**。先尝试从代码和一个小例子推两轮，卡住时再看完整演算；时间紧张时优先 §1、§2、§4、§5。

---

## 第一部分｜S08：把算法重新装回 GPU 执行模型

### 1. Warp Reduction：五轮 Shuffle 到底发生了什么？

**复习起点**：假设一个完整 32-lane warp，每个 lane 拥有自己的寄存器值 `v`，要找 32 个值的最大值。使用下面这个最小结构：

```cuda
// 前提：完整 32-lane warp 参与，mask 与参与线程一致。
float v = input[global_tid];
for (int delta = 16; delta > 0; delta >>= 1) {
    float other = __shfl_down_sync(0xffffffff, v, delta);
    v = fmaxf(v, other);
}
// 这一版本只需 lane 0 输出 warp 最大值。
if (lane == 0) warp_result[warp_id] = v;
```

**这里不是 32 个线程访问同一份变量 `v`。** 每个线程维护自己的寄存器。`__shfl_down_sync` 将当前 Warp 的 *另一个 lane 的寄存器值* 复制给调用线程，返回 `other`；更新后的 `v` 仍然属于调用线程。它不是 Shared Memory Load，也不是一个全 Warp 共同持有的变量。

我们用便于核算的输入 `v[lane] = lane + 1`。追踪的是 **Lane 0 能聚合的来源集合**，而不只是最大值：

| 完成轮次 | Lane 0 的来源 lane | Lane 0 的结果 |
|---|---|---:|
| 起始 | `{0}` | 1 |
| `delta=16` | `{0,16}` | 17 |
| `delta=8` | `{0,8,16,24}` | 25 |
| `delta=4` | `{0,4,8,12,16,20,24,28}` | 29 |
| `delta=2` | 16 个偶数 lane | 31 |
| `delta=1` | 全部 32 个 lane | 32 |

注意第二轮为什么可以拿到四个元素：此时 Lane 8 **也已经完成了 `delta=16` 的归约**，它自己的 `v` 已代表 `{8,24}`；Lane 0 取得的不是 Lane 8 的初始值，而是它的**上一轮结果**。这正是把“算法树”对应到真实寄存器状态的关键一步。

数学上只有 31 次有效二元合并、依赖链 5 层；但这段直白的 CUDA 循环中 **所有参与 lane 都会执行每轮 shuffle/max 指令**。因此“有效子问题数量逐轮减半”不等于“执行指令的 lane 逐轮减半”。Lane 0 最终有完整 Warp 结果，并不意味着所有 Lane 都有完整结果。若需要各 Lane 都得到最大值，则是另一种传播或 Butterfly All-reduce 合同。

**容易出错的实现边界**：

- `mask` 必须与实际参与的线程集合匹配；完整 Warp 的教学例子使用 `0xffffffff`。对于不满 Warp 的有效元素，需要先约定无效 lane 的中性元素与参与线程，而不是不加思考地套用全 Warp 代码。
- Shuffle 的 `delta` 是 **lane 来源的相对偏移**；它不移动寄存器对象的“所有权”，只返回被请求的数值。
- 本例只依赖 Lane 0 的最终结果。不能用其它 Lane 的输出做全 Warp 的 Max 断言。
- 原笔记讨论过源 lane 越过组边界时返回自身值等细节；真实代码还应遵循 CUDA 的 `width`、活跃线程和 mask 合同。本稿不借这个教学现象推断任意非满 Warp 都安全。

**两分钟检查**：不看表，口述 `delta=16` 后 Lane 8 的 `v` 代表哪些输入；再解释为什么 `delta=8` 之后 Lane 0 拥有四个输入的 Max。

### 2. Block Reduction：跨两个 Warp 的结果如何合并？

把范围固定为 **一个 Block 64 Thread，即恰好两个完整 Warp**，输入范围也恰好 64 个有效元素；这个边界是代码的前提，不是通用模板。

```cuda
__global__ void max64(const float* x, float* out) {
    __shared__ float partial[2];     // 一块 Block 的两格临时结果
    int tid  = threadIdx.x;         // 0..63
    int lane = tid & 31;            // 0..31
    int wid  = tid >> 5;            // 0 或 1

    float v = x[blockIdx.x * 64 + tid];
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, d));
    }
    if (lane == 0) partial[wid] = v;
    __syncthreads();
    if (tid == 0) out[blockIdx.x] = fmaxf(partial[0], partial[1]);
}
```

**逐阶段状态**：

| 阶段 | 数据在哪里 | 谁拥有写入权 | 下游要等什么 |
|---|---|---|---|
| 各 Thread Load | 各自寄存器 `v` | 每个 Thread 自己 | 同 Warp 的 Shuffle 依赖同轮源 lane 状态 |
| Warp 内 5 轮 Reduce | 每个线程的寄存器 | 各 Thread 写自己的 `v` | 该 Warp 的 Lane 0 拿到其 32 元素最大值 |
| 两个 `partial` 写入 | Block Shared Memory | Warp0/Lane0 写槽 0；Warp1/Lane0 写槽 1 | Thread 0 读取前，两槽必须写完且可见 |
| 最终两值合并 | Thread 0 的寄存器→Global Memory | `tid==0` 唯一写最终结果 | 结果供后续 Kernel 使用 |

这段代码中，`partial[wid]` 不是自动分配的“Warp 变量”。**Shared Memory 按 Block 分配**，通过 `wid` 决定由哪一个 Warp 的 Lane 0 写哪一个槽位。如果把 `if (lane==0)` 去掉，将出现一整个 Warp 多个 Lane 争写同一地址，代码没有定义正确的写入所有权。

`__syncthreads()` 的职责是 **Block 范围内的阶段同步和此前 Shared Memory 写入的可见性**。Thread 0 不能在 Warp1 的结果尚未写入前就读取 `partial[1]`。只让两个 Lane 0 调用 `__syncthreads()`、其余线程绕开，并不是“只同步需要读写的人”，而是违反 Block Barrier 的参与要求。在此例中也不能用仅覆盖 Warp0 的 `__syncwarp()` 代替跨 Warp 的会合。

**延伸到真正的 Kernel**：当 Block 规模不是 64、最后一块不足 64，或需要 Grid 级 Reduce 时，必须重新设计 `partial` 大小、中性值、活跃线程、跨 Block 合并方式。普通 `__syncthreads()` 不能让不同 Block 会合；最小稳定方案通常是第一 Kernel 输出各 Block 结果，第二 Kernel 汇总，或引入另有正确性合同的机制。

**两分钟检查**：删除 Barrier，在什么执行顺序下结果可能错？把 Barrier 放进 `if(lane==0)` 为什么不对？

### 3. Hillis–Steele Scan：每轮读旧状态、写新状态

目标不是再复述“Scan 是前缀和”，而是恢复 **同一份 Shared Memory 的逐轮读写**。取输入 `x=[2,0,3,1]`，目标 Inclusive Scan `[2,2,5,6]`。

每一轮 `distance=1,2,...` 都应基于**上一轮整个数组**计算：

| 状态 | `s[0]` | `s[1]` | `s[2]` | `s[3]` |
|---|---:|---:|---:|---:|
| 初始 | 2 | 0 | 3 | 1 |
| 距离 1：与左邻的旧值相加 | 2 | 2 | 3 | 4 |
| 距离 2：与左侧两个位置的旧值相加 | 2 | 2 | 5 | 6 |

若 在第一轮线程 1 已经把 `s[1]=2` 写回，而线程 2 尚未读取它原来的 `s[1]=0`，线程 2 就可能错误地得到 5 而不是 3。问题不是加法公式错，而是**本轮读写发生交叉**。

下面是 **一个 Block、恰好 4 个线程、`s[4]` 使用 Shared Memory** 的教学骨架：

```cuda
__shared__ int s[4];
int tid = threadIdx.x;
s[tid] = input[tid];
__syncthreads();  // 所有人初始化完成

for (int distance = 1; distance < 4; distance <<= 1) {
    int self = s[tid];
    int left = (tid >= distance) ? s[tid - distance] : 0;
    __syncthreads();   // 全部读完上一轮的旧值
    s[tid] = self + left;
    __syncthreads();   // 全部写完，下一轮才能读取
}
output[tid] = s[tid]; // Inclusive 结果
```

第一个循环内 Barrier：**阻止别人提前覆盖尚未读完的旧 `s`**。第二个：**阻止下轮提前读取尚未写完的新 `s`**。它们保护的是不同的数据依赖；并不是为了让所有 Thread “同时开始下一条指令”。条件分支只包数据读写，不让只有部分线程执行 Block Barrier。

要转为 Exclusive，另设不与 `s` 重叠的 `offsets`：

```cuda
offsets[tid] = (tid == 0) ? 0 : s[tid - 1];
```

此时得到 `[0,2,2,5]`，没有任何线程覆盖 `s[]` 中仍要被别人读取的源值；这和“直接在原来的 `s` 上原地右移”是两类不同的读写问题。

**两分钟检查**：写出 `distance=1` 时四个线程各自读取的 `(self,left)`；再解释为什么共享内存版不能直接省略第一个同步。

### 4. Blelloch Scan：Down-sweep 为什么一定需要旧左区间和？

Hillis–Steele 的每一轮对许多位置重复加法。Blelloch 将它拆成两种任务：

1. **Up-sweep**：自下而上计算每段区间的总和 `Σ`；
2. **Down-sweep**：从根开始传播“本区间之前的总和” `P`，最终得到 Exclusive Scan。

Down-sweep 的核心不是“左边加右边”，而是：

```text
P[left subtree]  = P[parent]
P[right subtree] = P[parent] + Σ[left subtree]
```

`Σ[left subtree]` 是 Up-sweep 保留下来的**左子区间总和**。它不是已经计算出来的左子区间前缀 `P[left]`；如果把这两个量混起来，右子区间会少加本该跳过的全部左区间元素。

以 `x=[2,0,3,1,4,2,1,3]` 做一份完整、可手推的 Shared Memory 状态追踪：

| 阶段 | `s[0..7]` | 这一轮真正变了什么 |
|---|---|---|
| 原始 | `[2,0,3,1,4,2,1,3]` | 每格是叶子值 |
| Up 步长 1 | `[2,2,3,4,4,6,1,4]` | 1、3、5、7 位置存各二元区间总和 |
| Up 步长 2 | `[2,2,3,6,4,6,1,10]` | 3、7 存各四元区间总和 |
| Up 步长 4 | `[2,2,3,6,4,6,1,16]` | 7 存全部元素总和 |
| 根设零 | `[2,2,3,6,4,6,1,0]` | Exclusive 的根前缀为 0 |
| Down 步长 4 | `[2,2,3,0,4,6,1,6]` | 左半前缀0；右半前缀0+左半总和6 |
| Down 步长 2 | `[2,0,3,2,4,6,1,12]` | 传播到四个长度为2的区间 |
| Down 步长 1 | `[0,2,2,5,6,10,12,13]` | 每个叶子获得自己的 Exclusive 前缀 |

最容易忘记的就是下面三行的**执行顺序**：

```cuda
int t = s[left_index];       // 保存将被覆盖的“旧左子区间和”
s[left_index] = s[right_index];
s[right_index] += t;
```

在 Down 中，`s[right_index]` 此刻保存**父区间的前缀**，而 `s[left_index]` 此刻还保存 **Up 阶段的左区间和**。第 2 行把父前缀赋给左子区间；第 3 行给右子区间加上旧左区间和。若不先保存 `t`，第 2 行就会覆盖第 3 行真正需要的值。

一个单 Block / 长度为 2 的幂的逻辑骨架如下，重点看**哪些线程在每层工作，以及 Barrier 的位置**：

```cuda
// s[] 已初始化并同步；n 为 2 的幂且 n 个 Thread 共同参加。
for (int stride = 1; stride < n; stride <<= 1) {
    int right = (tid + 1) * (stride << 1) - 1;
    if (right < n) s[right] += s[right - stride];
    __syncthreads();  // 当前层的区间和都写完
}
if (tid == 0) s[n - 1] = 0;
__syncthreads();
for (int stride = n >> 1; stride >= 1; stride >>= 1) {
    int right = (tid + 1) * (stride << 1) - 1;
    if (right < n) {
        int t = s[right - stride];
        s[right - stride] = s[right];
        s[right] += t;
    }
    __syncthreads();  // 下层读取前，当前层传播完成
}
// s[tid] 是 Exclusive Scan；之后可分别写到 Global Memory。
```

这段骨架 **只用于单 Block 的教学边界**，并没有处理非 2 的幂、超过一个 Block 的大数组、长序列性能最优以及任意类型的结合性。Block 中未承担本轮加法的线程也要走到相同的 `__syncthreads()`；不能把 Barrier 放在 `if (right<n)` 里面。

**两分钟检查**：看上表 Down 步长 4 的那一行，`6` 从哪个数组位置来？不看答案写出 Down 步长 2 结束后的数组。

### 5. 从 Work/Span 推到真实时间：为什么 Blelloch 仍可能慢？

对于 `n=1024` 的二次幂输入，课程给出的两组工作量和轮数：

| 算法 | 有效加法量 | 串行依赖轮数 | 本课程的朴素 Shared Memory 模型 |
|---|---:|---:|---|
| Hillis–Steele | `n log2(n)−(n−1)=9217` | 10 | 每轮整体读取旧值再写新值；约 20 次 barrier |
| Blelloch | `2(n−1)=2046` | 20 | Up + Down，模型采用 21 次 barrier |

不能直接说 2046 小于 9217，所以 Blelloch 必定快。二者在 GPU 的**依赖深度、同步成本、内存操作形式、有效线程比例**上不同。

原课程为了训练成本拆账，人为设定：

```text
T = T_launch + T_IO + N_barrier*t_barrier + N_round*t_round + W/R_add
T_launch = 3 us, T_IO = 0.15 us
每次 barrier = 70 ns；每轮其它成本 = 20 ns；加法有效吞吐 = 8 ops/ns

Hillis–Steele = 3 + .15 + 20*.07 + 10*.02 + 9217/8000
              ≈ 5.902 us
Blelloch      = 3 + .15 + 21*.07 + 20*.02 + 2046/8000
              ≈ 5.276 us
```

**同步计数口径**：表中的 20/21 次只统计教学模型选取的循环/树阶段 Barrier，**没有计入前文示例代码最初将输入装入 Shared Memory 后的初始化 Barrier**。如果逐条计算上述示例代码实际执行的同步次数，还需要把这道初始化同步计入；因此这里的时间数字不能冒充对示例 Kernel 的逐指令实测或精确预测。

这两组数值**均是课堂假设，不是显卡实验**。它们不能用来推出某个“超过多少元素必用 Blelloch”的普遍阈值：通信可与计算重叠；不同长度与独立 Scan 组数改变并发；寄存器、Shared Memory、occupancy、warp 级 Shuffle 实现都能改变公式中的项。

**恢复性能判断的实际流程**：先固定范围（单 Warp、小 Block、跨 Block 哪一种）；确定完整操作包括 Load/Store、Shuffle/Shared、Barrier 和 Kernel Launch；列哪些是不可重叠的依赖；最后才在真实机器上测 Kernel/整段路径。**不要把算法模型中的 `W` 误当设备已经执行的有效指令数。**

**两分钟检查**：为什么把单 Warp Scan 从 Shared Memory 改为 Warp Shuffle，会使上述比较的 barrier 项发生根本变化？为什么同一组数更快不意味着 10000 组也更快？

### 6. 把 Scan 用回 MSA：count → exclusive offset → scatter

考虑变长稀疏输出：四个 query 的有效块数为 `count=[2,0,3,1]`。假设每个块产生一条 compact 任务记录，则将这些记录连续放入一个数组，最重要的不是知道总数为 6，而是知道每个 query 的**写入区间**。

```text
count:   [2, 0, 3, 1]
offset:  [0, 2, 2, 5]
total:    6
q0 -> compact[0:2]
q1 -> compact[2:2]   // 空区间，不代表发生重叠写入
q2 -> compact[2:5]
q3 -> compact[5:6]
```

逻辑上，可以让每个 Query 的第 `r` 条合法记录写 `compact[offset[q] + r]`；不同 Query 的半开区间互不重叠，**不需要靠原子操作解决本来就能够静态分配的写槽所有权**。但如果改变为全局 Atomic Counter 逐条抢位置，虽然可能获得无冲突下标，却不自动保证相同 Query 的记录连续或保持固定顺序，后续消费者的格式合同必须重新检查。

这与 P2 的 `valid_count`、canonical support 思想能够衔接，但 **P3-C01 这里只讨论机制**。真正跨 Block 的 Scan、稳定 compaction、groupByKey 反向索引和受限 runtime，属于后续实现阶段，不能把这个例子当已完成的 CUDA 工作队列。

**两分钟检查**：`count=[0,3,1,2]` 的 offsets 和总长是什么？一个输出槽是否可能同时被两个 Query 认为属于自己？如果可能，哪里一定出错了？

---

## 选读附录 A｜S01–S07：Kernel 设计判断链（可跳过）

### 7. Index → Selection → Main：从 Work/Span 到合法执行顺序（S01/S04）

假设一个 Query 的 Index 被拆成四个 score tiles，各耗 4 时间单位；Selection 耗 2，Main 耗 6。总工作 `W=24`，关键路径 `D=12`，即使无限执行单元也不能在原 DAG 下少于 12。**真正要回忆的是 DAG 的数据依赖而不是公式名称**：Selection 要拿到足够全局候选才能决定 top-k；Main 消费的是 Selection 的最终结果，不是某个 tile 的局部候选。

并行化有两种不同维度：不同 Query 的 Index/Selection/Main 可能重叠；同一个 Query 的独立 score tiles 也能并行。但若未经证明就把第一个 tile 的局部 top-k 当最终结果提前执行 Main，会改变算法语义。Speculative Main 只有在允许回滚/重算、且收益成本经过证明时才是另一种合法设计。

**恢复问题**：假设最后返回的 tile 中出现更高 block score，前面提前执行的 Main 会怎样？如果你想减少等待，是优化 Selection，还是改变 Index 与 Main 的接口合同？

### 8. 内存延迟隐藏：需要多少在途请求？（S02/S03）

课程使用 Little's law 的容量直觉：持续带宽 `R` 乘单次请求延迟 `L`，估算流水线需要多少**在途字节**。例如 `L=200ns`、`R=400GB/s`，约为 `80KB`。它不等于 Cache 大小，也不是 A4000/A6000 测量。

将它换成一次更贴近代码的练习（**这里是新增手推算例**）：若一次事务平均交付 128B，设持续吞吐 64GB/s，平均延迟200ns，则约需 `64e9 * 200e-9 / 128 = 100` 个相互独立的在途事务。这里的 100 是**事务数量，不是 Warps 数量**：一个 Warp 能产生几个事务取决于地址、合并、指令、活跃度和实现。

**恢复问题**：Pointer chasing 每次地址依赖前次返回值时，为何即使调高 occupancy，也可能无法填满在途请求？如果把一条链改成多条独立链，你希望在 trace/counters 中看到什么变化？

### 9. 访存与 Fusion：区分算术、逻辑字节和实际 HBM（S06/S07）

先看两次 FP32 elementwise 运算 `z=f(x); y=g(z)`：在“都写回 Global Memory、中间值没有缓存复用”的**逻辑账**下，第一 Kernel 读 x 4B、写 z 4B，第二 Kernel 读 z 4B、写 y 4B，共 16B/元素。融合后只读 x 4B、写 y 4B，变 8B/元素。

但真实 HBM 事务可能受缓存命中、编译器、访存合并和写策略影响；**16→8 不能直接写成显卡带宽耗时减半**。Fusion 也不是合并 Python 函数名，而是避免实质的中间数据物化、读写或独立 Kernel Launch。

同样，32 Lane 连续读 FP32 与 `stride=32` 读 FP32，都请求 128B **有效数据**。后者的地址分散通常使 Memory Transactions 增多；但实际 DRAM Bytes 需要看 Cache、Sector、对齐和架构。因而要将 *logical useful bytes*、*memory transactions*、*HBM traffic* 写成不同项目。

**恢复问题**：一个 fused kernel 减少了 Global Load/Store，却使用更多寄存器，使同一 SM 可驻留 Warp 数减少。你会测哪两类证据才能判断到底值不值得融合？

### 10. Occupancy、寄存器与 Tile：一个真实的选择题（S07）

同一个 CTA 处理更多 Query/更大 Tile，可能让 K/V 在片上复用得更充分；也可能增加每 Thread 的寄存器和每 Block 的 Shared Memory，让更多 Block 无法驻留。仅增加 `num_warps` 或 Block 大小，不能保证更快。

**新增假设练习，不是 GPU 规格表**：假设某 SM 可分配 65536 个 32-bit Registers，只按 Register 容量考虑，每 Block 256 Threads；若每线程使用 64 Registers，单 Block 需 16384，可按这项上限驻留 4 Block；若每线程 128 Registers，单 Block 需 32768，按这项上限只剩 2 Block。实际上还要检查 Shared Memory、Max Resident Threads/Blocks、寄存器分配粒度等。

真正可迁移的判断链是：**增加片上复用 → 代码活跃值增加 → Register/Shared 使用改变 → 驻留/Spill/可用并发改变 → 再对照实测性能**。Occupancy 是一个约束指标，不是最终吞吐率。

**恢复问题**：一个方案 FLOPs/Bytes 降低，却因活跃寄存器过多出现 Spill，你应优先检查 generated code、资源报告，还是只盯 Occupancy 百分比？为什么？

### 11. 并行重排必须先保正确性（S04/S05）

```cpp
// Jacobi 风格：读稳定的 A，写不同的 B
B[i] = A[i-1] + A[i] + A[i+1];

// Gauss–Seidel 风格：当前 A 既被读又被改
A[i] = A[i-1] + A[i] + A[i+1];
```

第二段在按 `i` 顺序执行时，后一个位置可能读到已更新的左邻值；随便让所有 `i` 并行，并不保持原来的迭代语义。Red-black 等重新排序方案可能允许更多并行，但每步结果未必等于原来的逐行更新版本。**先明确哪些改变被问题定义允许，再谈更多线程。**

这与 MSA 的 Selection 一样：如果你调整了 DAG、Tile 粒度、分配方式或同步点，需要说明**新的数据流是否保持原来的语义合同**。负载均衡（例如任务成本 `[9,7,3,1]` 的两种分法得到16与10）只回答调度问题，不能代替依赖正确性证明。

**恢复问题**：一个优化把每个 Query 切成更多小任务后负载均衡更好，但每块都要生成额外中间输出；怎样同时评估调度收益、同步成本和归约的结果所有权？

---

## 选读附录 B｜定位入口、恢复题与后续课程边界（可跳过）

### 12. 五个故障定位入口

| 你现在的卡点 | 直接跳到 | 直到能说清什么为止 |
|---|---|---|
| “我知道 Shuffle，但不记得每轮是什么状态” | §1 | Lane 0 的来源集合逐轮 1→2→4→8→16→32 |
| “不知道 Shared Memory 由谁写、为什么要同步” | §2 | Warp0/1 的 Lane0 各写一个 partial，Thread0 合并 |
| “写 Scan 时总担心读写竞争” | §3 | 两个 Barrier 保护的各是哪一条跨线程依赖 |
| “Blelloch Down 的那三行看不懂” | §4 | t 保存的是旧 Σ[left]，而不是新 P[left] |
| “算法 FLOPs 少了却不知道哪儿慢” | §5、9、10 | 同时列 work、launch、IO、barrier、资源与证据范围 |

### 13. 六个短题：不是概念默写，而是复原代码能力

**R1（Shuffle）**：给定一个完整 Warp，`delta=16` 后 Lane 0 代表 `{0,16}`；解释 `delta=8` 后为什么是 `{0,8,16,24}`。不能只说“树形归约”。

**R2（Block Reduce）**：64 Thread 两 Warp，若移除 `__syncthreads()`，构造一个具体执行顺序使 Thread0 读到错误的 `partial[1]`。

**R3（Hillis–Steele）**：输入 `[2,0,3,1]`，手推两轮。尝试去掉循环内的**第一道** Barrier，指出到底哪个 Thread 可能过早覆盖谁要读的值。

**R4（Blelloch）**：对 `x=[2,0,3,1,4,2,1,3]`，说明 Up 结束后 `s[3]` 和 `s[7]` 是什么；根置零后第一轮 Down 的旧值 `t` 是什么；最终 Exclusive 是什么。

**R5（成本判断）**：Hillis–Steele 的有效加法更多、轮数更少；Blelloch 加法更少、轮数更多。在什么条件下前者可能更快？哪些必须去 GPU 测，不能从 Work/Span 直接判定？

**R6（MSA 迁移）**：四个 Query 的 count 为 `[0,3,1,2]`，给出 Exclusive offsets、每段的半开写入区间和总槽数；说明用 Global Atomic 随意分配是否保留每 Query 连续段合同。

**对照结果（答完再看）**：

- R1：Lane8 也在前一轮聚合了 `{8,24}`，因此 Lane0 第二轮吸收的是这一对的 Max。
- R2：Warp0/Lane0 先写 `partial[0]`，Thread0 抢先读尚未由 Warp1/Lane0 写好的 `partial[1]`；访问未正确同步。
- R3：两轮 Inclusive `[2,2,3,4]`、`[2,2,5,6]`；如果 Thread1 抢先把 `s[1]` 从 0 改成 2，而 Thread2 尚未读取旧值，Thread2 的结果会错。
- R4：Up 结束 `s[3]=6, s[7]=16`；根置零后第一轮 Down 使用 `t=6`；最终 `[0,2,2,5,6,10,12,13]`。
- R5：启动/同步成本主导、输入小、Shuffle 实现不同、并发规模不同等都可能逆转单看加法数的结论；需要按正确范围测量。
- R6：`offset=[0,0,3,4]`，区间 `[0,0),[0,3),[3,4),[4,6)`，总长 6；普通逐条 Atomic 抢槽不自动保证按 Query 连续分段。

### 14. S09 是下一阶段目标，不应伪装成已复习过的知识

S09 正式课会把 Transformer/Attention 的性能拆成：①算术工作（含 Index、Selection、Main）；②数据移动（元数据与 K/V Gather、片上复用）；③执行成本（Launch、同步、Host/Device、Backward 等）。需要用真实 Reference trace 和连续/跨步访问实验分辨瓶颈。现有讲义明确这一步还没做完，**本稿只帮你把前置技能带过去，不替代后续 S09 教学或 C01 Gate。**

---

## 资料与证据边界

这份稿件主要按以下 **P3-C01 冻结资料**重新组织，不将我补充的示例冒充历史课堂原话：

- [S01–S09 正式机制讲义](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)：本稿算法、原语、同步、Work/Span 和模型的主要依据。
- [S08 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)：当时记录的具体困难，尤其是 `partial`、Shuffle、两道同步、Blelloch Down 和数字化时间模型。
- [P3-C01 章节合同](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase3/C01/TASK.md)：本章强调能读 CUDA、解释算法与观察成本，不要求一开始独立做完整高性能 Scan。
- [冻结 CURRENT_STATE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md)：S01–S08 与 S09/GPU Gate 的区别。

**本人额外构造的内容**：本稿中 `64GB/s÷128B` 的 100 在途事务、Register Capacity 示例、逐轮 `s[]` 表、六个恢复题的答案，是为了帮助在已有材料基础上重新演算的**新增教学算例/推导**，不是历史代码实测或本人此前独立答题。所有 CUDA 骨架均有特定启动和有效输入合同，并非可直接用于任意生产输入的完整 Kernel。

**本次交付的验收问题**：你能否只看这份稿子，在约 15–30 分钟内恢复**已有算法模型、读代码语义、状态更新、典型错误与成本判断**，而不是被要求重新从 GPU 基础概念开始。若仍嫌浅，下一轮应该围绕具体 Kernel/trace 深挖，而不是增加概念解释。