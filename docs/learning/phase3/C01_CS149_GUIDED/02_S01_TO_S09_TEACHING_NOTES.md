# P3-C01 深度机制讲义：从 Stanford CS149 到 MSA

版本 v2.1。**这是原创教案，不是 Stanford Slide 的替代翻译。**每个 S 单元遵循“具体机器/代码—代价模型—反例—MSA 联系—思考题”，避免在未理解时丢出术语。所有模型的数字均为**教学设定**，不是用户硬件测量。

---

## S01｜为什么并行程序可能变慢？（CS149 L1）

**现象。**某程序单核需要 100 ms。将其中 80 ms 平均分给 8 个核心，剩余 20 ms 串行，理想也只能缩短为 20 + 80/8 = 30 ms，得到 100/30 ≈ 3.33× speedup。即使有 8 个处理器，也不是 8×。假设还须付 5 ms 的通信、任务分配和同步代价，则是 35 ms、2.86×。这些代价与 80/20 的固定分割无关，需要额外解释。

### 1. 从响应时间到总工作量

先区分三种不同的问题：

- **Latency（完成延迟）**：一次任务从开始到结束等多久。
- **Throughput（吞吐率）**：一段时间可以完成多少任务。
- **Efficiency（资源效率）**：用到多少资源，是否接近资源允许的上界。`S(P)/P` 是同类处理器与固定工作量下常见的并行效率尺度，但不能自动表示 GPU 的所有硬件利用率。

为什么不能混为一谈？因为把一段工作分成 8 个独立请求，不一定降低一个请求的延迟；相反，调度器可能只提高每秒完成请求的数量。另一方面，一次任务即使获得 4× speedup，也可能花掉 64 倍硬件资源，此时效率很差。

### 2. Amdahl 何时有效

对固定问题、固定串行比例 `s`、理想均匀并行部分，有 `S(P) <= 1/[s + (1-s)/P]`。当 `P→∞`，上界 `1/s`。但是所谓“不可并行部分”可能包含算法依赖，也可能只是当前实现的串行化。我们可以通过重构改变它；不能把一次 profiler 测出来的 CPU 比例当作永恒的硬件定律。

### 3. Work/span 的第二套视角

把程序表示为 DAG。**Work W** 是所有节点执行代价之和；**Span D** 是依赖图最长路径的总代价。对 P 个理想同速执行单元，运行时间下界为 `T_P >= max(W/P, D)`，不是任何调度都能达到下界。并行性 `W/D` 只是可利用并行度的一个估计，不能替代实际 load balance、cache 或通信成本。

举例：四个 cost=4 的独立 score 任务后，必须进行一个 cost=2 的全局 selection，然后执行一个 cost=6 的 main 任务。`W=4*4+2+6=24`；关键路径 `D=4+2+6=12`；4 核下理论下界 `max(6,12)=12`。四个 score 的确能并行，但 main 不能被“8 核机器”自动拆成八份；同一 query 的 selection 未完成之前，也不能凭空知道最终 top-k。

### 4. 三种导致失速的不同原因

- **依赖约束**：span 大；可考虑重新设计任务或算法。
- **通信/同步**：处理器需要合并中间结果或等待；可尝试聚合消息、减少跨边界数据。
- **工作分配与粒度**：有任务却无人执行、任务太小调度成本占主导；可调节 grain size 或动态调度。

[MSA 迁移] P1 Reference 比 dense SDPA 慢，不能据此认定“计算减少无价值”；先拆分 `score、selection、gather、Main` 的 CPU/GPU 时间。已有 P1-C05 的 2.65× 逻辑 Main FLOPs 优势与数千 kernels/大量 DtoH 的记录，只是提出瓶颈假设的起点，不能将单次运行概括成稳定 speedup。

**先回答的题：** 一个程序 `T1=120ms`，串行 30ms、可并行 90ms，P=6，启动/同步固定 12ms。计算理想和实际 speedup；告诉我“增加处理器”能不能消除 12ms。拓展：如果要改算法，应该优先压缩哪些代价？

---

## S02｜什么叫“更多执行单元”？（CS149 L2，L3 的处理器部分）

**现象。**运行 `y[i]=x[i]*a+b`，`i=0..1023`，很容易并行。但循环 `x=x*2` 连续执行 1024 次，虽也是 1024 次乘法，却有连续的真实数据依赖，无法按同样方式分发。问题首先不是 GPU 能有多少 cores，而是**指令之间有没有独立性**。

### 1. 一个最小 CPU 处理器

取指/译码决定下一条指令，寄存器保存正在使用的数据，ALU 执行算术，load/store 连接内存。假定一条 `load r1,[addr]` 需要等待，紧随的 `add r2,r1,1` 就不能在值产生前完成。若同时有 `mul r3,r4,r5`，它与 load 结果独立，处理器就可能先执行它。

**ILP（instruction-level parallelism）**：同一指令序列中可以同时执行多少互不依赖的操作；乱序执行/超标量硬件试图找到这些独立指令。ILP 受指令链约束，不等于数据上可以开几千个线程。强调：在本教学中“可以先执行”不意味着可以违反程序应呈现的结果或 memory ordering。

### 2. 三种不同的并行方法

- **Multi-core**：多个独立执行核心各跑自己的指令流；有各自状态与缓存，可能共享较高级缓存/主存。CPU 并行任务之间可以有完全不同控制流。
- **SIMD**：一条向量指令在多个数据 lane 上应用操作，适合同结构的独立元素运算。若 lane 有条件分支，需要掩码、重排或分支处理，不能假设 8-lane 就一定 8×。
- **Hardware multithreading**：一个核心存放多条线程的执行上下文；某条线程因内存等待停住时，机器可以运行另一线程。它主要是为了提高单元利用率和吞吐，**不会把原始 load 本身的物理延迟变成零**。

再区分 **pipeline**：让不同指令在流水线不同阶段重叠，主要提高生产速率；它不意味着一个依赖链的延迟会等比例减少。

### 3. ISPC 作为模型与实现的桥

CS149 L3 通过 ISPC 区分 programmer-facing 的 SPMD program instances 与硬件 SIMD lanes。可写成“每个逻辑实例处理一个 i”，实现端再把实例映射到向量 lane。**一套语言抽象不能保证底层真的是独立 CPU 核**；映射和执行资源是两层知识。

[MSA 迁移] Q head 和 query row 可能是逻辑并行维度；但同一个 query 的 online-softmax 累加存在跨 tile 的递推依赖。把循环复制成多份并不会自动消除状态合并要求。P3-C04 就需要选择是行内串行迭代还是跨块并行后归约。

**问题：** 假设 SIMD 8-lane 执行 8 个独立元素，各 lane 工作量完全相同；另一组 8 个元素中仅 lane0 要执行 10 次额外迭代。为何两组的速度提高可能差别很大？它与 8 个独立 CPU 核的分配有何不同？

---

## S03｜为什么“延迟高”不等于“带宽低”？（CS149 L3）

**现象。**内存系统可能第一次返回数据需要很长时间，却能够以很高速度连续传输大量数据。好比快递首件需要几天、但系统每天能处理一万件；首包延迟和流水吞吐是两个量。

### 1. 单次请求 vs 多个在途请求

若每次 memory transaction 需要 L 秒才能完成、目标吞吐为 R bytes/s，则系统需要近似 `R×L` bytes 的未完成数据处于传输流水线（Little's law 的容量直觉）。例如理论设定 `L=200ns`、`R=400GB/s`，得到 `80KB` 的在途字节需求。这不是 GPU cache 容量、也不是某张卡的实测带宽；只是演示：**必须有足够多的独立请求，才能接近服务能力上限**。

当同一个线程下一次地址依赖于上一次 load 的结果，即 pointer chasing，它无法产生足够并行的请求。即使 HBM 峰值带宽极高，程序仍可能慢。反过来，一万个相互独立的请求可能隐藏大部分等待，但会增加缓存压力和资源竞争。

### 2. 为什么硬件多线程有用

一个执行上下文的下一指令因 load 依赖停住，warp/线程调度器选择另一条已经准备好的执行流，可以填补流水线空挡。这里“切换”不是让第一条请求瞬间完成；只是把不可用的时间用于其他有用工作。硬件要为这些并发工作保留寄存器或执行上下文，因此隐藏延迟与资源占用存在直接冲突。

### 3. 同为“随机访存”，也不必然同样慢

需要问三个问题：(1) 请求是否合并成少量内存事务？(2) 地址是否有重用而命中缓存？(3) 独立请求是否足以隐藏 latency？“非连续”不等于必然访存主导；是否 bandwidth-bound 需要真实实验。

[MSA 迁移] 稀疏 `block_ids` 可能让 K/V gather 跨距较大；但块内 token 地址连续、GQA group 可以复用共享 K/V。通过合适的 work mapping 和 tile，逻辑上的“稀疏随机”不一定等于每个标量都触发独立 global transaction。

**问题：** 当一条链式 load 每次依赖前一步地址时，在程序里继续增加相同类型的单条链，为什么未必改善带宽利用？如果改为并行维护 64 条独立链，情况可能如何变化？

---

## S04｜哪些代码能并行？不能先问线程数（CS149 L4）

**现象。**两个读写同一数组的循环，看起来每个 i 都独立。但“读的是旧数组，还是正在变化的数组”决定了答案。

### 1. 先画读写边，而不是先重写代码

对 `B[i]=A[i-1]+A[i]+A[i+1]`（输出另一个 buffer）而言，各个 i 从不变的 A 读取，只要 B[i] 不重叠，就具备 straightforward data parallelism。改成 `A[i]=A[i-1]+A[i]+A[i+1]` 的 in-place 版本，则沿 i 有读写依赖：在串行顺序下，后一个 i 会读取已更新的左邻元素。平行化要么保留依赖顺序，要么明确允许算法语义改变。

### 2. CS149 L4 的重要案例：Gauss–Seidel

Stanford 官方用二维 Gauss–Seidel 网格迭代说明：初看所有网格点可并行，其实就地更新会读取邻点；通过 **red-black coloring**，在合适的 stencil 与更新定义下同色邻点可以并行，完成一色后再处理另一色。这个变换改变了更新顺序，不必然与原始 lexicographic Gauss–Seidel 每一步数值相同。必须先依据数学问题确认它仍为可接受的迭代算法。**“更并行”绝非自动等价。**

### 3. 算法 DAG vs 运行任务的 DAG

DAG 顶点可以是单个标量操作，也可以是一个 tile、一次 kernel 或一组工作。粗粒度顶点减少调度开销，却可能损失可利用并行性；细粒度顶点提供更多调度空间，却增加管理/通信。DAG 的节点定义本身就是性能设计选择。

[MSA 迁移] 对同一 query/group：score tiles → global block ranking/mandatory local handling → canonical support → gather and Main。不同 query 之间可有独立性，但 top-k 选择的真正边界不能绕过。将每个 score tile 的结果当最终 support 并提前 Main，是错误的 DAG，而不是优化。

**问题：** 读源 A 写目的 B 的 stencil 与同地更新 A 的 stencil，哪一个更容易对所有 i 并行？若你愿意改变算法语义，能否通过双 buffer、颜色划分或波前调度重新获得并行性？代价分别是什么？

---

## S05｜更多小任务并不等于更高利用率（CS149 L5）

**现象。**有四个相互独立任务，执行时间为 [9,7,3,1] ms，两个 worker。静态粗暴分组 `(9,7)|(3,1)` 使最大组需要 16ms；若动态平衡成 `(9,1)|(7,3)`，仅需 10ms（不计调度成本）。但是工作均衡后仍可能有 cache/locality 损失，不能无条件宣称动态调度更快。

### 1. Work balance vs schedule overhead

两端都可能失败：每个任务太粗，大量 worker 提前空闲；每个任务太细，创建/出队/同步的成本超过真正算术。对一个总 work 为 W 的工作，理想 `W/P` 只是下界，额外的调度成本、关键路径和 cache miss 均可能阻止达到它。

假设 100 个小任务，每个 0.01ms，而创建/分发一个任务花 0.02ms，那么无论你有多少计算核心，调度端就已经比真正的工作贵。若把十个连续小任务合并成一个 chunk，会减少任务数，但必须重新检查依赖和不均衡。

### 2. Fork-join 和 work stealing 的用途

Fork-join 适用于递归、分治：spawn 子任务，之后 sync。Cilk-style work stealing 允许空闲 worker 从其他 worker 的队列取任务，提高不均匀负载下的完成效率。steal 仍有锁/原子/缓存与迁移开销。**解决的是任务分配，不是任意算法依赖**。

### 3. GPU 为什么不能简单照搬 CPU worker 队列

GPU 运行中 thread block 的驻留、每个 block 的寄存器/shared memory 需求、跨 block 等待的 forward-progress 问题，会影响能否安全设计 persistent worker。P3 先理解 regular tiling 与有限变长 support；P4 才探索 bounded queue、worklist 与同步语义。

[MSA 迁移] 固定 `k` 并不说明每个 query 的有效 `valid_count` 或实际 K/V 工作量相同。按 query 映射可能不均衡；按 support block 映射又会产生合并输出的问题。每一个映射方案都须写明谁拥有 O/LSE、谁负责归约。

**问题：** 32 个 query 的非空 support 大小有 28 个为 1、4 个为 16。让每个 CTA 承担一个 query 与让每个 CTA 承担一个 block 任务，分别会在哪儿付出代价？暂时不要假定后者一定更优。

---

## S06｜Locality：少做一次访存可能比少做十次计算重要（CS149 L6）

**现象。**两个连续 elementwise kernels：`z = f(x)`、`y = g(z)`。若每个元素为 4 bytes，x→z 需要读取 x 的 4B、写 z 的 4B；z→y 需读 z 的 4B、写 y 的 4B，总流量估计 16B/元素。融合成 `y=g(f(x))`，理论上可减少中间 z 的写回和重读，变成 8B/元素。节省的是**逻辑全局内存 traffic 的模型值**，并不等于实测 DRAM traffic 恒为 2× 减少（cache、编译优化、写分配会改变实际事务）。

### 1. Arithmetic intensity 与 Roofline

`AI = useful FLOPs / bytes moved`，必须说明 bytes 是哪一级存储边界。Roofline 的粗上界是 `Performance ≤ min(Peak FLOP/s, AI × Sustainable Bandwidth)`；这一上界假定同一计量边界，不能用 cache 层面的 byte 计数乘外部 HBM 峰值带宽。AI 增大不一定加速，因为依赖、occupancy、启动开销和实现效率可能主导。

### 2. Locality 有空间和时间两层

- **Spatial locality**：相近数据被相近执行流使用，以较少 memory transactions 利用连续访问。
- **Temporal locality**：加载的数据在被逐出前多次使用。

Tiling 把一个大工作域切成能留在快层级存储中的子问题。矩阵乘法常通过复用一个 Q/K tile 中的元素减少重复加载，而不是仅将计算“切得更小”。但是 tile 太大会增加寄存器/shared memory 占用，从而减少并发 resident blocks。

### 3. Communication 和 contention

并行任务并非相互独立地运行；多个 worker 同时写一个地址可能需要 atomics，也可能发生争用。共享一个缓存行的不同 CPU 变量也可能相互干扰（false sharing，后续 L14）。Async send/receive 可以和计算流水重叠，但只有当任务图允许独立进展、数据依赖得到满足时才可行。

[MSA 迁移] Dense SDPA/FlashAttention 的核心改进之一是把局部中间计算和归约放进融合执行，避免完整 NxN score/P 的全局物化。Sparse Main 除了 FLOPs/bytes，还需要处理 metadata、稀疏 gather、tile 内稳定 softmax 状态、甚至 GQA 组复用；不能把“理论只读 K/V 两次”当实测结论。

**问题：** 设融合后需更多寄存器，SM 可同时驻留的 warps 减少一半。哪种条件下 fusion 仍可能更快？何种实验可以区分“内存节省”与“并发损失”？

---

## S07｜把抽象的并行工作放到 GPU（CS149 L7）

**现象。**CUDA kernel 启动 4096 个 thread blocks，每个 block 128 threads。这不是硬件瞬间就有 4096×128 条独立执行 pipeline，而是待调度的逻辑工作。GPU 将 block 安排到可驻留的 SM，block 内线程按 warp（NVIDIA 通常 32 threads）组织执行。

### 1. 四级层次及其约束

- **Grid**：一次 kernel 启动的逻辑 block 集合；它不是一块实体硬件。
- **Thread block / CTA**：同步与 shared memory 的重要边界；同一 block 的线程可用 block scope 的 barrier 合作。
- **Warp**：SIMT 执行的关键组织单位；一般 32 个 CUDA threads 共享指令发布路径。遇到分支，可能需要逐路径掩码执行；它与任意 CPU thread 不是同一抽象。
- **SM**：存放 resident blocks/warps，提供寄存器、shared memory、warp schedulers、执行/访存资源。CTA 分配受每 block threads、registers、shared 等资源限制。

### 2. Latency hiding 与 Occupancy

Occupancy 常指 resident active warps 相对该 SM 支持上限的比例；它描述有多少潜在执行上下文，却不等于达到峰值 ALU/内存吞吐。若只有很少 ready warps，执行单元可能闲置；但若已有足够的独立指令和良好 tile reuse，继续提高 occupancy 可能没有收益。寄存器泄漏到 local memory（spill）又会使高 occupancy 优化适得其反。

### 3. Coalescing 的正确直觉

32 lanes 各读连续 FP32 值，请求地址覆盖 128B；若 32 lanes 各读间隔 32 个 FP32 的位置，覆盖的地址跨度大得多，通常需要更多内存事务。注意：两者**线程请求的有效字节**都为 128B，差别在 memory transaction、cacheline、sector、对齐和 cache 命中；不能凭 stride 算出具体 HBM 读字节而不看设备。

### 4. Triton 与 CUDA 抽象不等价

Triton 的 `program_id` 是一个 program instance 的标识，它的执行最终映射到 CUDA CTA/warps 等 GPU 资源，但不能认为一个 Triton program 就是一个 CUDA thread，或 `num_warps` 仅是任意装饰参数。layout 决定逻辑张量元素如何分配给 lanes/warps；C02 将通过生成 IR/PTX 观察这些映射。

[MSA 迁移] 如果 one-CTA-per-query，query 内连续访问 K/V tile 可能改善 coalescing；但 valid_count 不同造成不均衡。同理，若 per-head CTA，组内共享 K/V 未必真正物理复用；这进入 C04/C05 的独立设计任务。

**问题：** 同样一个 kernel 从 4 warps/CTA 改成 8 warps/CTA，延迟可能变快、变慢还是不变？至少列 3 个需要监控的变量，说明为什么不能只看活跃线程数量。

---

## S08｜Reduction 和 Scan 为什么是并行编程的基本语法？（CS149 L8）

**现象。**把一组数相加很容易理解，但在并行机器上，它关心谁产生局部结果、谁合并。变长稀疏工作则还需要“每段在输出中的起始位置”，这就是 prefix scan 的核心用处。

### 1. Data-parallel primitives 和复杂度

- `map`: 每个元素独立变换；通常天然无跨元素写冲突。
- `reduce`: 多个输入生成一个结果；如果二元算子满足结合律，可用树形归约降低 span。浮点加法并非严格结合，换序可能改变舍入结果。
- `scan`: 对每个位置计算前缀聚合；输出长度不变，是高效并行 compaction/分配 offsets 的基础。
- `filter/stream compaction`: 先算每元素是否保留，再 scan 得到紧密写入位置。
- `groupByKey/segmented reduction`: 将相同 key 的元素聚集/分别归约，涉及排序、直方图或分桶的设计权衡。

### 1.1 S08 的必修机制链：先弄清执行，再判断效率（2026-10-30 补充）

> 本补充源于 S08 讨论中暴露的实际 gap：原讲义的树形 reduce 描述没有讲明“哪些 lane 持有结果、warp 数据如何交换、shared 数组由谁写、何时需要 barrier”。不可仅凭理论 Work/Span 就跳到 Scan 或复杂 Kernel。先完成下列桥接，再用原来的 Scan 例题。

**A. 数学归约树与线程映射是两个不同对象。**

- 数学上 max 的有效子问题规模由 32→16→8→4→2→1；Work 为 31 次有效的二元合并，Span 为 5 层。
- CUDA 执行上，32 个 lane 不一定逐轮“退场”；典型 shuffle-down loop 中 32 lane 都调用 5 轮 shuffle/max，但只有 lane 0 在最后保证持有完整 max。数学上的有效子树数量下降，不等于每轮执行指令的活跃硬件 lane 数下降。
- 另一种 all-reduce 使用 XOR/butterfly shuffle；所有 lane 都能获得完整结果，通常不是只为一个写入者求 max 时最小的必要工作。要求 learner 比较这两种结果所有权，不能把二者混淆。

**B. Warp 内：private register → shuffle → private register。**

- 每个 CUDA thread 有自己的局部寄存器值 `v`；`__shfl_down_sync(mask, v, delta)` 读取同 warp、指定 lane 提供的 `v`，将返回值保存到调用线程自己的寄存器，不经 shared memory。必须保证源 lane 和 mask 中的参与者按 CUDA 合同执行；shfl 的同步约束不等于一般 memory barrier。
- 精确跟踪 8 lane 的小例子，再扩展到实际 32 lane（delta=16/8/4/2/1）；每轮标注源 lane、目标 lane、旧值与新值，最后明确 lane 0 拥有结果。
- 代码级最小锚点：`v = max(v, __shfl_down_sync(mask, v, delta));`。先理解它如何实现一轮，再讨论循环。不能在第一次接触时只给黑箱 intrinsic。

**C. Block 内：每个 Warp 一个结果槽 + 明确的唯一写入者 + barrier。**

- 示例为 **64 threads/block = 2 warps**：`warp_id = threadIdx.x / 32`，`lane_id = threadIdx.x % 32`；`__shared__ float partial[2]` 是程序员声明的 block-shared 临时数组，并非 CUDA 预置变量。
- 仅每个 Warp 的 lane 0 执行 `partial[warp_id] = warp_max`，所以两个地址的 write ownership 分别归 warp0/lane0 与 warp1/lane0；`__syncthreads()` 必须由整个 block 的所有非退出线程共同到达，不能放在 `if(lane_id==0)` 中。
- barrier 后由 thread 0 读 `partial[0]`、`partial[1]` 做最后合并。区分“发生了存储”与“其他线程已保证可见”。使用共享内存不等于自动同步。
- 对照：若单 warp 使用 shuffle 寄存器通信，通常不需要额外 block barrier；若 warp 内通过共享内存完成跨线程读写，则需匹配正确的 warp/barrier 内存顺序。

**D. Grid 层：无普适的普通 block 间 barrier。**

- 跨 block 的正确最小方案是第一 kernel 输出各 block 的 partial 到 global memory，第二 kernel 在同一 stream 的前序结果完成后继续归约。
- 原子操作、cooperative launch、cluster 等替代方法存在，但需明确限制和正确性合同；S08 不深入 C++ memory_order、forward-progress、lock-free 原语与复杂单 kernel 全局同步。

**E. 把正确性验证和性能实验连起来。**

- 首先检验边界元素数、写入所有权、mask 合法性、跨 warp 等待、block 非整倍数、单与双 warp 数值 parity。
- 再比较单线程、单 warp、block/shared 和分 kernel 方案，记录元素数与 block 数、kernel 时间、同步次数和额外全局访存；不能只靠“shuffle 更快”下结论。
- 看一眼编译结果中的 `shfl.sync` / `bar.sync`（只要求识别作用，不要求手写 PTX）。C02 才负责系统学习 layout/IR/PTX 和 Triton kernel 实现。

**验收点：** Learner 能在不看答案时，给出 64 个输入的线程→寄存器→warp result→shared result→block result 的每层数据所有权、一次必要 barrier 的位置、若屏障错误的失效模式，并区分 shuffle-down (lane0 输出) 与 butterfly all-reduce (所有 lane 输出)。正确后进入 Scan：count→exclusive scan→write offset→scatter 的输出所有权。此处不凭一次对话判定跨周知识保持成功。

参考：NVIDIA CUDA Programming Guide 的 Warp Shuffle、Warp Synchronization、Block Synchronization，以及 Independent Thread Scheduling 章节。

### 2. 先不谈 MSA：Scan 解决的现实问题与最小代码（教学顺序修订 2026-10-30）

**第一步：为什么需要 Scan。** 四个人分别要把 `[2, 0, 3, 1]` 件商品放进一排连续、编号为 0–5 的货架。Reduction 只给出总数 6，无法告知各人起始位置；**Exclusive Scan** 算出起点 `[0, 2, 2, 5]`，各人独占半开区间 `[0,2)、[2,2)、[2,5)、[5,6)`。第二个人零件商品，与第三个人起点同为 2，但不写入所以不冲突。Scan 可提前分配不重叠写入区间，而不要求多个生产者抢一个 append 指针；这是一种算法选择，并非对所有小规模输入都比 atomic 更快。

**第二步：区分两种前缀。** Inclusive Scan 得 `[2,2,5,6]`（包含自己）；Exclusive Scan 得 `[0,2,2,5]`（不含自己），恰好作为区间起点。Serial reference：`running=0; for(i=0;i<n;++i){ offsets[i]=running; running+=counts[i]; }`。先会手推，再问如何把串行 `running` 依赖变成并行通信。

**第三步：Hillis–Steele 的 4 个 Thread 手推。** 每个 Thread 负责一个位置，同一轮只能使用**上一轮**的状态；`distance=1` 后 `[2,2,3,4]`，`distance=2` 后 `[2,2,5,6]`。一个输出位置的前缀信息覆盖范围逐轮扩大。对 4 个元素为两轮；一般 n 个元素，该算法的 work 为 `O(n log n)`、并行深度 `O(log n)`，不应误称 work-efficient。

**第四步：机制与 CUDA 代码逐行对应。** 下面仅用于理解，启动合同为 `exclusive_scan_4<<<1,4>>>(counts, offsets)`：一个 Block、4 Threads、4 个有效整数；`counts` 和 `offsets` 指向 GPU 上**不重叠**且足够大的数组。不是任意 n 的通用 Kernel。

```cpp
__global__ void exclusive_scan_4(const int* counts, int* offsets) {
    int tid = threadIdx.x;     // Thread 0~3，负责索引相同的输出
    __shared__ int s[4];      // 当前 Block 共用的中间状态
    s[tid] = counts[tid];      // Global → Shared，每个 Thread 写一个槽位
    __syncthreads();          // 确保初始化完成，后续才能互读
    for (int distance = 1; distance < 4; distance *= 2) {
        int self = s[tid];     // 本轮旧状态，读到当前 Thread 私有变量
        int left = (tid >= distance) ? s[tid - distance] : 0;
        __syncthreads();      // 所有 Thread 读完旧状态后才能覆盖 s
        s[tid] = self + left;  // 每个 Thread 只写自己负责的 s[tid]
        __syncthreads();      // 所有写入完成才可开始下一轮
    }
    offsets[tid] = (tid == 0) ? 0 : s[tid - 1]; // Inclusive → Exclusive
}
```

- `tid` 是 Block 内 Thread ID；`s` 是 Block 共享数组、`self/left` 是当前 Thread 私有局部值（通常驻留寄存器）；`offsets[tid]` 由该 Thread 独占写入。
- 第一次 Barrier 防止某个 Thread 太早覆盖 `s`，使邻居在同一轮读到新值；第二次防止某个 Thread 太早进入下一轮，读到尚未更新的值。
- **Barrier 不保证所有 Thread 同时开始下一条指令**；它保证相同 Block 中全部参与线程到达同步点，并使同步点之前的相关内存写入对这些线程可见。不能用一句“加 sync 就不会有数据竞争”替代分轮读写分析。
- 最终转换不是原地右移：大家从只读的 `s` 取上一位置、写入独立的 `offsets`；因此本次右移不破坏还没有被其他线程读取的 `s`。如果改成 `s[tid] = s[tid-1]` 的就地更新，必须另行处理读写竞争。
- 该示例为**讲清机制的教学版本**，同步/Shared Memory 开销很大；此刻只要求读懂、追踪、指出 race 和边界，不要求 learner 从零写通用 Scan。

**第五步：与 Reduction 比较成本与执行映射。** Reduction 最终通常由单一所有者写一个结果；Scan 每个位置都要拥有前缀结果。Hillis–Steele 每轮最多 n 次合并、共 `O(n log n)` work。**Blelloch / work-efficient scan** 以 upsweep（求各子树和）和 downsweep（分发前缀）两段树结构做到 `O(n)` work 和 `O(log n)` span（适当实现及通常假定 2 的幂长度），但增加数据交换阶段与同步，故不能仅凭理论 work 推断小 n 时更快。先对照复杂度、数据移动与 barrier；完整高性能实现、Warp Shuffle Scan 和分层多 Block 实现在 C02/P4 才做代码工程化，不作为本章从零编码门槛。

**第五步补充：必须用同一棵树展示 Up 的信息怎样真正被 Down 消费。** 学员已经理解“先二分汇总、再反向展开”，但只画两张分别标 Σ/P 的树，无法知道 Down 的右子节点 `+6` 究竟从哪里读取。修订为如下图解合同（先用二维概念账本，最后再映射到真实 `s[]`）：

- 对每个区间节点，`Σ[a..b]` = **Up-sweep 早先计算的此区间总和**；`P[a..b]` = **Down-sweep 分发来的区间之前的累计和**。它们语义不同，图中分别标记“历史区间和”和“当前前缀”。
- 最重要的公式是 `P[left] = P[parent]`，`P[right] = P[parent] + Σ[left]`。**右子区间需要的是左兄弟在 Up 时保存的总和，并不是左兄弟当前的前缀**。
- 8 元素固定例 `x=[2,0,3,1,4,2,1,3]`：根 `Σ[0..7]=16`、置 `P[0..7]=0`；首轮分成 `P[0..3]=0` 与 `P[4..7]=0+Σ[0..3](6)=6`。第二轮左父区间 `[0..3]` 分得 `P[0..1]=0`、`P[2..3]=0+Σ[0..1](2)=2`；右父区间 `[4..7]` 分得 `P[4..5]=6`、`P[6..7]=6+Σ[4..5](6)=12`。第三轮四组分别使用左叶子和 `Σ[0]=2,Σ[2]=3,Σ[4]=4,Σ[6]=1`，得到 `P[0..0]=0,P[1..1]=2,P[2..2]=2,P[3..3]=5,P[4..4]=6,P[5..5]=10,P[6..6]=12,P[7..7]=13`。
- 特别追踪叶子 `[5]` 的 Down 路径：`P[0..7]=0` → 进入右半 `[4..7]`，加 **Up 保存的** `Σ[0..3]=6` → 进入左半 `[4..5]`，不加 → 进入右叶 `[5]`，加 **Up 保存的** `Σ[4]=4` → `P[5]=10`。用颜色/箭头指明每个 `+Σ[left]` 的数值来源，避免只画全树数值不画依赖。
- **物理存储澄清**：概念图允许在同一节点同时显示 `Σ` 与 `P` 以解释因果，但最小 Blelloch CUDA 实现没有复制两棵树；它只在 `s[8]` 上原地复用槽位。根 `s[7]=16` 被写成 `0` 后，`s[3]=6` 仍保存左区间和，供第一次下传读取。执行 `t=s[3];s[3]=s[7];s[7]+=t`，使 `s[3]=0,s[7]=6`。之后 `s[1]=2,s[5]=6` 仍是下一层尚未被消耗的子区间和。先读旧左和到私有 `t` 再覆盖、每层 block barrier，保证原地更新正确。强调原地覆盖可行的原因是**旧和在恰当层级被恰好消费后才可覆盖**，而不是两个数组都永久存在。
- 在实际授课中优先用可逐层操作的 **同树双标签图/数据依赖箭头**：一条代表 Up 历史 Σ 的来源、一条代表 Down 当前 P 的传播；显示某轮的“父 P → 左 P = P、右 P = P + 旧左 Σ”，并列出本轮前/后 `s[]` 快照。在树读法没有建立前，暂缓更复杂的 Scan code rewrite 和性能模型。

**第五步再补：无数量级就不能选择算法——GPU Scan 规模与成本心智模型（2026-10-30）。** 用户指出此前只谈 `O(n)`/`O(nlogn)` 与轮数，没有给出单指令、Warp Shuffle、Shared Memory、Block Barrier、Kernel Launch、Global Memory 的可比较尺度；这不满足 S08 性能判断 gate。**在解释比较之前务必先交代：没有跨硬件、跨实现的固定 n=某值 的切换点，不能把未测的 cycles/µs 说成 A4000/A6000 实测。**

1. **成本层级（只作数量级直觉，不直接相加）：** GPU 以约 GHz 的时钟运转，单周期量级约 1ns；寄存器整数/FP32 运算常为几个时钟周期的数据依赖量级（吞吐和延迟不同）；Warp Shuffle 是 Warp 内专用寄存器交换指令而非 Block Barrier，通常避免 shared-memory 中介；Shared Memory 是片上，但会受 bank conflicts/访存指令影响；`__syncthreads()` 不只有指令本身，还要等最慢 Thread/warp，无法给普适固定 ns；HBM load 的依赖延迟可达数百时钟，但多个在途请求可掩藏；单独 launch 的 CPU/GPU 开销常为**微秒级**而不是 ns 级，NVIDIA 的某 CUDA Graph 指南用节省每次 launch ~1–5µs 作估算（平台、同步、测量方式不同会显著变化）。`__syncthreads()` 的 8.x **throughput** 文档是每 SM 每时钟 16 operations，此值**不是**某次屏障的 latency，也不能直接乘倍数得具体 kernel 时间。来源：NVIDIA CUDA C++ Programming Guide 12.6 §5.2/5.4.3；NVIDIA CUDA Graph Best Practice Quantitative Benefits；NVIDIA GPU Gems 3 Ch39。不要给单次 Shuffle/Shared/Barrier 虚构固定 cycles。
2. **两个坐标轴**：`n_{​segment}`（每组扫描的长度）vs `segments`（独立组数），不是仅看全部输入元素数量；附加 `items/thread`、线程/Block 数、dtype、Warp/Block 或 Grid 通信边界。长度 <=32 且每 lane 一个元素可用单 Warp Shuffle；几十～数百/数千可能以多个元素/Thread 或多个 Warp 的单 CTA 实现（没有硬固定边界）；跨 CTA 时需考虑分块扫描+block sums+prefix fixup，或更高级单次扫描算法，不能只把单 CTA Blelloch 循环做 n 倍扩展。
3. **在相同语义、相同数据尺寸与假定 n 为 2 次幂时数有效合并：** Hillis–Steele `W_H=n*log2(n)-(n-1)`、`D_H=log2(n)`；Blelloch `W_B=2(n-1)` 计入 up 和 down 的加法（downsweep 还有交换/移动）、`D_B=2*log2(n)`。例：n=32，H:129 加法 /5轮，B:62加法 /10轮；n=128，H:769/7，B:254/14；n=1024，H:9217/10，B:2046/20。运算数不是指令发射数；原样 Shared Memory Hillis–Steele 和 Warp Shuffle 实现的测量不能直接当同一算法的硬件成本。
4. **实际选择（非 benchmark 断言）：** 小组、少数独立 scan 且延迟敏感时偏向 `WarpScan`（通常有 SHFL，避免跨 Warp Block Barrier），传统 Hillis–Steele 的概念变体适合理解与部分低延迟实现，但不能说 CUB WarpScan 就等同原生 Hillis–Steele；多组或较长扫描、吞吐优先时比较 warp-aggregated/raking/work-efficient variants，优先 CUB BlockScan 已调实现，再在真实需要时手写；规模跨 Block 时必须转向 DeviceScan/分层方案。CUB BlockScan 官方算法 `BLOCK_SCAN_WARP_SCANS` 标注 low latency，`BLOCK_SCAN_RAKING` 标注 high throughput；`ITEMS_PER_THREAD` 增加局部性也增加寄存器压力。
5. **粗成本模型**：`T ≈ T_launch + T_device_critical_path`，其中 device critical path 受轮次×真实通信/同步等待、每级发射指令、数据流量/吞吐、占用/调度共同影响；这些项可重叠，不能把理论 W 直接乘“单条加法 latency”当 kernel 延迟。若额外一次 launch 需要微秒级而某组扫描只需很少片上指令，先考虑 fusion/批量处理；若数据量足够大，访存带宽和多 CTA 并发可能是主导。
6. **P3-C01 的证据要求（无需现在写三个完整 scan kernel）：** 形成假设表：若单 warp 32、跨 warp 128、单 CTA 1024、跨 CTA 1M，每种预计同步在哪一层、负载哪里受限、会优先用哪种 CUB/warp/block/device 实现，哪些依据可由 CUDA API/Profiler 推翻。实机仅在本章原定 CUDA Event/Profiler 实验中观察短 kernel launch 与 device 时间，不能假定每个 Scan 的实测拐点已知。后续 C02 真正编译对照不同 primitive 时按同一 correctness、同一 dtype、热身和事件计时，尺寸 sweep 才决定切换点。

**官方依据**：NVIDIA CUDA C++ Programming Guide 12.6 `https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html`；CUB BlockScan `https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockScan.html`；CUB WarpScan `https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1WarpScan.html`；GPU Gems Ch39 `https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda`；NVIDIA CUDA Graph launch estimate `https://docs.nvidia.com/dl-cuda-graph/latest/cuda-graph-basics/quantitative-benefits.html`。

**第五步算账示范：给出能代入数字的时间模型（2026-10-30 补足）。** 课程不应停留在“Shuffle 更快 / barrier 更贵 / work 少”定性描述；必须展示两算法**每类时间成本的显式项、计算样例及交叉位置**。统一比较前述 naive shared-memory 教学实现：Hillis–Steele 每轮先读旧 `s`，一次 barrier 后写 `s`，再一次 barrier 进入下轮；Blelloch 每一树层一次 barrier，根节点初始化之后额外一次 barrier。初始化 `s` 的共同 barrier 不计入两方案差异。两者只考虑 2 的幂长度且一 CTA 内实现。

构造**教学假设，绝非 A4000/A6000 实测**：Kernel launch 3µs，输入+输出共同成本 0.15µs；每次 block barrier 有效等待 70ns；每轮固定控制/寻址成本 20ns；每 ns 全 block 的有效加法吞吐 8 ops/ns。非常粗糙地按 `T≈T_launch+T_IO+N_barrier*t_barrier+N_round*t_round+W/R_add` 相加，实际这些项可能重叠，单 CTA 有效吞吐依活动 lanes 与 occupancy 变化，绝不是严格 GPU 执行时间公式。Hillis–Steele `N_round=log2(n), N_barrier=2log2(n), W=nlog2(n)-(n-1)`；Blelloch `N_round=2log2(n), N_barrier=2log2(n)+1, W=2(n-1)`（仅计算合并加法，不包含 down-sweep 值搬移）。

| n | Hillis–Steele 成本分解 (µs) | Blelloch 成本分解 (µs) | 在假设模型下谁快 |
|---|---|---|---|
| 32 | 3+.15+.70+.10+.016=**3.966** | 3+.15+.77+.20+.008=**4.128** | H 快约 .162µs |
| 256 | 3+.15+1.12+.16+.224=**4.654** | 3+.15+1.19+.32+.064=**4.724** | H 快约 .070µs |
| 512 | 3+.15+1.26+.18+.512=**5.102** | 3+.15+1.33+.36+.128=**4.968** | B 快约 .134µs |
| 1024 | 3+.15+1.40+.20+1.152=**5.902** | 3+.15+1.47+.40+.256=**5.276** | B 快约 .626µs |

数学交叉在 **256 与 512 之间，只对自造参数和 naive 具体代码成立**。真正单 Warp 执行时，H 的 shfl-up 实现可避免 block barrier，瞬间改变模型；Blelloch 的 down-sweep 不止加法，还要寄存器保存、Shared Memory 写入；大规模时每轮实际有效并发加法吞吐也不恒为 8 ops/ns。**不能把此 crossover 当 GPU 硬件事实。** 同一设备上测量每个实现真正的 device time 和 bottleneck，才能校准模型。

每次评估明确：`算法/具体 CUDA 实现/通信边界/n/组数/时钟&硬件/计时边界`。拿 profiler 验证 launch 主导、barrier 等待、shared 读写、每轮是否 warp shuffle，给出两个实现的实际 `T_kernel`，不能从 1 次测量断言通用阈值。提示：C01 不是手写两个完整优化 Kernel 的 Gate；这是成本归因的手算例。

**第六步：回到 MSA（知识迁移而不是开场定义）。** 四个 query 各产生 `[2,0,3,1]` 个任务时，同一份 Exclusive Scan 可以分配输出区间，供之后各自 scatter；跨 query 的区间不相交不意味着每个 query 内部的所有并发写入自然安全，仍须定义槽位所有者。

### 3. 为什么 GPU Scan 没有一个完全免费的单步解法

Block 内 scan 可以通过共享内存/warp shuffle 做局部前缀；跨多个 blocks 需要合并局部总和并分发偏移，最小安全实现可能是多个 kernel phases。更高阶 single-pass scan 需要仔细分析通信和 forward-progress；P3 只需掌握分层扫描结构，不必提前写高度优化的通用库。

[MSA 迁移] C03 Selection 可能在每个 query 固定 k 下使用 canonical `block_ids`；P4 的 reverse adjacency/worklist 则更自然利用 count→scan→scatter 建立 K/V block 到 consumer queries 的反向映射，并解释 atomic 的替代成本。

**问题：** 对有效计数 `[0,3,1,2]`，给出 exclusive scan、总输出大小和每个 query 的写入区间。若所有 query 同时 `atomicAdd(counter, valid_count)` 来分配空间，正确性可能成立，但确定性和争用与 scan 有什么不同？

---

## S09｜回到 Transformer：减少算量不等于减少全系统时间（CS149 L9）

**现象。**Dense Attention 算法要计算大量 QK scores，Sparse Attention 可以只对部分 K/V 做 Main，理论 FLOPs 下降。但新的算法通常需要产生 Index、执行 Selection、搬运 support metadata、gather K/V、归约 online softmax。只减少 Main 的数学量无法决定完整端到端延迟。

### 1. 形成三条不同性能账

1. **数学工作**：QK/PV FLOPs、额外 Index 和选择算法 FLOPs，以及是否多次扫描 K/V。
2. **数据移动**：逻辑 K/V 字节、临时分数矩阵物化、gather transaction、on-chip reuse；明确是哪层 memory boundary。
3. **执行成本**：host launch、device kernel duration、同步/DtoH、编译预热、fallback、自定义 autograd/full step。

假设 Dense Main 成本为 10 单位，Sparse Main 为 3，但 Index/Selection/metadata/gather/launch 共花 9，Sparse 总共 12，比 Dense 还慢。这只是**说明方法的数值设定**。进一步优化 Main 到 1，总共 10，仍不会自动赢；必须减少整个调用链的高成本环节。

### 2. Fusion 的边界是数据依赖与资源，不是函数名

把两个 Python function 合并为一个，不等于生成一个 GPU kernel；而把两个 kernel 融成一个也不代表永远更快。应先找边界上可消除的中间读写/launch，然后检查是否造成寄存器压力、softmax 状态增加、动态 support 控制流分歧和并发度下降。

### 3. 将 C01 转换为 P3 后续任务

- C02：一个 program/tile 处理什么、谁拥有 reduction 和输出位置？
- C03：score→BlockMax 能不能融合？materialize 哪些 metadata 才不破坏选择语义？
- C04：固定 support 下 sparse Main 先做 per-head Q-outer，再研究动态 support；online softmax 的数值合同不变。
- C05：GQA 数学共享何时变成真实片上 K/V reuse？需要数据移动和 occupancy 的证据。
- C06：kernel-only 快不等于 full train step 快；对 forward、backward、selection 和 host 成本分别记账。

### 4. 既有 P1-C05 证据的正确用法

历史记录中，某个 tiny GQA 案例下 Main 的逻辑 FLOPs 比为 2.65×，但透明 gather Reference 与优化 Dense SDPA 的实测相差几个数量级，伴随大量 kernel 与 DtoH。鉴于不同路径和低样本数，这不是算法上界证明，更不是对新 Triton 稀疏内核的速度预测。**它只告诉我们：把 Python 透明 Reference 当作最终 GPU 性能实现会严重误导。**

**单元最后的必答题：** 你现在要设计一个 Sparse Main v0。为什么先用固定 canonical support 验证、后接动态 routing？如果一个 benchmark 只测 `main()` 函数的 CUDA Event，应该如何避免误称为“端到端提速”？

---

## 贯穿式常见误解表

| 误解 | 改正 |
|---|---|
| 线程数翻倍就会快两倍 | 并行性、资源驻留、工作量均衡、数据移动和同步共同约束 |
| SIMD、SIMT、多核、硬件多线程都是相同并行 | 控制流、状态所有权、调度层级与硬件映射均不同 |
| Latency 高就意味着 bandwidth 低 | latency 是首请求完成时间，bandwidth 是稳定传输能力；独立在途请求重要 |
| Memory-bound 就要尽可能提高 occupancy | occupancy 不是实际利用率；需要识别瓶颈和资源代价 |
| 融合永远更快 | 少 launch/读写可被寄存器压力、同步和并发损失抵消 |
| 用一个 atomic 计数器即可替代所有 Scan | 正确性、确定性、争用及下游 offsets 契约均需检查 |
| 稀疏算法 FLOPs 少即应更快 | 必须加 Index、Selection、metadata、gather、调度和训练 backward |
| 把一部分输出提前计算等于并行优化 | 依赖未满足时提前消费可能改变算法语义 |

## 来源辨析

S01–S09 的**教学顺序与主题**参考 Stanford CS149 Fall 2025 Lectures 1–9（https://gfxcourses.stanford.edu/cs149/fall25/lecture/）。具体定量例子、MSA DAG、Roofline/Work-span 的手算示例与练习由本课程自行设计，不冒充官方题目。L4 中 Gauss–Seidel/red-black、L5 中 Cilk-style work stealing、L6 中算术强度和 L7 中 CUDA 映射确实来自官方 Slides；具体工程结论必须另有本机证据。