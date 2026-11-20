# P3-C01 学习笔记与难点总结

> 这里是**学完一个 Study Unit 后的学习成果与难点记录**，不是预先发放的标准讲义、课程任务书或逐轮聊天日志。
> 内容依据当时网页端解释/反馈整理；“理解了”只指当场能跟上机制，**不等于独立编码、GPU 实测或跨周无提示保持已经证明**。
> 正式知识范围见 [课程索引](00_GUIDED_STUDY_INDEX.md)，系统讲解见 [教学讲义](02_S01_TO_S09_TEACHING_NOTES.md)。Phase 结束时再依已有 `PHASE1_SUMMARY` 与 `PHASE1_LEARNING_RETROSPECTIVE` 的方式，提炼稳定机制和长期脆弱点，而不是复制这里的每一行。

## S01–S07：按需恢复入口（2026-11-20）

联合 [Chapter Review](06_CHAPTER_REVIEW.md) §2A–C、§3 已将这段机制连接到实际消费者。S01 仅有 W=20、Span=10、P=4 下界10、较粗任务实际12的 H 级历史摘要；S02–S05 不补造独立答题史。S06/S07 及后续 GPU 对照用真实 coalescing 反例恢复：L1 sectors/request 放大8×，而此配置下 L2/DRAM 与 warm-run Event 不呈8×放大；不推定新 attention 访存结果。演算/讲授见原 [S01–S09 讲义](02_S01_TO_S09_TEACHING_NOTES.md)，原始设计与运行过程见 [C01 findings](../../../course_context/courses/phase3/C01/findings.md) / [progress](../../../course_context/courses/phase3/C01/progress.md)。这些是冷复习入口，不是新增已通过独立能力或预设回考。

## S08 — Reduction / Scan（2026-10-30，当场机制学习已结束）

### 这节课建立的模型

1. **CUDA 从一个 Thread 的视角写代码**：一份 Kernel 由多个逻辑 Thread 执行；`tid=threadIdx.x` 是 Block 内编号，`lane=tid%32`、`warp_id=tid/32`（本课只考虑 1D Block / Warp 32）。具体启动配置属于 Kernel 合同。
2. **Warp Reduction**：`__shfl_down_sync(mask,v,offset)` 把同 Warp 内另一 Lane 的寄存器值传给当前 Lane；下轮读到的是上轮更新后的值。一般 shuffle-down 最大值归约中，最终保证 Lane 0 持有完整 Warp 结果，不是所有 Lane 都得到完整结果。数学有效合并节点数减少，不代表实际执行指令的 Lane 必须逐轮减少。
3. **Block Reduction**：64 threads = 2 warps，`partial[2]` 是**每 Block 一份** Shared Memory 数组，不是自动的 Warp 属性；两个 Warp 的 Lane 0 分别写 `partial[0]` / `partial[1]`。写后经所有线程共同到达的 `__syncthreads()`，Thread 0 才读取两个结果。64 Threads 的常数是专用化合同，不是任意 Block 通用实现。
4. **Barrier / 并发**：同步点保证阶段先后和 Block 范围的相关内存可见性，**不保证屏障之后所有 Thread 同时开始下一条指令**；也不替代写入所有权设计。Scan 的 shared-memory 迭代必须隔开“读本轮旧值 / 覆盖旧值 / 进入下一轮”。
5. **Scan 解决什么**：counts `[2,0,3,1]` 的 Exclusive Scan 是 `[0,2,2,5]`，可分配不重叠的连续写入区间；Inclusive 是 `[2,2,5,6]`。最后把 `s[tid-1]` 写入**另一个** `offsets[tid]`，不属于原地右移，因此不会覆盖仍待读取的 `s`。
6. **两类并行 Scan**：Hillis–Steele 每轮读取左侧距离 `1,2,4,...` 的**上一轮**状态，Work `O(n log n)`，Span `O(log n)`；Blelloch 先 Up-sweep 保存各区间总和，再 Down-sweep 利用左子区间旧和分发前缀，Work `O(n)`，Span `O(log n)`。

### 本次实际出现的难点 → 纠正后的理解

| 难点 / 误区 | 现在应保留的解释或读代码线索 |
|---|---|
| 以为 `partial[warp_id]` 是 CUDA 自动提供的结构 | `__shared__ float partial[2]` 是显式定义的数组；`warp_id` 是当前 Thread 算出的数组索引。 |
| 不清楚高编号 Lane 交换是否会越界 | 对合法全 Warp 参与的 `__shfl_down_sync`，请求越过 Warp 边界时返回当前调用线程的自身值；它仍执行指令，不是悄悄退出循环。 |
| 容易把 `__syncthreads()` 理解成“下一步同时执行” | 更准确是 Block Barrier 和此前访问的可见性；必须明确在防止谁读到过早/过期状态。 |
| 曾以为 Inclusive → Exclusive 的右移会破坏源数据 | 本例的源 `s` 和目的 `offsets` 分开；每个 Thread 只写自己的 `offsets[tid]`。真正原地右移要另行处理读写竞争。 |
| 树图不好读，不知道 Down 使用 Up 的什么 | 牢记 **`P[left]=P[parent]`，`P[right]=P[parent]+Σ[left]`**；`Σ[left]` 是 Up 已计算并保留的左兄弟区间**总和**，不是左兄弟的前缀。 |
| 只知道复杂度，不知道怎样判断哪个更快 | 先列 `T_launch + T_IO + barrier次数×等待 + 轮次开销 + 算术/有效吞吐`，给参数再算差；通信、依赖、吞吐可重叠，模型拐点要通过实机验证，不能背诵一个通用元素阈值。 |

### 关键图与代码锚点（供回忆，非完整 Kernel）

```cpp
// 两个 Warp 中，分别只有 lane 0 将局部结果写到对应 shared 槽位
if (lane == 0) partial[warp_id] = v;
__syncthreads();  // Block 中每个非退出 Thread 都参加

// Hillis–Steele：先读本轮旧 s，再统一覆盖
int self = s[tid];
int left = tid >= distance ? s[tid - distance] : 0;
__syncthreads();
s[tid] = self + left;
__syncthreads();

// Blelloch Down：用 Up 保存的左区间和计算右区间的前缀
int t = s[left_index];   // 旧 Σ(left)
s[left_index] = s[right_index]; // 父前缀给左子区间
s[right_index] += t;             // 父前缀 + 旧左区间和
```

数值树例：`x=[2,0,3,1,4,2,1,3]`，Up 得 `Σ[0..3]=6`；根前缀 `0`，Down 首轮将前缀 `0` 送给左半区、`0+6=6` 送给右半区。逐层缩小区间，最终 Exclusive 输出 `[0,2,2,5,6,10,12,13]`。

**时间模型仅作假设练习**：在人为设定 launch 3µs、IO .15µs、barrier 70ns、每轮 20ns、加法吞吐 8 ops/ns 的粗模型里，1024 元素 naive Shared Memory Hillis–Steele / Blelloch 分别估算约 5.902µs / 5.276µs。这不是 GPU 实测，不能由此规定切换阈值。

### 当前仍需要后续消费者验证

- **能够读代码，不代表能独立从零写出完整 Scan**：这在本章不构成失败，但到 C02 需要渐进开展代码构造与验证。
- **数字化成本模型目前仍是教学假设**：C01 后续按既定课程做 Reference/访存/Profiler 实验；未取得真实 Warp/Block Scan 对照性能。
- **长期保持未测**：S08 的当场理解不标为“跨周稳固”；后续自然使用 Reduction、sync、Scan、cost model 时做无提示解释或小步代码推演。
- **S09 之后**：再将本章已经学到的机制、仍脆弱的部分与 GPU 测量证据收束为 C01 小结；Phase 3 最终综合进 Phase Summary / Learner Retrospective。

> 记录规则：以后只在 **S 单元结束**或暴露出会改变后续学习方法的实质性难点时补写这一份笔记；不按每轮提问追加段落，也不把尚未通过的实验写成已完成。


## S09 — 端到端 GPU 性能分析（2026-10-31，网页理论学习完成；设备新实验未做）

### 当场建立的可复用模型

1. **三本账不能混用**：数学 FLOPs、实际内存数据移动、CPU/GPU 执行与启动/同步开销。Sparse Main 的 FLOPs 下降不保证完整 Forward 更快；Index→Selection→Gather→Main 和 Host 调度都属于完整工作。
2. **Fusion 的净收益**：节省独立 Kernel 的 launch、Global Memory 中间读写，代价可能是更复杂的指令依赖、更长的临时变量 Live Range、更高 Registers/Thread、较低 Occupancy/Spilling。不能把 Python 函数合并视为真正的 GPU Kernel Fusion。例：消除 2µs Gather、Main 增加 1µs，则假设串行关键路径净节约 1µs；不是“少一个环节一定快”。
3. **寄存器分配与资源限制**：由编译器分析变量存活与指令生成来决定寄存器需求；SM 在运行时按寄存器文件、线程/Block、Shared Memory 等限制安排可驻留 Block。代码结构、每线程处理元素数、unroll、`__launch_bounds__`/`__maxnreg__` 可影响需求，但限额可能导致 Spilling，不能简单用 Occupancy 的百分比预测加速比。
4. **ILP/TLP 有共同目标但不可完全替代**：ILP 是同一 Thread/同一 Warp 指令流中的独立依赖链（如四累加器，减少依赖链深度）；TLP 让更多 Thread/Warp 拥有独立状态和被调度机会。一个 Thread 内的多累加器不是 TLP。同 Thread 多累加器可直接合并；同 Warp 不同 Thread 通常可 Shuffle，跨 Warp 通常需 Shared Memory/同步；但独立输出不一定需要合并。高 ILP 会消耗寄存器并可能挤占 TLP，实际需依据资源和性能证据权衡。
5. **三类测量边界**：无同步的 `time.perf_counter` 主要测 CPU 提交路径，不能假装 GPU 已完成；先后正确同步的 CPU Wall Time 测调用到设备完成的实际经过时间；CUDA Event 在同一 Stream 的两个 Event **实际在 GPU 执行**时记录设备时间戳，`end.synchronize()` 仅确保结果可读取，其 CPU 等待不计入 Event 差。Event 记录的是两时间戳间隔，可能包括 Kernel 之间因 CPU 迟交任务形成的空隙；跨 Stream/外部负载要额外核对。
6. **Profiler 先定位层级**：Nsight Systems 用 CPU/GPU Timeline 找 Host launch、DtoH 和 GPU 空隙；Nsight Compute 才深入个别 Kernel 的寄存器、Occupancy、Warp Stall、Load/Store 等。Profiler 的采集本身可能扰动绝对时间，不能把不同计时边界的聚合数直接相减。
7. **Coalescing 与 Cache 区分**：一个 Warp 的 32 Lane 各读 4B，连续地址、对齐时通常覆盖 4 个 32B sectors；stride=32 个 float 时各落不同 sector，需 32 个 sectors，当前指令的请求数据放大 8 倍。但取回的邻近数据可能保留在 Cache，被后续读取命中，因此 L1 sectors/request、L2/DRAM bytes、最终 kernel latency 是三类不同指标。

### 本次真正卡过的点与修正模型

| 实际疑问 | 需要保留的恢复线索 |
|---|---|
| “ILP 和 TLP 只是朝三暮四、寄存器使用方式不同？” | 同样可填满指令流水线；差别在独立性来源、Warp 调度层级、通信与资源成本。ILP 不等于同 Thread 内并行执行多个 Thread。 |
| “四累加器最后归并为什么是 8 cycles？” | 3 次加法组成 2 层依赖树：`a+b`、`c+d` 可并行发射，再将两者相加；假定依赖延迟 4 cycles → 最长 2×4 cycles，仅是关键路径模型。 |
| “融合后 Register 如何分配？是硬件自动给多少？” | 编译器决定每线程使用量，SM 根据编译结果及物理限额分配驻留资源；变更算法/活跃中间状态并用编译/Profiler 观察，而不是直接在 Python 指定寄存器数量。 |
| “Event 不是 CPU 调用吗，为什么能测 GPU 时间？” | `record()` 由 CPU **入队**，GPU 执行到 Start/End Event 时才产生设备时间戳；同 Stream 有顺序依赖。 |
| “Kernel 快 2.5× 但完整快很少，是否测量不对？” | 若两种基准各自有同一、正确的边界，结果都可成立：10→4µs 与 100→94µs 均省 6µs，但 denominator 不同（Amdahl）。若 Python 计时没有正确同步却声称是完整设备完成时间，则确实测量错误。 |
| “跨步读取其余字节浪费了，是否能留在 Cache？” | 在本次指令中未使用不等于必须从 HBM 重新读；可由后续 Warp/步骤复用 Cache 命中。请求 sectors 与 DRAM traffic 不能画等号。 |

### 已有真实证据与边界

历史 P1-C05 的 [A4000 tiny GPU facts](../../../../evidence/p1_c05_gpu_facts.md) 已记录：`Ksel=2` 下透明 gathered-sparse 的 QK/PV 理论 FLOPs 约为 masked-dense 的 1/2.65，但完整 callable Event 中位数为 gathered **229.488ms**、Dense SDPA **0.060ms**（两条执行路径不等价，均仅 2 次采样）。Profiler 里 gathered 有 **7189 GPU kernels、1283 次 DtoH、1283 次 cudaStreamSynchronize**；Kernel 累计约 18.6ms，相关 annotation 跨度约 332.4ms。用户据此主动优先选择减少 Host-driven 微 Kernel / DtoH / 同步而非先优化 tiny MM；这是**瓶颈优先级判断**，不是新运行的复测或生产 Sparse 性能结论。CPU/GPU Profiler、CUDA Event 样本测量边界不同，不可作减法。

### 本地 GPU 实测补记（2026-10-31）

- **Correctness 与 Event**：RTX A4000 上的连续/stride32 读取分别通过自己的 NumPy Reference。33,554,432 个 FP32 元素、30 个 warm-run CUDA Event 样本的中位数分别为 `0.688128 ms` / `0.697120 ms`，stride32 约为 `1.0131×`。
- **Profiler 观测**：两者都有 1,048,576 个 global-load requests；L1 load sectors/request 为 `4` / `32`，实测放大 `8×`。stride32 中 87.5% 的 L1 sector lookup 命中，因此进入 L2 的读 sector 数与 DRAM read bytes 与连续版基本相同，没有放大 8×。
- **证据边界**：Event 是预热后的正常单次 kernel 时间；Nsight Compute 使用 counter replay 和 `--cache-control all`，其 duration 不与 Event 样本混合。该结果不证明 attention K/V 有相同复用顺序，也不能外推端到端模型。详细数据见 [A4000 连续 / stride32 证据](../../../../evidence/p3_c01_coalescing_ncu.md)，raw run 为 `20261031_215115_6701`。
- **后续状态更新（2026-11-01）**：上句实测补记于 Gate 审查前形成；目前 learner 已确认 **P3-C01 Gate 通过并关闭**，见 [C01 HANDOFF](../../../course_context/courses/phase3/C01/HANDOFF.md)。独立从零编写完整 Kernel 与跨周保持仍未验证，且不是本次 GPU 实验已证明的事项。完整联合恢复入口为 [C01 章节总结](06_CHAPTER_REVIEW.md)。

已有 P1-C05 trace 仍作为另一层级的结构证据：它显示冻结 gathered Reference 的数千个 tiny kernels、DtoH 与同步主导完整 callable；不与本次单 kernel Event 或 ncu duration 做减法。

交接入口：[P3-C01 HANDOFF](../../../course_context/courses/phase3/C01/HANDOFF.md)。保持课程计划与 Gate 不变，不再把这些细节逐轮写进 TASK。
