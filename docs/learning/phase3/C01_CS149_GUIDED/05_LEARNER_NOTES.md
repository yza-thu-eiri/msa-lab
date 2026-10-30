# P3-C01 学习笔记与难点总结

> 这里是**学完一个 Study Unit 后的学习成果与难点记录**，不是预先发放的标准讲义、课程任务书或逐轮聊天日志。
> 内容依据当时网页端解释/反馈整理；“理解了”只指当场能跟上机制，**不等于独立编码、GPU 实测或跨周无提示保持已经证明**。
> 正式知识范围见 [课程索引](00_GUIDED_STUDY_INDEX.md)，系统讲解见 [教学讲义](02_S01_TO_S09_TEACHING_NOTES.md)。Phase 结束时再依已有 `PHASE1_SUMMARY` 与 `PHASE1_LEARNING_RETROSPECTIVE` 的方式，提炼稳定机制和长期脆弱点，而不是复制这里的每一行。

## P3-C01 简明复习入口（截至 2026-10-30）

> 下表来自可恢复的 **GPT 项目历史对话摘要/学习过程**，而非教材目录；它不等于有可移植的原始对话 URL，也不能证明无提示的跨周掌握。详细正文与代码见本文件 S08 章节和正式讲义。

| 范围 | 对话中出现的 learner 实际行为 / 难点 | 当前合理判断 |
|---|---|---|
| Work/Span 与并行效率 | 曾计算 W=20、Span=10、4 处理器理论下界 10、实际 12；能意识到理论下界不等于真实时间 | 当场参与推导；调度/通信等额外开销仍需在具体 case 解释 |
| 任务粒度 | 对 4.4→3.3→3.6 的时间对照指出存在 sweet spot，继续拆分会放大调度成本 | 已有有效的概念应用证据；长期保持未测 |
| Latency hiding 与 GPU 抽象 | 回答过利用率/等待重叠题目，随后明确表示不理解 SM、Warp、SIMT 的层级关系 | **真实学习难点**：必须从硬件执行层级建立心智模型，不可直接跳到 occupancy 性能结论 |
| Occupancy / spilling | 后续尝试用 SM 实际利用率解释性能，并讨论线程/寄存器压力/spill 的权衡 | 概念已讨论，不等于 profiler 独立归因熟练 |
| 其余 S02/S04/S06/S07 项目 | 讲义中覆盖 SIMD、依赖 DAG、tiling、coalescing 等；缺少逐点可核验的 learner 独立推导记录 | **只标历史覆盖，不能自动写“掌握”** |
| S08 Reduction/Scan | 同步与共享内存所有权、Upsweep/Downsweep、算法时间拆账出现实际困难并经解释 | 本页下文留完整机制和难点；数值系数属于教学假设，不是 A4000 实测 |
| S09 | 按 `CURRENT_STATE` 为下一教学单元 | 未开始，不提前生成总结 |

**回查与下一次使用**：课程内容见 [正式讲义](02_S01_TO_S09_TEACHING_NOTES.md)；独立算法与测量任务遵循 [C01 TASK](../../../course_context/courses/phase3/C01/TASK.md)；不要在知识整理分支更新课程状态。后续进入 S09 前，优先让 learner 自己解释一条真实性能成本链，再针对欠缺部分讲解。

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
