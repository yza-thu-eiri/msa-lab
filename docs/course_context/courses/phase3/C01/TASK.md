# P3-C01 · CS149 引导式并行计算与 GPU 执行（当前任务）

**branch:** `learn/phase3`  
**status:** in_progress (web conceptual study, 2026-10-30)  
**upstream:** Gate P2 frozen; `6f834f1` + P2 `2f4f205` / `2371cda` pushed  
**stable materials:** [S01–S09 教学索引](../../../../learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md)  
**dynamic progress authority:** [CURRENT_STATE](../../../CURRENT_STATE.md)

## 当前确认的学习进度

- S01–S07：已进行网页端机制推导，内容包括 Work/Span、任务粒度、warp divergence、coalescing、cache/tiling、M/N/K、A/B/C 数据复用、Grid/Block/Warp/SM、Register/Shared、occupancy、spill/性能失效模式。**这是当下对话证据，不等于原课程各节完整 Gate 或跨周记忆保留证明。**
- **S08（当前，Scan 机制理解与代价比较入口）**：64-Thread/2-Warp Max Reduction 的 warp shuffle、shared partial、write ownership、block barrier 代码已完成网页讲解与 learner 问答；Hillis–Steele 4-Thread Inclusive/Exclusive Scan 已通过货架位置分配解释，learner 已阅读 CUDA 逐行代码，并能指出输出数组与原数组分离消除原地覆盖。**尚未完成** Scan 的并行 Work/Span/同步成本对照、Blelloch work-efficient Scan 的树结构理解与 S08 小结；仍无新 GPU 运行证据。不要因为 learner 尚不能从零写完整 Scan 而误判 C01 不通过；本章定位为机制与代码阅读，独立实现归 C02。
- S09：尚未开始；构造 MSA Index+Selection+Main 完整成本模型、对照历史 P1-C05 GPU trace。
- C01 实验：尚未执行；需一次 Reference trace 和连续/跨步访存微实验，不宣称有新 A6000 测量。
- 课程后续：C02 Triton reduction/online softmax 与 IR，C03 Index BlockMax，C04 Sparse Main，C05 GQA reuse，C06 Hybrid Autograd；不抢先代写 learner-owned kernel。

## S08 当前授课顺序（依据已修订正式讲义）

1. **已讲完，不重复考试**：Reduction 的 warp/block 线程映射、`__shfl_down_sync`、`partial[warp_id]`、`__syncthreads()` 和起始合同；Scan 的实际用途、Inclusive/Exclusive、两个 distance 的读写、`s` 与 `offsets` 的数据所有权。
2. **下一节点**：对比 Hillis–Steele 的 `O(n log n)` work、`O(log n)` span 与每轮读写/Barrier 开销，建立“并行深度短 ≠ 总工作量少”的直觉。
3. **当前焦点（先补图，暂缓性能跳转）**：Blelloch 的 Up-sweep 区间和 `Σ[left]` 究竟怎样成为 Down-sweep 右子区间的前缀增量；用同一棵树分别标出历史区间和与当前前缀，逐层显示 `P(left)=P(parent)`、`P(right)=P(parent)+Σ(left)` 的来源箭头，并对照原地共享数组 `s[]` 的前后状态，明确 `Σ` 和 `P` 在图中共存不代表实际有双份存储。学员能自行追踪叶子 `[5]` 的前缀 `10` 后，再比较 work/同步成本，不延伸到完整 CUDA scan 库。
4. **当前下一节点：建立成本尺度和选择逻辑**：正式 S08 讲义已补齐“ns 级指令时钟直觉 / Block Barrier 等待不可固定估值 / 访问层级 / µs 级 launch / warp vs block vs grid、每组长度 vs 组数”与 32/128/1024 的 Work/Span 对照，必须区分官方数量级估算、教学模型和本机实测；用一个短场景解释为何不能按元素总数设固定 Hillis–Steele / Blelloch 阈值。随后一句回看 count→scan→scatter 与跨 Block 的分层难点，不提前进入 P4 worklist 工程。然后进入 S09 性能账本，再执行 C01 实际 GPU 证据。
5. **教学门槛**：每个新机制先答“解决什么问题/为什么需要”，再给最小代码、逐行指明线程、数据驻留、所有权和同步条件；让 learner 追踪必要的一两个迭代。不能把独立写完整 Kernel 当作 C01 gate。

如发现教材次序、代码机制或 gate 深度不适合学习，先在**正式课程讲义**修订知识内容和边界，再更新本 TASK 的授课步骤，最后依据新版授课，不得在对话中绕过课程随意改路线。

## 本章结束前应有的证据

1. **并行算法**：能用 Work/Span、线程任务组织、同步和 write ownership 解释 Reduction/Scan 的正确性与执行成本。
2. **性能模型**：能区分物理内存字节、逻辑 load、FLOPs、Arithmetic Intensity、延迟/带宽、occupancy/eligible 与 Spilling；数据和假设分开。
3. **真实 GPU 观察**：在可用设备上运行与记录已有 Reference trace、至少一个连续/跨步访存对照；用 CUDA Event/Profiler 分辨 host gap 与 device 时间，证据不冒称通用速度。
4. **自然知识保持**：F06/F07 仅在新任务需要处进行 5–10 分钟无提示恢复；已在当天对话练过的题不当天机械重复，也不凭对话宣布长期记忆稳定。

**退出条件**：learner 确认并完成最窄证据后再关闭 C01/进入 C02，不以题目数量或课程包存在替代 Gate。

## 不做的事

- 不回滚重学 S01，不重开 P2 Router 研究，不污染 frozen P1 Reference。
- 不擅自生成完整 Triton Kernel 或证明尚未测量的性能改进。
- 不新增独立的复习调度器或另一套动态状态文件。

## 维护约定

对话中达到实质 checkpoint 时，可以经 learner 授权及时更新本任务和 `CURRENT_STATE`；无需等整次网页学习结束。记录真实理解证据及仍未验证项，不把本页变成逐轮答题流水。
