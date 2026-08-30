# Phase 1 Learner Retrospective

本文只记录 C01–C05 Codex 对话中暴露的学习状态；通过测试或代码中出现过，不等于已经内化。

## 1. Concepts Now Fluent

Concept: GQA 的 `Hq/Hkv/G`、连续 query-head 到 KV group 的映射。
Evidence from interaction: C02 初期曾把除数说错，随后能主动写出 `Hq -> Hkv,G` 的 reshape、共享轴广播和正确 score shape；C05 又能解释一个 KV head 服务 G 个 Q heads。
Phase 2 treatment: QUICK_RECALL

Concept: raw block selection、effective causal token support、masked-dense Oracle 与 gathered selected-token execution。
Evidence from interaction: C03 后半能独立从 support row 取 `[M]`、gather K/V 并在 M 轴算 attention；C05 明确只把 masked/gathered 当 correctness pair，并能解释固定 `[0,1]` 时 M 随 query 增长且受 causal/partial block 限制。
Phase 2 treatment: REUSE_DIRECTLY

Concept: causal masking与 key/selected-key 轴 softmax。
Evidence from interaction: C02 主动提出无效 score 填 `-inf`，并正确写出 `softmax(..., dim=-1)`；C05 能区分 dense full causal history 与 sparse selected support。
Phase 2 treatment: REUSE_DIRECTLY

Concept: FLOPs、bytes、arithmetic intensity 及其证据边界。
Evidence from interaction: C05 开场主动正确复述 dense/sparse 主 FLOPs、effective M、GQA reuse 对 IO 的作用，并明确“sparsity 少算少搬，不自动提高 AI”。
Phase 2 treatment: SKIP_RETEACH

Concept: theoretical reduction、Reference latency、production kernel speedup 三者不同。
Evidence from interaction: learner 在看到 gathered 很慢后没有否定稀疏数学，后续能用 Python loop、tiny kernel、同步和间接索引解释端到端延迟。
Phase 2 treatment: REUSE_DIRECTLY

Concept: CUDA Event 设备计时与 kernel launch / synchronize / DtoH 的基本链路。
Evidence from interaction: 经追问后能准确复述 `record` 放置 device marker、`enable_timing` 保存时间戳、等待 end event 后查询 elapsed time；之后能从 `.item()`、DtoH、同步解释 host-driven 空洞。
Phase 2 treatment: QUICK_RECALL

## 2. Concepts Understood but Still Fragile

Concept: selection / support / execution 的系统边界。
What I already understand: selection 是 raw block metadata，support 是 causal 后的 token 集，execution 才消费 K/V。
Where confusion appeared: C03 先问 C02/C03 差别；C04 问“为什么这里就用上 support”；C05 又把 prefix selection 与 workload ledger 混在一起。
Likely root cause: 局部函数先于全链路出现，同一个 mask 在校验、语义和执行中承担不同叙事角色。
Recommended Phase 2 treatment: KEEP_VISIBLE_IN_DATAFLOW

Concept: LSE 的数学角色、输出角色与 backward state。
What I already understand: 会在 key 轴计算 LSE，也完成过有/无 `grad_lse` 分支。
Where confusion appeared: C04 多次问 LSE 为何需要、`grad_lse` 是谁的梯度；即使无 LSE backward 写完后仍需重新定位。
Likely root cause: “用于重建 softmax 的状态”和“可微输出”两个角色重名。
Recommended Phase 2 treatment: ONE_WORKED_EXAMPLE

Concept: fixed-selection backward 中 `dQ/dK/dV` 的来源、ownership 与 scatter-add。
What I already understand: 能完成单 row 公式，知道 K/V 跨 G、跨 query 累加，selection 本身不求导。
Where confusion appeared: C04-A 一度要求从 BP 全图重新映射；全局 grouped、当前 row、selected M 和原布局多次混淆。
Likely root cause: 公式局部成立，但梯度写回目标和生命周期不总是可见。
Recommended Phase 2 treatment: VERIFY_BY_EXPLANATION

Concept: GQA KV reuse 与 `repeat_interleave` head expansion。
What I already understand: 理想 reuse 减少 K/V IO，expanded dense baseline 会物化 copy。
Where confusion appeared: Profiler 学习中曾忘记哪里发生 expand，需要回到 trace 才重新定位。
Likely root cause: 数学共享、PyTorch view 和物理复制属于三个层次。
Recommended Phase 2 treatment: RECALL_BEFORE_USE

Concept: Profiler 各时间指标与大 trace 的分析入口。
What I already understand: 能区分 ATen/runtime/kernel、Self/Total、聚合表/Perfetto，并识别同步、launch 与 DtoH。
Where confusion appeared: 多次不知道下一步查哪张表/SQL、CPU ProfilerStep 为何不与 GPU 对齐，并明确说下次仍需带着看。
Likely root cause: 单项含义已懂，但“问题→视图→指标→源码归因”的检索路径未自动化。
Recommended Phase 2 treatment: KEEP_VISIBLE_IN_DATAFLOW

Concept: shape / layout / semantic axis。
What I already understand: 能维护逐行 shape ledger，并建立 `_grouped/_row/_selected` 命名。
Where confusion appeared: 多次把 Hq/Hkv/G、query 写回位置、矩阵收缩轴混淆；恢复学习时强依赖逐行维度注释。
Likely root cause: PyTorch 语法记忆快于 axis ownership。
Recommended Phase 2 treatment: VERIFY_BY_EXPLANATION

## 3. PyTorch / CUDA / Profiling APIs

API: `reshape`; Category: A. Fluent; Evidence: 多章主动正确写出 `Hq -> Hkv,G`；Phase 2 action: USE_DIRECTLY
API: `softmax(dim=-1)`; Category: A. Fluent; Evidence: 能说明并实现 key/M 轴归一化；Phase 2 action: USE_DIRECTLY
API: CUDA `Event.record/synchronize/elapsed_time`; Category: A. Fluent; Evidence: 反复追问后能完整复述计时链；Phase 2 action: USE_DIRECTLY
API: `repeat_interleave` / `expand` / `clone`; Category: A. Fluent; Evidence: 能从 trace 解释 stride-0 view 与物理复制；Phase 2 action: USE_DIRECTLY
API: `flatten`; Category: B. Usable but Needs Reminder; Evidence: C02 首次问语法，之后正确用于恢复 Hq；Phase 2 action: EXPLAIN_WHEN_FIRST_REUSED
API: `None` / `unsqueeze` / broadcasting; Category: B. Usable but Needs Reminder; Evidence: 经 worked shape 后能正确共享 K/V，但初次不清楚 singleton axis；Phase 2 action: EXPLAIN_WHEN_FIRST_REUSED
API: `matmul/@` / `transpose`; Category: B. Usable but Needs Reminder; Evidence: 后期 shape 正确，早期曾写成 K@V 且不清楚收缩轴；Phase 2 action: REQUIRE_SMALL_EXAMPLE
API: `logsumexp`; Category: B. Usable but Needs Reminder; Evidence: API 与 axis 会用，系统角色仍脆弱；Phase 2 action: EXPLAIN_WHEN_FIRST_REUSED
API: profiler schedule / `prof.step()`; Category: B. Usable but Needs Reminder; Evidence: 能解释 step 推进，但配置一多就混乱；Phase 2 action: EXPLAIN_WHEN_FIRST_REUSED
API: `torch.where(condition)[0]`; Category: C. Not Yet Internalized; Evidence: C03 详细学过，C04 恢复时再次问 `[0]`；Phase 2 action: REQUIRE_SMALL_EXAMPLE
API: `torch.arange` 与 metadata dtype/device; Category: C. Not Yet Internalized; Evidence: prefix 构造依赖提示且出现浮点 dtype 错误；Phase 2 action: DO_NOT_ASSUME_FLUENT
API: `record_shapes` / `profile_memory` / `with_stack` / `on_trace_ready`; Category: C. Not Yet Internalized; Evidence: 主要由 Codex 搭建，learner 理解用途但未独立配置；Phase 2 action: DO_NOT_ASSUME_FLUENT

## 4. Teaching / Pacing Failures

Observed teaching failure: 状态报告和技术报告压过互动。
Example interaction pattern: learner 明确要求不要反复输出 Branch/Gate/Commands，并说对话应更拟人。
Why it failed: 已确认背景占用注意力，遮住当前动作。
Rule to carry into Phase 2: 状态只在变化或异常时报告；正常轮次直接给当前位置、一个目标和下一动作。

Observed teaching failure: checkpoint 被切成微型函数，缺少 module 设计。
Example interaction pattern: C05 learner 说“一直写很小模块，完全不知道整个设计目的和关系”。
Why it failed: 局部成功没有形成输入→证据的心智模型。
Rule to carry into Phase 2: 新模块先完成 data flow、职责和消费者地图；checkpoint 以可独立解释的模块/实验阶段为粒度。

Observed teaching failure: 未先讲清相邻章节差异就复用旧代码。
Example interaction pattern: C03 learner 连续追问 C02/C03 差别，并要求停下来先明确各部分目标。
Why it failed: 复用让新语义边界消失。
Rule to carry into Phase 2: 开始新模块先给“保留什么、改变什么、为何存在”的三句对照。

Observed teaching failure: backward 局部状态早于完整 BP 映射。
Example interaction pattern: C04 从 reshape/support 开始后，learner 要求退回到 BP 算法及代码步骤。
Why it failed: 不知道 `grad_output`、replay state 和最终写回在全图的位置。
Rule to carry into Phase 2: 公式或函数前先画一次完整依赖链；每次局部解释后重标当前位置。

Observed teaching failure: 新 API、Profiler 参数一次涌入，或已懂的小问题仍反复练习。
Example interaction pattern: learner 既说“很小的问题直接过”，又在 Profiler 阶段说大量配置参数造成混乱。
Why it failed: 语法负担与核心概念争夺同一轮注意力。
Rule to carry into Phase 2: 每轮最多一个主要新概念；简单语法给最小答案，配置先解释它回答什么问题。

Observed teaching failure: 注释逐行复述代码而非恢复逻辑。
Example interaction pattern: learner 要求中文、函数开头先讲整体计算，强调“描述逻辑，不是展示代码”。
Why it failed: 逐行注释无法在隔周后恢复模块目的。
Rule to carry into Phase 2: 函数头记录目的/数据流/边界；行尾只保留关键 shape、axis 或陌生 API。

## 5. What Worked Well

Pattern: learner-first 首次实现 + first-blocker review。
Why it worked: C02–C05 均能从错误 shape/API 逐步修到可解释版本，同时保留 learner ownership。
Carry into Phase 2: 核心推理先由 learner 写；Codex 每轮只展开首个 blocker。

Pattern: 一行一个 shape ledger 与 `_grouped/_row/_selected` 语义命名。
Why it worked: 能在长间隔后恢复 attention/backward 的 axis ownership。
Carry into Phase 2: 新 tensor 首次出现写 shape；稳定后删去机械重复。

Pattern: 先固定 masked-dense Oracle，再以 gathered 对照，manual backward 再对 autograd/semantic Oracle。
Why it worked: 正确性问题被拆成独立证据，性能差也不会动摇数学结论。
Carry into Phase 2: 保留独立 Oracle 与窄 acceptance/debugger case。

Pattern: CUDA Event 与 Profiler 分工。
Why it worked: 前者回答 latency，后者解释调用结构；learner 最终能拒绝把 Profiler span 当稳定延迟。
Carry into Phase 2: 每个实验先写“回答的问题”和“不能回答的问题”。

Pattern: top-down design gate 与冻结透明 Reference。
Why it worked: C05 失速后加入顶层设计规则，后续能按全局→runtime→operator→kernel 漏斗学习；慢 Reference 被保留为 Oracle。
Carry into Phase 2: 先设计后函数；性能 concern 分级记录，不反向污染 Reference。

## 6. Phase 2 Learning Constraints

1. 新模块首轮必须展示问题、完整数据流、输出及下游消费者，不直接进入函数。
2. checkpoint 对应一个可独立解释的模块或实验阶段，不按单行/API 切分。
3. 每轮只推进一个主要新概念；局部结束后指出其在全链路的位置。
4. fluent 的 GQA、causal/softmax、性能证据边界直接复用，只做短 recall。
5. shape 首次出现必须标语义轴；涉及 grouped/row/selected 时保持命名和 ledger 可见。
6. LSE、backward state、support 边界与 Profiler 检索路径在复用前要求 learner 解释一次。
7. 新语法只在首次复用或实际卡住时给最小例子；不把简单推导继续做成练习。
8. production concern 只做 awareness，除非当前合同明确把它提升为实现任务。

## 7. Confidence / Evidence Boundary

高置信度判断来自多轮直接对话：GQA reshape/共享、masked–gathered 关系、softmax axis、FLOPs/AI 边界、CUDA Event、Profiler 层级，以及全部教学节奏规则。中等置信度判断来自 learner 写出代码并通过后还能解释局部语义：fixed-selection backward、scatter accumulation、shape ledger 的效果；它们不能仅凭 gate 通过升级为 fluent。

`UNCERTAIN`：`einsum`、函数式 `torch.gather`、独立配置全部 Profiler options、完整 autograd API、selected support 外 exact-zero gradient 是否已能脱离提示解释。它们即使出现在代码、测试或课程交接中，也没有足够 learner 主动复述证据，因此不归入 Fluent。
