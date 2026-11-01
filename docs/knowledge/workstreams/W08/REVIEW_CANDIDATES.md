# W08 · REVIEW_CANDIDATES：基于学习摩擦的短恢复卡

> 这些是**后续跨章节自然任务中的提示建议**，不是新增课程任务/强制测试。只对确有历史学习摩擦、且可迁移的机制建立恢复入口，避免复制 P1 Retrospective、C03 Closure、Router Playbook 或 P3 S08 Notes。

## A · 从公式到 Tensor 写回（P1 → P3 backward）

历史卡点：backward 数学局部可理解，但 `[B,N,Hq,D]`、GQA grouped、selected `M` 和原始 K/V 坐标写回之间容易脱节（R/M 层）。

**冷启动**：给一行 Q 的 GQA selected support、两个共享 KV 的 Q heads 和新的 `dO`，不看答案说明 `dV` 从哪里累计、哪些维是求和轴、scatter-add 应写回哪里。只要解释一次完整 owner chain，不要再抄标准 backward 全公式。

回查：[P1 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md#L45)，后续消费者 P3 hybrid backward。

## B · 算法排序与 canonical metadata（P2 C02 → P3 Index GPU）

历史卡点：用户曾主动推导 local +inf / -inf validity / sentinel -1，同时会被 API 和多种排序目的扰乱（D/M 层）。

**冷启动**：改变 Nb、k、early query、tie 和 local relevance，先选合法块，再把结果整理成 canonical padded IDs。要求分清 `rank score`、`selected value`、`selected ID`、`valid_count`，不要求背出 PyTorch 每一个函数名。

回查：[P2 C02](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)，[P2 API Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md)。

## C · 从完整系统到 module boundary（P2 C03 → Kernel/Runtime）

历史卡点：之前围绕 class/module/file split、Parameter 与 forward-only metadata、Main 消费者反复提问（D 层）。

**冷启动**：准备替换 Index/Top-k 为 Kernel 时，先说明 `x_attn → Index → block_ids → support/Main → O → o_proj` 的 producer/consumer；指出哪些属于每个 forward 的 Tensor，哪些属于长期 Parameter；fixed control 怎么隔离错误。**不重复文件命名争论。**

回查：[C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)。

## D · 先定位指标再定因果（P1 Profiler → P3 GPU；P2 C06/07 → 训练）

历史卡点：会解释个别 FLOPs、Event 与 Profiler 概念，但面对复杂 trace 和学习率/支持集变化时容易丢掉整体证据层级（R/M）。

**冷启动**：给一个“少算 FLOPs 却更慢、KL 高但 NTP 变化小”的混合案例，分别提出一项数值对照与一项 profiler 归因；说明哪个结论暂时不能证明。

回查：[P1 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md)、[Router Investigation](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。

## E · Warp/Block 共享与 Scan 顺序（P3 C01 → S09/实际 Kernel）

历史卡点：S08 的 learning notes 记载 `partial[warp_id]` ownership、`__syncthreads()` 可见性、Blelloch down-sweep 误解（R 层）。

**冷启动**：不用原 64-thread 例子，选 2 warps reduction 或 8 元素 scan，指出每个共享槽的写者、何时可读、左区间总和与父 prefix 如何传递。区分 work/span 下界和实际包含 launch/sync/IO 的时间。

回查：[P3 S08 Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md#L18)。

## 使用规则

- 下次真实消费者出现时优先选 **1–2 题**；过去一周若已经独立应用，则跳过，不机械刷题。
- 不以历史 Gate 或上面的建议题给今日记忆打分。**只有新一次无提示作答及其验证**才会升级保持证据。
- 不能用 Codex 主动生成的解题过程冒充 learner 独立恢复；若第一步只能看提示，记录“提示后恢复”而非绿。
- 原来的真实 Review/Archive 保留；此处只提议 W90 增补交叉入口，不直接写入正式课程。
