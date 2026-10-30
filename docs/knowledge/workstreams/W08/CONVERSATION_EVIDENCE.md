# W08 · CONVERSATION_EVIDENCE：历史学习摩擦与对话可追溯等级

> **不是全文聊天导出**，不包含私密完整 transcript、会话 URL 或凭空构造的 message ID。本文件用于解释“哪个观察来自用户，哪个来自二次整理”。完整学习故事不得由课程模拟脚本代替。

## 可恢复的直接片段：D 层

| 时间 | 用户行为（简要改述，不是逐字引述） | 对学习模型产生的实际影响 | 缺口 |
|---|---|---|---|
| 2026-08-26（P1 Profiler） | 希望只讲 Profiler 新增参数和语法，不要重新解释自己已完成的旧代码 | 区分 API 首次学习与已掌握实现的增量讲解 | 缺实际完整代码/对话全文，参数独立配置能力未知 |
| 2026-09-03（P2-C02） | 对 `-inf` 能否尽早过滤提出质疑，随后接受和重建 local 强制入选、value/index、invalid/sentinel 排序思路 | 从“可否在 top-k 丢弃非法项”变为严格的 canonical packed-prefix 方案 | 缺同一次完整问题—回答—复述的每一轮原文 |
| 2026-09-03（P2-C02） | 质疑重复的 defensive input checks 被 AI 既设计需求、又写测试和代码 | 将课程 Reference 的 validation budget 收敛到会引发数学错误的必要检查 | 不表明用户从未需要工程边界校验 |
| 2026-09-07（P2-C03） | 明确表示目标是把 C01/C02/Main 对接成全链路，不需要重读自己写的 gather 循环 | 教学焦点从 helper 复述转为 architecture/consumer/dataflow | 需要本地提交过程才能判定每个边界具体怎么落地 |
| 2026-09-07（P2-C03） | 连续问 class/module/单 function 一文件、算子为何独立、`block_ids` 与 `aux` 含义 | 暴露 parameter 与 transient metadata 生命周期、文件结构与语义边界的混淆 | 尚无完整独立作答的时序回放 |
| 2026-09-13/16（P2-C04/05） | 请求继续章节，部分机制表示容易理解 | 只说明有对话进展 | 不足以推断 KL 梯度、resume 等具体掌握 |
| 2026-10-29（长期保持） | 质疑 AI 对话速度与记忆保持的权衡，希望针对 MSA 识别值得停下来推导的内容 | 形成间隔提取、自然复用和离线独立推导的课程要求 | 尚无正式延迟测试结果 |

这里的 D 表示在**当前项目历史上下文中可见用户消息片段**，不是能单击打开的原始完整网页。未因这些片段取得所有 GPT 归档对话的 access。

## 仅历史检索概述：M 层

| 日期 | 可恢复事实 | 不能保证什么 |
|---|---|---|
| 2026-07-28 | 用户参与 GQA 分组、共享 KV 梯度累加推导；曾答出 Hq=12/Hkv=3/G=4 | 不能恢复全组题目或全部反向计算细节 |
| 2026-07-30 | support C01 对 Tensor 测试、索引/shape 和 sentinel 的探索 | 没有逐行完整原始实时代码和调试 stdout |
| 2026-08-26/30 | P1 中断后主动要求回查 GitHub 复学；反馈 backward 更难、Profiler 更陌生 | 不能直接计算知识遗忘速度或新的掌握等级 |
| 2026-09-02/04 | 曾手推 backward 并在 dV 的 transpose 出现小错误，随后进入 save/recompute 讨论 | 缺原纸笔推导/独立新题 |
| 2026-09-06 | C02 local/排序/invalid 逻辑继续梳理 | 不证明 W02 的所有 19 条都由用户自己从头写出 |
| 2026-10-29 | P3-CS149 学习记录包括 Work/Span 及 GPU 执行层级困难 | 具体 S01–S07 的原始逐轮消息不完整 |

## 仓库历史二次报告：R 层

- [P1 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md)：历史反馈被整理为 Fluent/Fragile/API A–C；其**“Fluent”只适合描述当时互动中的表现**，不得视作今日跨周无提示成绩。
- [P3 C01 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)：S08 含 CUDA thread、shuffle、barrier、shared array、Scan 的误区/纠正，但属于事后笔记而非对话逐条转录。
- [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)：可用于核对 Module ownership 和 C03 的阶段证据范围；源码正确性不能直接代替心理表征证据。
- [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md)：记录切换策略成本口径的修正，不保证用户的原始谈话逐句可证。

## 用户实际难点分类（推理性分类，不是诊断标签）

| 类别 | 主要阶段 | 重要而可迁移的失败模式 | 推荐未来验证方式 |
|---|---|---|---|
| 数学 → Tensor/代码 | P1 backward、P2 selection | 思路已有，但 axis、scatter、mask、API 的具体实现转换卡住 | 给新 shape/小数组，让用户无提示写一个变形推导或最短 patch |
| 单元 → 全链路架构 | P1 support vs Main、P2 C03 | 局部模块都理解，未先给出 producer/consumer/ownership | 用 1 张图解释 block_ids 汇合、Parameter/metadata 生命周期 |
| 代理指标 → 功能证据 | P2 C06/C07 | KL、Coverage、logits/NLL、train/held-out 差异可能被混用 | 新数据例解释每个 metric 能/不能回答的因果问题 |
| 抽象复杂度 → 真实执行 | P1 Profiler、P3 GPU/Scan | Work/Span、理论 FLOPs 与 launch/memory/synchronization 之间缺成本模型 | 按新 workload 分解 runtime 项，再决定需测量什么 |
| 记忆提取 → 机制内化 | 跨 P1–P3 | “理解 AI 解释”不足以证明延迟主动重建 | 在真实 P3/P4 消费者出现时做少量冷启动，而非整章重学 |

## 仍不可访问的原始对话 / Codex 分工

- **GPT 原始聊天含已归档**：需要可枚举导出或支持读取原聊天的访问能力；当前检索是“片段与摘要”，**不是完整覆盖**。原消息只有 GPT 记录能验证，不得交给 Codex 凭 git 反推。
- **本地 Codex 会话/patch/测试**：适合恢复 P1 C01–C05、P2 C01–C05 的首个 blocker、learner-owned 改动轨迹和真实 stdout；证据所有权归 W09。
- **历史 ZIP**：`06_FULL_COURSE_ARCHIVE_LOCAL_ONLY` 是旧版课程/学习者模拟审计，已检查并排除，不可用于个人实际作答的“补足”。
- **延迟记忆保持**：历史日志无法替代未来无提示抽检。当前保持状态为 `UNKNOWN`。
