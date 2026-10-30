# W03｜阶段总结与技术复习手稿审查

**来源**：核对 W00 派工卡 W03、W03 SOURCES/CLAIMS/REVIEW_CANDIDATES/QA、用户提供的 `03_PHASE_SUMMARY_TEMPLATE/PHASE_SUMMARY_TEMPLATE.md`，以及 W05 v4.1 的写法作为风格参考。**这是一份写作质量审查，不改变 C04/C05 技术结论。**

## 审查结论

- `source_fidelity=PASS (historical-text scoped)`：15 条 claim 和固定原文已核对；Codex 本地工件/完整 GPT 对话仍未补齐。
- `technical_explanation=REVISE_REQUIRED`：目前三张 ownership 卡用了大量 selected support、KL、Q/K、detach、derived mode、exact resume，却缺少每个技术问题本身、为什么设计这一机制、它排除什么故障的连续解释。现状更像交接速记，不是可独立恢复技术背景的个人手稿。
- `learner_retention=UNCONFIRMED`：用户已明确表示目前记不得 W03；**不得**将“历史 Gate 通过”或摘要记载的当场理解写成现在已掌握。
- `user_acceptance=ON_HOLD`，不得进入 W90 staging。

## 具体建议：只调整 Review 层，不改事实账本

1. **Routing-KL 到底监督了什么？为什么 teacher 和 Index 路径各自 detach？** 定义当前有效 token support、GQA 概率平均、KL 的作用对象与梯度屏障；解释未选中 block 的监督盲区。保留真正解释机制的公式，不堆砌梯度符号。
2. **FULL warmup 何时切到 SPARSE？为什么 mode 不需要独立保存？** 以 `global_step < warmup_steps` 的严格边界解释训练计数权威和 mode 派生；明确 Full KL 仍计算 Index Q/K，diagnostics 的 selection 不控制 Main。
3. **initialize model 与 exact resume 的区别是什么？** 解释权重、优化器及调度器、RNG、数据 cursor 与 safe-point 的作用；历史三种 split 仅证明当时 one-layer harness 的范围。

**图的使用**：如文本不能快速解释两个 detach 的梯度 owner，可用一张 teacher/student 与 stop-gradient 的数据流示意图；warmup 条件式本身不需要另画一张大图。每个概念首次出现要定义，但无须写成基础科普。

## 对阶段总结模板的特殊要求

用户上传的 Phase Summary 模板偏重下阶段工程交接：成果、commit/Gate、证据、跨阶段合同、失败和开放入口。W03 的“学会了什么”应拆为 `technical_completed`、`historical_learner_evidence`、`current_retention=UNCONFIRMED`，不把工程完成偷换为记忆保持。

## 下一步与权限

先保留现有 `CLAIMS.md` 和旧 QA；以后在 W03 分支内单独重写 `REVIEW_CANDIDATES.md` 并做 readability QA，仍须用户确认。现在只是审查，不重新训练、不修改课程源文件、**不自动合并**。