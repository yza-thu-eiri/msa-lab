# W01 二次复核：历史对话线索与复习材料适配

> 复核日期：2026-10-30。目的不是重建一份新教材，而是检查 [W01 五张复习卡](REVIEW_CANDIDATES.md) 是否符合当时 learner 的实际学习路径。**区分“仓库历史复盘报告”“可恢复的对话摘要线索”“真实消息原文”**；后两者不能互相冒充。

## 找到了什么，以及证据强度

| 线索 | 时间/章节 | 能够成立的描述 | 来源级别 | 仍缺什么 |
|---|---|---|---|---|
| 历史个人复盘 | 2026-08-30 / P1 全阶段 | C01–C03 相对顺畅；C04 的困难集中于反向传播全图位置、shape/axis 与代码实现；C05 主要新增负担是 Profiler 参数、运行时证据视图和实验组织 | **A：GitHub 冻结的 [Learner Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) 明确记载** | 对应 GPT/Codex 原消息的逐条 ID/时间仍未取得 |
| 个人反馈摘要 | 2026-08-30 / P1 课程改进讨论 | learner 对 C01–C03 体验相对好；C04 “口头能理解”到独立写代码仍有距离，数学↔张量↔代码需要阶段性映射；C05 profiler 是高门槛新领域 | **B：可恢复的历史对话索引摘要，非原文引用** | 原始聊天、前后文、具体独立回答 |
| API 与形状 | C02–C04 | where(condition)[0]、torch.arange 的 dtype/device，flatten/unsqueeze/广播、`matmul/@` 的收缩轴，后来仍需要最小例子或提示 | **A：Retrospective 的 API 条目和 Notes** | 哪些错误由 learner 自己修复、改过几轮、事隔多久还能复现 |
| C04 反向传播 | P1-C04 | `LSE` 保存中间状态和可微输出的两种用途；dQ/dK/dV 来源与写回 owner 容易发生层级混淆 | **A：Retrospective 的 fragile 分类与 C04 Task** | 是否可直接拿一张新 shape 独立把公式翻译成代码 |
| C05 Profiler | 2026-08-28–30 | CUDA Event 基础后来能解释，但 Profiler schedule、trace/表格选择、Python 参数和数据处理存在独立配置困难 | **A：Retrospective + C05 Freeze/Notes** | Codex 项目对话与本地 benchmark 代码注释的完整变更历史 |
| 早期 C04/C05 对话定位线索 | 2026-08-02、08-26、08-28 | 项目曾处于 C04 学习 / frozen code 与 C05 smoke、dense_sdpa 代码理解阶段；是定位会话的日期线索 | **B：历史会话主题摘要** | 真实 chat transcript、消息唯一编号与 learner 自发答题 |
| 延迟记忆表现 | 2026-10-30 | 现有检索未证实当日无提示正确复现了 P1 所有难点 | **C：没有可核验来源** | 用户真实冷启动表现，不能从 W01 QA PASS 推出 |

**显式范围**：本次检查了当前可恢复历史主题摘要与 GitHub 历史复盘；**没有拿到全部 GPT 原始聊天记录**。时间只帮助检索，不代表每条摘要都是逐字引用。局部学习证据来自既有复盘记录，而不是本次向 learner 出题验收。

## 对 W01 复习卡的具体复核意见

1. **原有卡 1、2（选块/因果与 GQA）没有技术问题，但不应按相同权重反复学习。** 原始复盘已把这些机制归为当时熟悉的主题；建议用 30 秒快速口头恢复即可。
2. **卡 3、4（dQ/dK/dV 写回与 LSE）符合真正需要恢复的概念。** 但历史障碍不仅是公式解释，更是“局部公式→当前 tensor shape/axis→写回到哪个原始位置”。补一段简短的代码映射检查，不要求现在写整段程序。
3. **卡 5（少算却更慢）核心结论已经被当时理解，真正不稳定的是如何操作 Profiler 找证据。** 因此加“问题→该看哪个视图→如何回到实际代码”三步，而不是再增加理论 FLOPs 的复述。
4. **API 语法不应被塞进五张机制卡的正文**；给一个按需恢复入口：where 的 [0]、arange 的 device/dtype、广播/收缩轴、Profiler schedule。在需要写代码时才查对应 Notes/Code 记录。
5. **W01 QA 的 PASS 是知识文档忠实性通过，不是最优学习效果已实测。** 复习卡是否能帮助下一次独立实现，还需将来在自然消费者/冷启动中观察，暂不强行安排旧知识的重复 Gate。

## 需由本地 Codex 后续回收什么

[独立 Codex 提取任务](CODEX_LOCAL_P1_EXTRACTION_TASK.md) 已明确 P1-C04/C05 首选源码/benchmark、备注与会话索引、只读范围、产物和隐私要求。任务目的是找回**用户实际从“会说”到“会写”的转变证据**，不是要 Codex 补造原始 GPT 聊天，更不是重新运行性能测试。

**建议本次 W01 接受范围**：技术内容 QA 仍为 PASS；对话史证据为 source-limited，后续收到本地证据再更新个人学习复盘的证据标注，而不是现在提前合并到正式课程。
