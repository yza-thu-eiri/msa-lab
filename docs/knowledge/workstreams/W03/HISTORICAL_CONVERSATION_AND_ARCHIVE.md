# W03 · 历史学习对话与旧课程归档补查（来源分层）

> 目的：尽可能从现有项目资料恢复真实学习过程；严禁根据计划/助手讲解推断 learner 当下已掌握。本文只登记学习技术相关、允许归档的最少事实，不导出私人聊天全文。

## 1. 可检索的历史对话线索（未取得完整原始消息链）

| 约略日期/会话 | 检索支持的用户行为 | 证据级别 | 不允许推出 |
|---|---|---|---|
| 2026-09-13，P2-C04 网页理论学习 | 用户要求先逐步解释 teacher；提出先 FULL warmup、之后 selected-support 自蒸馏的设想 | **project-conversation search summary**（含用户消息线索；未取得原会话 URI/逐字全文） | 不得认为已经独立实现 teacher |
| 2026-09-13，C04 reduction | 用户追问 token 求和与 support 长度影响，之后表达理解 | **conversation summary**；未取得完整推导作答 | “理解了”不是隔月仍能独立推导 |
| 2026-09-13，C04 KL gradient/GQA | 检索到用户确认 `dKL/dz_idx = P_idx - P_teacher`，并强调不同 Q heads 的 raw logits 不宜直接平均、应在概率空间聚合 | **conversation summary**（细节据检索提取；不是当前可复核的完整逐字稿） | 不能推广为完全掌握 all gradient/precision edge cases |
| 2026-09-13，C04 工程组织 | 用户明确分工“网页端理论、Codex 代码设计”，强调从系统目标→模块→数据流→接口→算法→实现→证据 | **conversation summary + project preference** | 不得说网页端已完成代码设计 |
| 2026-09-16，会话“继续P2C5的学习” | 首次听完 warmup 控制权后表示“没理解，继续”，再解释后评价“OK，这个我觉得不是很大问题，好理解的” | **project conversation context corroborated by search**；会话可定位，非可靠持久消息链接 | 当场易懂不等于实际完成 safe-point resume implementation |
| 2026-09-16，C05 收口 | 用户转去 Codex 实现练习并要求整理；讨论 `global_step+warmup_steps`、同 module/full-support KL、resume 不应重复 warmup | **conversation summary** | 不等于全部 C05-A/B/C/D 的用户逐条独立回答 |
| 2026-09-19，C05 completion 后 | 历史对话提及 C04/C05 关闭、开始 C06；用户强调先解释“要做什么”再细化 | **conversation summary**；仓库 progress 给出了独立的课程 closure 证据 | 不等于完成跨周延迟记忆测试 |

**检索限制**：已检索本项目历史对话相关上下文与可访问 Project Files；结果能检索日期/用户问答摘要，却**未提供可逐条展开的完整聊天消息记录、稳定 conversation URL 或逐字证明**。因此这些条目仅作个人学习难点线索，不能标为 `conversation-verified-full-transcript`。如未来取得原记录，需要再次对照文字和时间，再升级证据等级。

## 2. 用户已上传的旧课程归档（非 GPT 对话日志）

实际在本会话可访问的 `02_PHASE_PACKETS_P2.zip` 中检查到：

- `P2/05_P2-C04_KL_AND_OWNERSHIP.md`（`baseline_version: 1.5`）：已明确 teacher 的 GQA probability mean、teacher/input 两次 detach、selected-support KL blind spot 和梯度 probe。它是**2026-07-26 一批早期课程包设计**，不是 2026-09 的用户学习问答。
- `P2/06_P2-C05_WARMUP_AND_SWITCH.md`（`baseline_version: 1.5`）：早期设计提出以 global update 或 processed tokens 作为 switch threshold，并写了“checkpoint 保存 mode”；这**和后来定稿 C05 的 `mode=f(global_step,warmup_steps)`、不另存 mode**不同。
- 这不是当前文档自相矛盾：它是**教学设计从 v1.5 到实作冻结合同的变更**。最终 C05 合同以固定 Git 来源 `learn/phase3@be0f2c8` 的 C05 Task、Findings、Progress 为准；旧包只能用于追溯方案变化，不能反向覆盖现行事实。
- `06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip` 的顶层是旧版课程模拟审计 ZIP 与 README，并非可直接证明 2026-09 原始聊天的逐字导出。其深层 ZIP 本次未作为 C04/C05 用户作答证据。

## 3. 补充后值得在 Review 中体现的个人学习线索

1. **C04**：当时真正追问过 reduction 与 support 长度，这比把整个 KL 推导写作“没有难点”更有价值；须保留“当场讨论后理解”和“未做延迟提取”的区别。
2. **C04**：用户自己强调 probability average 与 logit average 不同，以及 `dKL/dz_idx`，可作为**检索提示**，但未得到完整原会话时不标成独立无提示证明。
3. **C05**：用户对 warmup 初始说没理解，后来认为易懂；具体恢复策略应是以后针对 `global_step` 与 derived mode 做简短无提示解释，而不是重新讲整章。
4. **方法论**：网页推理论、Codex 做代码边界/patch，长期知识记录必须分别记理论理解、工程实现与实际行为证据。

## 4. 仍无法由 ChatGPT/已上传归档补齐的东西

- 全部 2026-09-13/16 用户原始消息链、完整逐字推导及稳定会话定位（不应交给 Codex 编造）。
- C04/C05 本地 Codex 交互中的真实 learner patch/review 纠正历史，如当地 session logs 尚存。
- 当时测试运行的原始 stdout、实验 harness revision / dirty diff、checkpoint 或本地 runs；GitHub 已有**测试源码**，所以不能把“尚未在本轮执行”误写成“测试不存在”。

这些缺口的 Codex 本地只读调查合同见 [LOCAL_CODEX_EXTRACTION_TASK](LOCAL_CODEX_EXTRACTION_TASK.md)。

## 证据升级条件

**只有取到原始载体**（完整用户消息/明确会话文件、原始 CodeX session record、文件 hash/运行产物）并能定位到对应段落，才能从 summary-reported 升为 directly verified。没有载体则保留 unknown，不要求用户人工重建全部对话。
