# W08 · ChatGPT 历史对话取证：实际可达性与下一阶段方案

> 更新：2026-10-31。**仅 GPT 侧**；本地 Codex 工程取证另行执行。本文件说明什么已经检索、什么无法确认，以及如何获得可完整审计的原始聊天数据。本文不包含 ChatGPT 全量导出、私人原文或敏感字段。

## 1. 已实际尝试：主题+日期分层检索

对历史交互检索分别使用以下限定，而非笼统寻找“MSA 学习总结”：

| 查询窗口 | 搜索焦点 | 当前能够证实的例子 | 仍未获得 |
|---|---|---|---|
| 2026-07-26 至 08-30 | P1 GQA、support、fixed-selection backward、Profiler；用户回答/错误/AI 提示链 | 08-02 对 block_ids 如何关联 backward 的疑问；误判 shared KV 梯度路径数和 duplicate metadata 行为；08-26/28 对 backward 全图和注释的要求 | 连续原始 transcript、确切全部题设、归档标记 |
| 2026-09-01 至 09-20 | P2 C01–C05；BlockMax、local top-k、C03 ownership、KL/FULL-SPARSE | 09-06 用户提出开始 P2-C01 基础学习；09-07 指定 C03 应学习引导、不直接交 Codex；09-16 确认准备转本地练习；09-18 FlashAttention 反向/online-softmax 的 MSA 结合讨论 | 所有当场错误/纠正链、会话 ID、归档标记 |
| 2026-09-20 至 10-30 | C06/C07 研究设计，P3 GPU CS149/PMPP | 10-08 用户强调“引导我设计和学习”；10-09 提议真实语料替代纯 synthetic，并针对 block 竞争调整设计 | C06 83,616 token 实验的完整网页讨论、FF/SF/FS/SS 完整对话、归档标记 |
| 2026-10-29 至 10-30 | P3 S01–S08 学习的真实用户作答 | 10-29 S01：13:15 Work=20/Span=10/4P 下界10/实际12，13:16 助手纠正任务粒度约束，13:18 用户进一步推导细分任务后执行时间11 | S02–S08 完整用户问答；没有 S09 真实 GPU evidence；归档标记 |

**以上来源属于历史会话检索的带时间用户事件摘要；时间戳与相邻助手摘录不等于已下载完整原始 message/thread。** 它们提供更细的线索，尚不支持完整会话覆盖率。

## 2. 检索接口的真实限制

目前用于恢复历史对话的检索会返回相关用户事实/消息摘录和历史摘要，但**不提供可遍历的完整 ChatGPT 会话目录、每段 transcript、conversation ID 或 archived 标记**。因此即使多轮关键词查询有结果，也不能合理宣布“全部项目对话/归档对话已读”。

已有 W08 52 条事件中，H 来源必须保持“historical retrieval summary”，不能因为重复命中而升级为“用户原文逐轮提取”。

## 3. 真正全量取证需要一次性聊天导出

OpenAI 官方说明：
- ChatGPT 搜索支持普通与归档聊天，但这是用户界面的搜索能力，并不等于当前 GPT 侧取证接口可穷尽读取：https://help.openai.com/en/articles/10056348-finding-your-chats-projects-and-files-in-chatgpt
- 可以在 ChatGPT `Settings → Data controls → Export data` 提交账户数据导出请求；导出 ZIP 包括聊天历史：https://help.openai.com/en/articles/7260999-exporting-your-chatgpt-history-and-data
- 导出内容通常包含 `conversations.json`，大型导出也可能拆成多个 JSON 文件：https://help.openai.com/en/articles/9106926-transfer-exported-conversations-between-chatgpt-accounts

**注意隐私：** 导出可能包含大量与 MSA 无关的私人聊天和账户信息。优先在本地仅筛出 MSA 项目/技术学习相关对话，或只上传经过最小化的会话 JSON；不建议将原始全量导出提交公开 GitHub。

## 4. 拿到原文后的确定性处理流程

1. **建立 conversation manifest**：标真实 conversation_id/title、start/end 时间、message 数、可见删除/归档元数据（仅字段实际存在时记录），以及 MSA/P1/P2/P3 分类依据。
2. **逐轮解析用户独立行为**：只提取实际 user turns，连接前后的 assistant 回应，分开 `用户独立推导`、`被提示后修正`、`被动确认`、`AI 代写输出`。
3. **建立 event ledger**：每个事件保留原文件、conversation_id、message 定位、时间、原话最短必要摘录、前后依赖、认知变化、证据边界；原文本身留在私有数据集，不推送公开仓库。
4. **覆盖/去重 QA**：先按真实会话数/消息数给出分母，再报告覆盖率；比对现有 W08 的 52 个候选事件并纠错，未找到原文的只能保留待核。
5. **从事件到长期知识**：按 GQA/backward、BlockMax-selection、Module ownership、训练/Profiler、并行与 CUDA 主题串联跨期学习变迁；最后才精炼少数 Review。
6. **数据完整性**：不假定导出 JSON 必有归档标记；没有该字段则 `archived=UNKNOWN`，不得把“导出包含聊天历史”误解为“已验证归档列表和来源”。

## 5. 当前结论

- GPT 侧现在还能通过**章节与日期约束检索**找到新的历史行为证据；但有边际递减且覆盖分母未知。
- 若 W08 的验收目标是**系统性恢复全部原始 GPT 学习对话（含仍保留的归档）**，一次性账户导出是可核验的主要路径；在用户提供可读数据前无法宣称全量完成。
- 暂不触碰 Codex、本地日志、原始技术源码、其它 WID；此文件为 GPT-only 工作说明，不需要用户逐个打开聊天。
