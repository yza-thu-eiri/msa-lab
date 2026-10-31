# Round 3 收口报告｜Template v3.1 与 W01–W07 接纳建议

**状态：`REVIEW_COMPLETE_WITH_CONDITIONS / WAITING_USER_DECISION`。** 七个 Work 的文档审查与真实 v2 试题观察已做完；**没有把用户作答等同于长期记忆改善，也没有执行 W90 集成**。

## 1. 本轮实际产物

| 产物 | 位置 | 使用方式 |
|---|---|---|
| 冻结原文和历史 SHA | [FROZEN_CANDIDATES](FROZEN_CANDIDATES.md) | 只按完整 SHA 接纳，不用浮动 HEAD |
| 21 题静态支持度比较 | [COMPARATIVE_AUDIT](COMPARATIVE_AUDIT.md) | 验证正文能否提供推理中间步骤，**不是**人类迁移成绩 |
| 真人 v2 闭卷原始观测 | [USER_VALIDATION_V2_OBSERVATIONS](USER_VALIDATION_V2_OBSERVATIONS.md) | W02/W03-A/W03-B/W07，纠正 KL 笔误归因，保留时间线失误 |
| 本轮编辑准则 | **[TEMPLATE_V3_1](TEMPLATE_V3_1.md)** | v3.0 的明确后继版本：先说具体事情，再给专业术语；保留知识类型特点 |
| 七份文档的必要修补表 | **[W01_W07_FINAL_AUDIT](W01_W07_FINAL_AUDIT.md)** | 指定每个 Work 的保留内容、风险和 W90 最小改动 |
| 可直接拿来读的短入口 | **[READER_ENTRY_BRIDGES](READER_ENTRY_BRIDGES.md)** | W90 按需复用；非新独立 Main |
| 未参与原七类归纳的 Pilot | [PILOT_EVALUATION](PILOT_EVALUATION.md) | 引入 P（调试操作流程）类，不能当独立读者实测 |
| W04 原始证据缺口修复 | [R3 远端数据独立复核](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md) | R4/R5/R8 每个 1000 行，R8 full-pool 200 行已验证，**非重新训练** |

## 2. 对 W01–W07 的接纳建议（这是 reviewer 建议，不是用户裁决）

| Work | 建议接纳类别 | 正文是否重写 | 集成前必须处理的最小事项 |
|---|---|---|---|
| W01 | **RECOMMEND_ACCEPT** | 否 | 可选一句中文引导，不应要求重写数学和梯度 |
| W02 | **RECOMMEND_ACCEPT_PARTIAL** | 否 | 在现有 §2 的正确三字段例子后增加一次输出三字段/当前位置自检 |
| W03 | **RECOMMEND_ACCEPT_PARTIAL** | 否 | 首屏恢复 Main/Index/KL 角色；补 `s` 已完成→第 `s+1` 次 forward 时间轴；首次出现 backbone 解释具体输入来源 |
| W04 | **RECOMMEND_ACCEPT_PARTIAL** | 否 | Quick 问题去掉提前列出的候选解释；Source 追加远端 R3 状态，保留历史日期 |
| W05 | **RECOMMEND_ACCEPT** | 否 | 保留 v4.1 的公式、受控实证及结论，无需为模板改写 |
| W06 | **RECOMMEND_ACCEPT_PARTIAL** | 否 | 五章 Main 第3行推荐的旧 `QUICK_RECALL.md` 改为 **`V2_QUICK_RECALL.md`**；旧 `REVIEW_CANDIDATES` 改指唯一入口；首屏解释两层四种模式 |
| W07 | **RECOMMEND_ACCEPT_PARTIAL** | 否 | 将首屏“术语直接用”改为一句具体的线程/warp 工作关系；保留现有逐轮 scan 和屏障代码 |

`ACCEPT_PARTIAL` 的含义是**事实与机制正文有保留价值，但集成时必须完成已定位的小修补**，不是“用户已经部分接受”。最终实际状态仍为 `USER_NOT_DECIDED`。

## 3. 真正达成了什么？

**有证据支持**：
- W01–W07 的材料在不同知识类型中有可定位的恢复路线；W01/W02/W07 的数值中间步骤有明显信息增益，W03/W06 的状态因果与 W04/W05 的实验边界有独立使用价值。
- 用户在新的自包含试题中能够恢复 W02 local/选块顺序、W03 KL 平均与监督盲区、W03 optimizer/RNG/data 因果、W07 前缀和逐轮读写；`q=9` 有效块数/自身 token、`global_step` 时钟仍发生具体失误。W03-A 打分方向在原卷写反，用户明确说是笔误；不能据此继续认定 KL 理解失败。
- 明确暴露教材问题：W07 “术语直接用”、W03/06 首屏行话、W04 Quick 过早提示、W06 Main 指向旧 Quick。
- W04 R2 P0 的历史末窗数值缺口已由 ChatGPT reviewer 从远端完整 blob 独立复算并关闭。

**尚未证明**：
- Template v3.1 比 v3.0/旧卡提高真实学习成绩或隔周保持率；本次并无严格随机/时间预算对照，也没有读稿后再做不同条件的验证。
- W01/W04/W05/W06 的个人当前掌握情况；未进行对应真人闭卷。
- 整个 W01–W10 十分支全部满足 W90 入库：此轮**只完成 W01–W07 的类型与表达审查**；W08（对话取证）、W09（工程取证）、W10（Wiki 规则与 lint）依各自原验收流程另行核对。即使用户同意七份接纳，也不等于自动通过剩余三份或整个 W90。
- P3/P4 GPU 的最终 Kernel 生产成熟度；没有重跑相关训练和性能测试。

## 4. W90 原定规则与本轮的边界

固定原协议见 [W90_INTEGRATION.md](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/dispatch-base/docs/knowledge/dispatch/W90_INTEGRATION.md)：

1. 每个 worker 按**原 W00 基线、专属目录 diff、SOURCES/CLAIMS/QA** 另做真实归档验收；
2. **用户逐支指定 ACCEPTED / REVISE / ACCEPTED_PARTIAL / BLOCKED**，不能拿本轮的 reviewer 建议代替；
3. 仅 W90 在 `knowledge/integration-staging` 串行纳入各 Work 目录、归位正式 Review 与 Wiki，最后 lint 与源查验；
4. W08/W09 如果原材料不可取得可以 PARTIAL 但须登记来源缺口；W10 的 Schema/lint/fixture 应按任务单实际验证；
5. 用户抽样通过后才考虑是否向 `learn/phase3` 提 PR；本轮**没有合并、没有启动 W90、没有更新课程 CURRENT_STATE 或 Gate**。

本轮要交给 W90 的**唯一额外编辑输入**是 [Template v3.1](TEMPLATE_V3_1.md)、[最小审查表](W01_W07_FINAL_AUDIT.md) 和 [短入口](READER_ENTRY_BRIDGES.md)。**不要将整套 Round3 QA/考试档复制进面向学习者的正式主文**。

## 5. 当前唯一需要用户参与的决策

是否**按本报告的七条建议**，允许 W90 开始**逐支验收并串行接纳 W01–W07**？这不是授权一次性合入 `learn/phase3`，也不是认可 W08–W10。若同意，由 W90 在每支完成源/路径门禁时按实际情况登记 `ACCEPTED` 或 `ACCEPTED_PARTIAL`；有新阻塞会报告，不擅自降低 QA。

推荐回复：**“同意按 Round 3 收口报告启动 W90 的 W01–W07 串行验收与最小修补，暂不合并到 learn/phase3。”**

不要求用户再做一轮重复考试。未来自然学习任务需要用到旧概念时，再进行一次短、独立的新条件应用即可；**不能将这次 same-day 测试写成 delayed retention PASS**。
