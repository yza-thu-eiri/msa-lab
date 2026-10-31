# W04 · V2_COMPARISON：实验诊断 Review 的相对选择

**依据**：本包 `V2_DISPATCH.md` 与最初 `docs/knowledge/dispatch/tasks/W04_p2-c06-fitting.md`；固定事实源 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。主类型 **D：研究诊断/实验设计**，辅类型 **M：函数与指标**。历史 run 没有在第二轮重新读取、重算。

## 决策：MICRO_REVISE，不替换主阅读版

**旧稿的强项**：已有 `REVIEW_CANDIDATES.md` 的 A/B 两卡恰好命中了参数 movement≠函数改善、必须同评价域的实验比较；正式 [MSA Router Review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 已把“Router 是否学会”的主叙事写完整。因此不应该另造一篇 C06 综述，旧稿保持不动。

**旧稿薄弱处**：卡 A/B 首先公布了结论；隔几周回来，很容易再认出“0.205”“R6 8 条”却说不出**下一项该测什么**。旧稿没有把 competing hypotheses → controlled probe → decision 放成一条可自检路径。

**本轮的唯一内容增量**：[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md) 使用“**先回答四道新情境诊断题 → 再看短决策树与误判对照**”，同一实验史只留下区分判断的数字。此文件不是独立的科学新结论，也不能取代原 Router Review。

## 基于派工任务的 head-to-head 文档适配测试

| 新情境恢复任务（尚未让用户作答） | 旧卡能否恢复 | V2 快速诊断卡补了什么 | 判断 |
|---|---|---|---|
| ① Index Q/K 梯度/权重持续变化、full-pool KL 平台：提出至少三种竞争解释、选择最小判别实验 | 有 movement 层次，但主要给历史答案；独立设计流程需要自己重组 | 先问 competing hypotheses，再沿“接线 → teacher → pool → matched LR → row-level”树选择动作 | **V2 更合适**（是否真正能答出仍需用户验证） |
| ② R3 与 R4 表面 KL 近似，辨识 LR 因果、R4-pre 与 formal、pool passes | 有多条控制变量警告，事实完整 | 让用户先判断哪个是 same-pool matched comparison，再给条件与反例 | **V2 略优**；细节查账仍以旧稿和原文为准 |
| ③ 8 条 KL≈0.1135 vs full32≈0.205、R8 rotation：能否宣布全池提升 | 有“不比较不同池”的结论 | 加入迁移问题：如何读 rotating subset train vs full-pool audit，预算用 step 还是 pool passes | **V2 略优**；核心事实持平 |
| ④ 参数变、`M_h` 大变、row 好坏抵消：判断最终 plateau 的层级 | 旧卡 A 已给四层模型 | 复习时要求实际排序与解释每一层，不再直接看答案 | **两者互补** |

## F/T/R/X/N 的逐项相对自评分（0–3，非记忆测量）

| 指标 | 原 `REVIEW_CANDIDATES` | 新 `V2_QUICK_RECALL` | 依据/相对结论 |
|---|---|---|---|
| **F** 源文保真/限定 | **3** | **3** | 两稿均保存 R3 不可当 LR 单因素、8vs32 不可跨 objective、didx 未唯一归因；**持平** |
| **T** D 类型贴合 | **2** | **3** | 旧稿给重要结论；新稿显式从异常与 competing explanations 选控制变量；**V2 优** |
| **R** 能否重建推理 | **2** | **3** | 旧稿可复盘，V2 将答案移到题后并设置决策树；**预期 V2 优，需用户实际答题验证** |
| **X** 新情境迁移 | **2** | **3** | 旧稿提示 fairness，新稿要求对新平台现象明确下一项 probe；**V2 优** |
| **N** 信息密度/去重 | **3** | **3** | 旧稿两卡短，新稿约 2.3k 字符、只用于快速选择 probe；不创建第二主文；**持平** |

**不可声称的结果**：以上比较只对比**材料对任务的支持程度**，不是真实学得更牢，也没有运行 GRPO、未让 learner 做冷启动。更全面的原始实验解读，旧版更好；“第一眼如何选诊断实验”，V2 可能更好。

## 建议给用户的选择

- **保留**：成熟 Router Review + W04 旧两卡及其 SOURCES/CLAIMS/QA。
- **新增候选**：V2 诊断树作为遇到 KL 平台时的 **5 分钟主动提取**，不要与旧两卡机械合并。
- 如果用户试做题①–③时发现树过度提示或缺一个判别控制变量，可以据真实反馈再细修；在此之前 `user_acceptance=PENDING`。

## 并行 FINAL_REVIEW 版本核对（终检补记）

本次 V2 编写过程中，该独立分支还出现了 [FINAL_REVIEW.md](FINAL_REVIEW.md) 与旧 `REVIEW_CANDIDATES.md` 的导航更新，属于**并行的完整 Review 版本**，不是本 V2 生成、删除或覆盖的内容。此更新发生于本轮首次快照之后，因此不能把旧卡当成分支上唯一已有成品。

- **W04 FINAL_REVIEW**：现象→竞争解释→历史证据→参数/函数层级与同评价域判断，末尾三道自主题；比旧两卡更能直接承担完整诊断复盘。
- **V2_QUICK_RECALL**：四道问题在最前，随后才出现判别树；主要检验能否在新 KL 平台上选择下一项 probe。
- **修正后的相对判断**：`FINAL_REVIEW` 更适合**带着解释学习/查答案**；V2 更适合**先不看答案做恢复**。两者仍须用户在真实使用时决定是否共存；V2 的 `MICRO_REVISE` 不意味着淘汰并行 FINAL_REVIEW。

**权限处理**：本 V2 只新增 `V2_COMPARISON/V2_QA/V2_QUICK_RECALL` 并更新自己的 V2 文件，不修改 `FINAL_REVIEW` 或既有 Review/QA；把并行版本列入对照而非擅自回滚。
