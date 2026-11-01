# W90 · W01–W07 串行接纳与变更账本

> **执行日期**：2026-10-31。用户先批准按 [Round3 收口建议](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/template-eval-round3/docs/knowledge/template_eval_round3/ROUND3_FINAL_ACCEPTANCE.md) 启动 W01–W07 的 W90 串行验收及最小修补，随后明确回复“好，继续”。本记录把该授权理解为**允许先在 integration-staging 内串行接纳并做已列出的最小修补**，**不是**批准合并到 `learn/phase3`，也不包含 W08–W10。正式学习材料应用仍需最后的用户抽样审阅。

## 1. 固定基线和严格来源

- W00 祖先：`knowledge/dispatch-base@f533c6411a0b5c4b16f5eac7087618a733769321`。七个 worker `merge_base` 全部**恰好是此 SHA**，相对 W00 的改动没有越出各自 `docs/knowledge/workstreams/WXX/`。
- 训练与历史课程的冻结事实源：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，不是当前漂移的 `learn/phase3` HEAD。
- 集成分支从最新 `knowledge/dispatch-base@01fdb13f914bf32d9c0f98078ef2b66feaddcc29` 创建，为保留明确的中文教学和 W90 权限规则。它基于相同 W00，而非任意 worker 分支。
- 只取每一 worker **自己的 WXX 专属 Git tree 条目**，写成一个新 Git commit 并在各次提交后使用带 `expected_sha` 的分支 fast-forward 更新；没有整分支 cherry-pick 或混合其它 worker 历史。

## 2. 每包来源、阶段 commit 与审查结论

| Work | 冻结输入 SHA | 接纳时 staging SHA | 复制文件数 | 本轮结论 |
|---|---|---|---:|---|
| W01 | `f7fedbaccc91ffac686ed8bcd54efbecb460b19c` | `b831269a8c7392f00df0d766b43e6fa2d935aa16` | 10 | 主体 KEEP，审查建议 `ACCEPTED` |
| W02 | `6e9c1cb7290b9f316a8f3e708fd2b318792d802d` | `a0b314e58f00c41364fa78d453db9dccb59710ed` | 8 | `ACCEPTED_PARTIAL`，最终例子附三项结果自核；来源表增加直接的算法合同锚点 |
| W03 | `47da436e313d08f55cb429b56ad7f2c03f92c3d0` | `a5acef5fcf85b5f7a0ad0a513c00d1d5fe250a50` | 12 | `ACCEPTED_PARTIAL`，训练职责和时间轴简要解释 |
| W04 | `006f158ed0ec4c9eeef8c029c842dd4e01e025a5` | `b4925c9a34e965f43e044e12db5a95f8f6e0c569` | 12 | `ACCEPTED_PARTIAL`，诊断题去提示、末窗证据增补 |
| W05 | `a69958e519a6f79f8d92a1a295299b14e8441981` | `91db5af5bfe5c1ad37cbcbfa2a87f5a4c3f727ce` | 13 | 主体 KEEP，审查建议 `ACCEPTED` |
| W06 | `c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd` | `6b9275bc90ba070452fdc1c2e66eff1fb21c065d` | 21 | `ACCEPTED_PARTIAL`，指定新版 Quick、唯一 Main、首屏角色 |
| W07 | `65a4d388e8dad78402de8755159fee204fff8121` | `92c839250ad3da18f730038489d5597fbdf4785e` | 9 | `ACCEPTED_PARTIAL`，替换“术语直接用”措辞 |

**合计 85 个原 Work 文件**。上述 `ACCEPTED_PARTIAL` 表示“在 staging 保留技术主体并实施已批准最小改动”；不是对用户延迟记忆的评级，也不是 W01–W10 全案最终接受。

## 3. 从冻结候选到集成稿，仅修改了这些文件

| Work | 被改的文件 | 精确理由 |
|---|---|---|
| W01 | 无 | 数学推导、中间轴与证据完备，不因模板改版增加冗余 |
| W02 | `V2_MAIN_REVIEW.md`、`CLAIMS.md` | 原有正确算例后补三项自核；将 W02-03 的输出形状来源定位到 C01 数学合同（保留原 Gate 锚点） |
| W03 | `REVIEW_CANDIDATES.md`、`V2_STATE_AND_GRADIENT_PROBES.md` | 首屏说清两条训练任务；`s` 已完成更新→第 `s+1` 次计算的短时间线；解释“backbone”具体指前面的网络 |
| W04 | `FINAL_REVIEW.md`、`V2_QUICK_RECALL.md`、`REVIEW_ENTRYPOINT.md` | 先介绍诊断的实际问题、Quick 第1题移除提前给出的假设列表、附最新 R3 远端 KL 复算而保留旧日期事实 |
| W05 | 无 | 原数学/实证 Main 已定义核心概念，避免无必要重写 |
| W06 | `INTEGRATED_STUDY_GUIDE.md`、`REVIEW_CANDIDATES.md`、`V2_QUICK_RECALL.md` | Main 指错旧 Quick 的版本导航纠正；旧候选指向唯一导航；四态/optimizer 的题目前导 |
| W07 | `V2_MAIN_REVIEW.md` | 用线程持有什么、怎样交换、何时同步替代“术语直接用”；原 GPU 算法、Scan 双同步与性能约束未改 |

**文件外的归位**：W90 新建 `docs/knowledge/integration/` 下的学习入口、合并日志、覆盖矩阵与最终 QA；W01–W07 的历史 `CLAIMS/SOURCES/QA` 和实验档均保留。**没有修改** `src/`、`tests/`、`CURRENT_STATE.md`、历史 Findings/Progress/Gate 或正式 Wiki 的其它工作分支。

## 4. 证据来源等级

- 每个 Work 的 `SOURCES.md`、`CLAIMS.md`、`QA.md` 均存在，且 claims 至少 8 条。
- 本轮从每包前 8 条主张引用提取冻结课程链接，**56 条主张最初对应 92 处 GitHub 文件引用，集成后因 W02 补充精确数学合同锚点增至 93 处**；所有引用的提交 SHA 与文件路径均在冻结课程 Git tree 内存在（见 [INTEGRATION_QA](INTEGRATION_QA.md)）。这是**引用结构校验**；它本身不能代替对每个自然语言断言的逐字事实复核。对应 worker 历史原文检查、Round3 的 21 题机制支持审查与 W04 R3 原始日志复算构成实际内容证据，范围分别记录。
- W04 修复：R2 new P0 [后续独立审查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md) 已关闭，**不等于全训练复现**。
- W02/W03/W07 的用户 v2 测试是**独立闭卷初始作答**，没有进行经过复习后的无提示迁移或跨周延迟测量；W01/W04/W05/W06 没有本轮真人复测。

## 5. 已知待继续的阶段

W08（GPT 对话学习证据）、W09（本地工程原始证据）、W10（Wiki schema/lint）**没有在本次授权范围**，必须分别按原任务单处理。完整 W90 中的全十包 Wiki 对照、W10 lint、全部正式 Review/Wiki 归位尚未完成。此处是 **`W01_W07_STAGED_AND_POLISHED / FINAL_USER_SAMPLE_PENDING`**，不是 `W90_ALL_COMPLETE`。

**2026-10-31 用户反馈更新**：用户查看统一阅读入口与 W03/W06/W07 的新解释后回复“我感觉还不错，OK”，表示本轮**阅读体验抽样可以接受**。这仅解除 W01–W07 staging 的阅读入口抽样待审状态；不表示批准全量合并、W08–W10、长期记忆效果或向 `learn/phase3` 自动发 PR。

用户抽样已确认；仍需完成剩余 W08–W10 范围决策以及是否向 `learn/phase3` 发 PR 的单独决定。不得自动合入。

---

## 6. 2026-11-01：用户明确授权补接 W08–W10（W90 第二段）

**新授权**：用户明确接受 `W08`、`W09`、`W10` 为 `ACCEPTED_PARTIAL`，并要求继续在 `knowledge/integration-staging` 完成全十包整理、去重与 QA；**禁止自动并入 `learn/phase3` 或 `main`**，到最终验收时才报告。

| Work | 原独立 worker SHA | 串行接纳后的 stage commit | 源文件数 | 验收 |
|---|---|---|---:|---|
| W08 | `1a57a7150de3d029eab54a66243a21ace8edfc69` | `dc64c28d6d4aebb4151cf52cd6d9e956036203f8` | 10 | `ACCEPTED_PARTIAL`：真实 GPT 导出 34 主 MSA 会话，审 21 事件；私人原话不发布 |
| W09 | `b42cc9faa6e89222606170754386d32a9357e532` | `9a72461f52691c7185aea599c62ba470b96163a0` | 16 | `ACCEPTED_PARTIAL`：已恢复部分本地证据，历史 dirty patch/训练重跑仍未证 |
| W10 | `f0999a7ac98a28c7cce9e0af77db3ba90c631981` | `ee139f880d1a1a0bd6b2d2c4a202a190080a4b39` | 13 | `ACCEPTED_PARTIAL`：Schema、lint、fixtures 和 A/B 预案，真实用户效果未测 |

以上三笔均以 worker 自身 Git tree 中 `docs/knowledge/workstreams/WXX/` 的 blob SHA 为原件，建立在阶段性 staging tree 上，**严格使用前一 staging HEAD 作为 parent，且只有目标专属目录发生新增**。不是整分支合并，也没有回写任何 worker 冻结历史原文。W01–W07 的 85 个 Work 文件按第一段原样保留；现在 Work 源文件合计 **124 个**。

### W90 统一整理与归属（只改 integration 目录）

- [LEARNING_ENTRY](LEARNING_ENTRY.md)：统一十包按问题选择的中文入口；W08–W10 定位为取证、研究实践、知识平台而非额外三章强制课。
- [OWNERSHIP_AND_DEDUP](OWNERSHIP_AND_DEDUP.md)：为机制、科学结论、个人学习事实、工程证据身份、Wiki 结构分别选**唯一 owner**，其它工作包只链接。
- [COVERAGE_MATRIX](COVERAGE_MATRIX.md)：明确 10/10 已 stage、缺口与未证明事项。
- [INTEGRATION_QA](INTEGRATION_QA.md)：新增第二段集成 QA，保留之前 2026-10-31 的第一段审查结论，避免抹平历史时点。

W90 **没有**将“ChatGPT 曾有完整对话”说成“已证长期记忆”，也没有把“本地统计已复算”说成“旧训练已复现”。用户最终抽样后，才讨论是否发往 `learn/phase3` 的 PR。
