# Round 3 评估包 QA｜实际做了什么

## 1. 可查验的输入及写权限

- W01/W02/W03/W04/W05/W06/W07 的完整冻结 HEAD SHA 均来自本次 GitHub 提交列表，固定见 [FROZEN_CANDIDATES](FROZEN_CANDIDATES.md)。其中 W03、W05 对应旧卡另用**精确历史 commit**，不把 current branch 的修订稿错当旧稿。
- 共同事实源固定 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；只读检查了 W01/W02/W03/W04/W05/W06/W07 的已发布材料，部分 Tensor/恢复测试文件，和新 Pilot 的 `PYTEST_DEBUG_WORKFLOW.md`。
- 本分支只写 `docs/knowledge/template_eval_round3/` 和本分支单独的 `AGENTS.md` 狭窄授权；不改动其它 WXX、课程任务、源码、测试或 W90。

## 2. 题目与判据的结构性 QA

- `EVALUATION_TASKS`：每类 **3 题**，共 7×3=21；包含机制、反例/故障和新条件迁移。
- `ANSWER_KEYS`：21 个题 ID 与分组一一对应；均说明数学或源码合同，不把自造数值写成原始运行输出。
- `COMPARATIVE_AUDIT`：21/21 有候选材料对照及理由；W04/W06 的 Quick/Main/Source 因用途不同不强行给单一胜者。
- `F` 是硬门槛；不以“V2 较长”或“worker QA 写了 PASS”作为优劣证据。
- **限制**：本次是 reviewer 对冻结文档的静态支持度核对，不是随机化人类 trial，也未进行隔离模型的限时答题。任何 R/X 都是文档结构“支持”而不是实际记忆得分。

## 3. 已执行的 10 项纯算术/规则自检

| 自检 | 计算 | 结果 |
|---|---|---|
| M01 | `Pᵀ@[1,2,-1]` | `[0.6,1.4]` |
| I01-A | local 临时 +inf 后 descending/tie by ID | `rank=[2,0,1,3]` |
| I01-B | Nb sentinel→canonical、有效数 | `[0,1,2,-1], count=3` |
| MD01 | `0.2×(4−(−1))` | `1` |
| MD02 | `log(1+exp(−1))` vs `log(1+exp(1))` | `0.3132616875 < 1.3132616875` |
| MD03 | 两份同权重内 `sparse−full` | `0.20, 0.05`（浮点容差内） |
| A02 | `1.415−1.420−1.390+1.400` | `≈0.005` |
| A03 | `100×2` vs `60×1.5+40×1.3` | `200 vs 142` |
| H02 | Hillis–Steele d1/d2，输入 [1,3,0,2] | `[1,4,3,2]→[1,4,4,6]` |
| H03 | [1,2,1,2] Exclusive prefix | `[0,1,3,4]` |

这些通过**在当前评估环境实际执行的 JavaScript 数值与列表断言**；明确不是运行 MSA Reference、CUDA、PyTorch pytest 或原学习者答题。A02 使用绝对容差 `1e-12`，不把浮点 `0.0050000000000001155` 当作公式不一致。

## 4. Pilot 的来源与可验证性

- 唯一新原料：`docs/learning/PYTEST_DEBUG_WORKFLOW.md`，未参与 W01–W07 的七类型模板归纳。
- Pilot 采用流程/调试型 P，产生一个 Main，不额外生产冗余 Quick/Deep。
- 七项重要源合同在 [PILOT_EVALUATION.md](PILOT_EVALUATION.md) 分层检查，**P1-C01 padding clamp 导致 mask 写错的故事只是假设，未运行、未宣称真实 bug**。
- 三个新流程情境有基于原材料的判断路径；没有真正的 user answerer，不能叫做 3/3 真实迁移成功。
- 原 `PYTEST_DEBUG_WORKFLOW` 更适合照着操作的完整源手册；Pilot 可能更适合重新构建调试思路，尚无阅读成本实测优势。

## 4A. 真人作答与七稿终审（本轮新增）

- 用户已真实提交 v2 的 W02、W03-A、W03-B、W07 闭卷作答，逐项原样观测见 [USER_VALIDATION_V2_OBSERVATIONS.md](USER_VALIDATION_V2_OBSERVATIONS.md)；KL 概率调整方向的原稿文字错误由用户本人说明为“写反了”，故归档为 `SELF_REPORTED_SLIP`，不是已证明的训练机制错误。
- **首卷题面不自包含**，不应以 `valid_count` 未定义的单位判学习者机制失败。v2 W02 自身条件定义完整；其 q=9 count / token 边界错误可以作为实际观察。
- 新增 [Template v3.1](TEMPLATE_V3_1.md)、[W01–W07 逐份静态审查](W01_W07_FINAL_AUDIT.md)、[短中文进入稿](READER_ENTRY_BRIDGES.md) 和 [收口接纳建议](ROUND3_FINAL_ACCEPTANCE.md)。W02 的冻结 Main **实际已经有** valid_count 单位和 token 数示例，审查未虚构内容空白。
- 复核 W06 Main 第3行链接旧 `QUICK_RECALL.md`，W06 独立入口选择新 `V2_QUICK_RECALL.md`；**两个文件均存在，问题是版本导航不一致，不是死链接**。
- 未在此审查修改 W01–W07 冻结正文；W90 仍需用户审批、逐支源 QA、之后正式归位。

## 5. 尚有的局限与下一门

| 项目 | 状态 |
|---|---|
| 21 题的冻结候选**静态文档支持度** | **REVIEWED_WITH_SCOPE** |
| 10 条小数值/规则自检 | **EXECUTED_PASS** |
| 新类别 P 的 Pilot 内容和源合同 | **DOCUMENT_PASS_WITH_SCOPE** |
| 21 题真实隔离 answerer 实验 | **NOT_RUN** |
| 用户 v2 新题闭卷初始表现 | **BASELINE_RECORDED**（W02/W03/W07），[原始观测](USER_VALIDATION_V2_OBSERVATIONS.md)；复习后迁移及延迟保持均 **NOT_TESTED** |
| W04 R4/R5/R8 已提交末窗原文 1000×3 行独立复算 | **REMOTE_NUMERIC_ACCEPTED**；[R3 独立审查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)，不含原本机完整日志逐字节比对或重跑训练 |
| 完整 W01–W07 源码/GPU 回归 | **NOT_RUN** |
| Template v3.1 用户采用及 W90 决策 | **PENDING_USER_APPROVAL**；[收口报告](ROUND3_FINAL_ACCEPTANCE.md) |
| W90 集成 | **NOT_STARTED / NO_AUTO_MERGE** |

如用户同意，下一次单独生成一组没有刊登在本公开评估文件中的新题，先获取用户不看材料的作答，再诊断错误、打开对应 Quick/Main/Deep；这样才有机会对“实际复习收益”取得直接观察。
