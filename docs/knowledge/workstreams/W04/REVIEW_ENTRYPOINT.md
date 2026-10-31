# W04 · REVIEW_ENTRYPOINT：实验诊断材料的唯一入口裁决

> **本轮任务**：只决定“为哪一种认知操作打开哪一份材料”，**不**重新讲 R0–R8、不做无提示学习者测验、不重算 GPU 历史指标。依据 [ROUND3_FINISHING_DISPATCH.md](ROUND3_FINISHING_DISPATCH.md) 与 [V2_DISPATCH.md](V2_DISPATCH.md)；主类型 **D（实验诊断/判别设计）**，辅类型 **M（函数与指标）**。事实源固定 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。
>
> **唯一默认解释入口：[FINAL_REVIEW.md](FINAL_REVIEW.md)**。若想先独立做题，不看解释，则从 [V2_QUICK_RECALL.md](V2_QUICK_RECALL.md) 开始。若要做来源核验，则不以任何复习卡充当原始 run。

## 1. 目的 → 首选入口 → 可完成的认知操作 → 仍缺什么

| 实际目的 | **第一入口** | 读完应能做什么（文档适配性判断，非个人已测能力） | 仍缺什么／下一入口 |
|---|---|---|---|
| **Main / 恢复为什么 KL≈0.205** | **[FINAL_REVIEW.md](FINAL_REVIEW.md)** | 从 R0 异常出发，依次解释 optimizer/gradient、moving teacher、frozen Main、fixed-pool、matched LR、函数变化与 row 误差抵消；能明确哪些解释被削弱、哪些仍开放 | 具体 checkpoint/曲线与逐项原话查 [C06 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L115)、[Router Playbook](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L154) |
| **Active Recall / 新遇平台先自己选 probe** | **[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)** | 先不看答案，提出至少三个竞争假设，给每个假设选最小受控实验、观察量及停止/继续准则；作答后再展开 B 区决策树 | 卡片的 B 区提前读会泄露答案；若要知道 C06 当时发生什么，再回 Main |
| **Source / 实验公平性和数字查账** | **[C06 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L153) + [Router Playbook 附录 B/C](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085)** | 核对 R3/R4 是否同源、同 32×128 池、只差 LR；分开 R4-pre/formal、R6 的 8 vs 32 objective、R8 optimizer steps vs pool passes、seed/precision 的未证范围 | 真正的 run config/metrics 与脏源码补丁需本地提取；当前远端 W04 三个末窗原始文件仍不能独立重算，见 §3 |
| **Archive / 查看旧卡和演化理由** | [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) | 快速找到参数 movement 与函数改善、同评价域两个原始恢复观点 | 不是并列“最终主稿”；不要求重复读 |
| **成熟背景阅读 / Router 全章** | [MSA_ROUTER_REVIEW_GUIDE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) | 获得“Router 是否学会”及其后续功能后果的完整教学背景 | 超出 W04 C06-A/B/B2.5 的部分不搬入本目录 |
| **主张级审计** | [CLAIMS.md](CLAIMS.md) → [SOURCES.md](SOURCES.md) → [QA.md](QA.md) | 检查原文定位、数值条件、禁断推理与材料 self-check | 来源未读到的原件标 unknown，不将历史 QA 写成新运行 |

**裁决不是 Main 和 Quick 的二选一 winner**：`FINAL_REVIEW` 是唯一的默认解释主入口；`V2_QUICK_RECALL` 是不先透露解答的诊断练习；`REVIEW_CANDIDATES` 为历史观点索引；成熟 Router Review 和源文承担更深教学／事实核验。它们相互补足，但不在目录导航中称作同级“最终版本”。

## 2. 三个再进入场景的相对比较：为什么这样选？

### 场景一｜仅记得 KL≈0.205，忘了原因

**选择 Main：FINAL_REVIEW。** 其第 1–4 节不用额外拼接文件，就能从 R0 的 LM 与 Routing-KL 分离切入，逐项收窄“Index 不动／moving teacher／LR 或数据流／当前函数族目标约束”，再通过 `参数 → M_h → centered logits/prob → row KL → full-pool mean` 区分训练停滞与 error redistribution。

- **V2_QUICK_RECALL 的遗漏**：A 区首先要求读者自己提出假设，却**不先提供完整历史解释**；B 区虽有树，但重点是下一步 probe 的选择，没有 Main 对 R4 初期学习、后期函数变化和限制条件的连续展开。
- **REVIEW_CANDIDATES 的遗漏**：两个机制卡直接给出结论和原则，没有将 R0 的异常、每次判别如何改变后验判断串成单条可回放的路线。
- **Why not 选更长的 Router 全章？** 它是背景与完整故事的合适资料，但恢复 W04 这一个具体异常，Main 跨章节跳转更少。需要逐条历史细节时再查全章。

### 场景二｜新出现 Index 确实更新但 KL 仍平台，尚无 R0–R8 数字

**选择 Quick：V2_QUICK_RECALL A 区。** 这里的目标是**先思考后获知 C06 答案**：列出至少三种可能性（接线/有效更新、teacher 漂移、目标与训练流、表达/共享参数约束），选出每项最小判别性 probe，决定若观察到某种结果下一步做什么。作答后才看 B 区的诊断树。

- **FINAL_REVIEW 的遗漏**：第 2 节把历史判别操作与观察结果直接并列，第 3–4 节直接给出解释；适合作为答案解释，**不适合作无提示第一屏**。
- **REVIEW_CANDIDATES 的遗漏**：卡 A/B 先给出已发生的“参数不等于函数改善”与“评价域必须一致”，没有把未知故障的竞争假设、可分辨 probe、后续行动放在读者回答之前。
- **使用门槛**：这只是材料能支持这样的学习操作；**本轮没有实际测试学习者是否答对**，不能记录长期记忆保持成功。

### 场景三｜审核 R3/R4 matched、R6 8 vs 32、R8 rotating 的公平性

**选择 Source：冻结 C06 Findings + Playbook B/C**，W04 的 [CLAIMS](CLAIMS.md) 与 [SOURCES](SOURCES.md) 只作索引。至少需要检查：

1. R2 changing batch → R3 fixed32/10× **改了多个因素**，不能将二者差异归结为 LR；R3 vs **R4 formal** 是 source/fixed32 匹配的 10× vs 1× LR 比较，**R4-pre 不混进正式实验**。
2. R6 fixed8 的 KL≈0.1135 与 full32≈0.205 是**不同 measured objective**，若想比较同一目标，先对同一 pool 复评。
3. R8 每一步采用 rotating 8 的 optimizer 更新，当前 train 子组 KL 不等于 full32 的 evaluated KL；应匹配完整 pool、统计 window、dtype、预算单位（optimizer steps 与 pool passes），才能评估路径差异。
4. 旧 Findings 的 seed 与 generator seed 存在 `train_cfg.seed + 1` 代码解释线索，但**不能将当前源码推理升级成已读取 R3 原始 run config**；FP32 固定权重 replay 也不是 FP32 全程训练。

- **FINAL_REVIEW 的遗漏**：第 4 节给出公平对照原则和若干数字，但没有 R0–R8 的全部 run config hash、完整时间窗和 source identity，也不能单独核验历史 seed/precision。
- **V2_QUICK_RECALL 的遗漏**：问题 2–3 可检查读者有没有形成公平比较意识，却不是可复算的 metrics source，也没有提供原始日志全部分母与字段。
- **应查哪份原文**：[C06 Findings B2.5](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L153)、[R3/R4 审计](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L189)、[最终 R8/限制](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)、[Playbook 附录 B/C](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085)。即使有原文，这仍只是 **source-reported** 的数值；不能声称独立重算。

## 3. Evidence Status：本轮新证据只报告真实可见性

本轮只读查询了 `knowledge/local-codex-extraction` 的远端 HEAD `2aba84c2c802c9d7e1157d850196479438ae6f94`，直接读取三份被上轮 reviewer 指出的 W04 末窗原始文件：

- `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/metrics_last20k.jsonl`（R4）
- `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_0p1x_decay/metrics_last20k.jsonl`（R5）
- `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/metrics_last20k.jsonl`（R8）

三者返回同一 Git blob SHA `8b137891791fe96927ad78e64b0aad7bded08bdc`，对应**仅一个换行字节，0 条 JSON record**。因此本轮无法提供合法 `sample_count/global_step/window/mean/std` 或实际末窗验证结果。此前 [Stage G R2 Reviewer](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R2.md) 报告 exporter 使用 `step` 而原日志示例字段是 `global_step`，导致空导出；它已经提出只修三份导出并语义验收的补提合同。

用户告知“**本地已经修复**”，但截至上述**特定远端 HEAD 的本轮检查**，修复后的非空原始数据仍未独立可读。因此：

**`HISTORICAL_SOURCE_REPORTED / REMOTE_RAW_PENDING_REVIEW`**。

这既不是说原 C06 数字为假，也不是否认本地可能已修好；只是**W04 文档入口裁决**不依赖待核验的原始窗口数据。后续实际出现非空文件后，再由 local-extraction reviewer 读取 `global_step`、对应指标字段、样本数、窗口范围、mean/std 与历史报告逐项比对。本任务**不**修改该交接分支，不复制 W09 的数值 catalog。

### 2026-10-31 后续独立数值审查（追加状态，不回写历史判断）

上面的 `2aba84c2` 状态描述的是**当时**尚未修复的远端文件。之后 Codex 已推送非空 R4/R5/R8 日志，独立 reviewer 从远端完整 Git blob **重新解析了三组各 1,000 条 JSONL**，确认 20,000-step 末窗内每 20 step 一条，并核对 R4/R5/R8 的 KL 均值与总体标准差；R8 另复核 full-pool 200 条。结果已登记为 `W04_LAST20K_REMOTE_NUMERIC_ACCEPTED / R2_NEW_P0_CLOSED`，见 [Stage G Reviewer R3](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)。**这证明远端日志提取与统计可复算，不等于重跑训练、因果解释已证实或全量本地源日志逐字节比对完成。**

正式集成的**当前证据状态**为 `REMOTE_WINDOW_RECOMPUTED`；前述 `REMOTE_RAW_PENDING_REVIEW` 是**历史 W04 冻结审查时态**，不得再作为当前未解决的 P0。原文历史条目保留供追溯。

## 4. DO_NOT_DUPLICATE：关闭重复写作冲动

- **不新建第二篇 Router 研究综述**，不重写 R0–R8 历史叙事、不扩写两个机制卡成为新教材。
- **不合并 Main 与 Quick 为一篇**：答案先行的解释与题目先行的无提示恢复有不同使用时序。
- **不复制 Source/CLAIMS 到 Main**：历史 R3/R4/R5/R8 原始 metric/config/seed/precision 的专门证据管理继续由 local-extraction 和 W04 已有账本承担。
- **不改动** `FINAL_REVIEW.md`、`V2_QUICK_RECALL.md`、`REVIEW_CANDIDATES.md`、旧 `V2_QA`、`V2_COMPARISON`、`CLAIMS`、`SOURCES`、历史课程与其它 Work；本轮只新增本入口文件。
- **不把文档适配性 QA 当成 learner delayed retention**，不因平台结果仅约0.205就宣布 didx=16 为唯一瓶颈。

## 5. 裁决与交付状态

- **MAIN_SELECTED** = `FINAL_REVIEW.md`；默认解释入口唯一。
- **QUICK_SELECTED** = `V2_QUICK_RECALL.md`；面向无提示诊断与随后对答案。
- **FACT_COVERAGE_BOUND** = 冻结 Findings/Playbook 支持 W04 C06-A/B/B2.5 的历史报告；当前三份 remote raw last20k 均为空，原 run 数值独立重算 **PENDING**。
- **USER_ACCEPTANCE_PENDING** = 此处只是三项文档适配性对照、自验收并提交；由用户与下轮独立 cross-work reviewer 决定是否采用。

**此文件就是 W04 本轮唯一新增交付。完成后 STOP；不触碰 W90。**
