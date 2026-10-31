# 下一步交付：将完整的「可审查脱敏证据」提交到本分支

> 任务状态：待本地 Codex 执行。本文件是用户在 Stage F 完成后追加的明确交付要求：**GitHub 不能只有 PROGRESS.md 的统计描述；需要把允许公开的、足够详细的证据整理结果推到这里，供 ChatGPT 经 GitHub 逐项审查。** 不需要重新进行 Stage 0–F 的全盘扫描。
>
> 分支：`knowledge/local-codex-extraction`。写入：`docs/knowledge/local_extraction/review_handoff/`（及必要的 `PROGRESS.md` 交接状态）。其余边界遵守本分支 `AGENTS.md`、`PUBLICATION_RULES.md`。

## 本次要做什么

从 Stage 0–F 已生成的**仓库外私有输出目录**读取经验证的报告、聚合表、source catalog 与 session 技术事件索引，在**保持关键技术内容、真实出处和限制条件**的前提下制作可提交 GitHub 的脱敏审查版，再直接提交并安全 push 到本分支。不要把工作量再次放在扫描/解码/重训上。

**核心验收：远端 reviewer 不登录本机、不看原始私人 session/checkpoint，也能实质审查下列事情：某主张来自哪个原始证据类别、哪一次 run / session 或代码变更；读到了什么、推导/统计方式是什么；原报告与本地结果是否一致；用户和 Codex 各自做了什么；未知项是什么。**

仅说「53 个压缩会话已恢复」「21 项聚合检查通过」「learner 完成 C04 A–E」不合格；须给出对应的**证据行、技术摘要、定位标识与论证/审查边界**。

## 建议交付文件（可按可用数据合并，但内容不能缩水成进度统计）

放在 `docs/knowledge/local_extraction/review_handoff/`：

1. `README.md`：交接目录入口、覆盖范围、各数据集分母、每份文档的作用、stage 与本地私人报告的对应关系。
2. `W09_SOURCE_CATALOG.csv`：尽量保留全部 1577 条已登记来源的**非敏感索引行**，具有稳定匿名 source ID、workstream、source_kind、logical artifact alias、观察/核验等级、source/run/session 关联、是否有下游消费者。对于无法安全分享的字段，保留相同 source ID 和 `PRIVATE_NOT_EXPORTED`，不直接删除整行、也不暴露私人绝对路径。若单表太长可拆分，维护总行数和 ID 唯一性。
3. `W04_EXPERIMENT_AUDIT.md` / `W04_RECONCILIATION.csv`：R0–R8、R4-pre、R5 运行身份、R3 seed 与公平对照、KL 末窗重算、各口径限制；每个数字注明 source / recomputation / aggregation / denominator / precision / horizon。
4. `W05_FUNCTION_AUDIT.md` / `W05_RECONCILIATION.csv`：C06-C/D 的 token/cohort/odd-flip、Oracle、forced-local、stage100 vs trajectory5；保留重要公式与数据语义，明确 token/group 分母。
5. `W06_C07_GATE_AUDIT.md` / `W06_RECONCILIATION.csv`：dual-FF、FF/SF/FS/SS、switch/schedule、population 7×4、FP32/BF16、SIGILL 与 Gate 历史 stdout 限制；不同 step/horizon 必须分开。
6. `W01_P1_LEARNER_EVIDENCE.md`：P1 C01–C05 的机制/代码错误→修正、代码归属、Profiler 会话与授权边界；可检索的同项目 session alias、时间范围、user/tool ordinal / Git SHA、独立还是提示后操作、证据等级。不必泄露完整个人原话。
7. `W03_P2_LEARNER_EVIDENCE.md`：P2 C04/C05 的 KL、detach、FULL/SPARSE、exact-resume，用户 vs Codex 修改归属、历史 pytest stdout/exit status 与一次失败后修复链；区分测试**历史运行**与本次未重跑。
8. `W08_SESSION_EVIDENCE.md`：52 个 MSA 项目会话的稳定匿名索引、每阶段可用覆盖、跨阶段高价值学习事件（包括 W02 选择算法与 W07 尚缺 S08/S09 证据）。不同事项复用 source ID，不重复填造成虚假覆盖。
9. `00_CROSS_CHECK_QA.md`：总分母、每项 5+ 条关键事件/指标抽样核对、跨工作流去重、哈希比对与不一致清单、全部剩余缺口及每项 `DOCUMENT_REPORTED/OBSERVED_LOCAL/HASH_VERIFIED/RECOMPUTED_FROM_LOG/SESSION_VERBATIM/UNKNOWN` 的定义。

**交付粒度：**不是把本地原报告逐字复制，也不是写短摘要。采用「可审查的完整技术整理稿」：每个核心主张都有至少一处已脱敏定位和支持程度；必要时附简短计算过程、原始字段结构或代表性微型技术片段。无法获得脱敏证据支撑的主张须保持 `REPORTED_ONLY` / `UNVERIFIABLE_WITH_EXPORTED_DATA`。

## 例子：一条合格的 learner 事件

| event_id | source_id | chapter | source_locator | actor | observation | intervention / next change | evidence ceiling |
|---|---|---|---|---|---|---|---|
| P2-C05-EXAMPLE（仅说明格式，不是实际证据） | Sxxxxx | P2-C05 | opaque_session_alias + timestamp + user/tool ordinal + commit SHA（若确有） | learner / Codex 分开 | 具体的 mode/step 判断或一个最小实现问题 | 哪处解释、patch、测试导致变化 | 当场行为 / historical tool output / 仍未知独立保持 |

绝不把示例填进实际证据中；不能把 Codex 给出的正确答案写成 learner 自己的推理。

## 数据最小化与隐私/安全硬要求

- **禁止**提交原始或完整 Codex `.jsonl/.jsonl.zst`、ChatGPT 导出、私密会话全文、身份信息、口令/token、机器绝对路径、checkpoint/权重、私人数据集、trace 原件、完整训练 stdout、token 行级全量数据。
- reviewer 可定位性通过稳定 source ID、时间范围、ordinal、技术性短转述、非敏感 Git SHA、原始运行**逻辑别名**和私有报告文件名实现；不是公开整个私有路径或会话全文。
- 若技术摘要确需局部原文，仅保留没有私人内容、与 MSA 机制直接相关的**最短片段**；不能安全脱敏则保持 `PRIVATE_NOT_EXPORTED` 与 source ID，不猜写。
- 不执行 GPU、pytest、训练、`torch.load(weights_only=False)`、新实验，也不修改原工件。
- 不碰 `src/`、`tests/`、`CURRENT_STATE.md`、`runs/` 或其它 WID 分支。不得合并到学习主线、W90、force push。
- 提交前检查 `git diff --name-only`、秘密信息/绝对路径/大段会话泄露，确认写入仅为 `docs/knowledge/local_extraction/review_handoff/` 和必要的 `PROGRESS.md`。危险字段屏蔽，不因为「希望全部推送」就放开原始数据限制。

## 执行与停止条件

1. 核实分支、stage F 对应的私有输出根与进度来源。
2. 从已有私有报告**制作而非复跑**上述审查版文件；保留完整有用的技术结论及其来源界限。
3. 运行仅面向这些 Markdown/CSV 的结构/链接/分母/抽样一致性检查（不运行代码库测试）。
4. `git add` 仅上述允许路径；commit 并安全 `git push origin knowledge/local-codex-extraction`，不 force。
5. 报告 GitHub 最终 commit SHA、可直接打开的 `review_handoff/README.md`、文件列表、覆盖度、因保密而未导出的字段、需要 reviewer 人工判断的分歧。标 `AWAIT_CHATGPT_REVIEW`，**STOP**。

本任务目标是**真正让 ChatGPT 能审查**, 不只是让本地 Codex 自评 DONE。