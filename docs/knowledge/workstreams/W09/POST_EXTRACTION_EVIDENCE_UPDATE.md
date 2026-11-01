# W09｜2026-11-01 原机器证据回收后的状态更新

> **这是新增时点的补充文件，旧 SOURCES/QA/主阅读稿中“当时没读到 local run”的记录是历史事实，不静默抹掉。** W09 的主要贡献是教会读者判定来源等级，而不是重复 W04–W06 的实验机理。

## 1. 现在真正恢复了哪些证据？

| 数据类别 | 2026-10-30 W09 原始状态 | 2026-11-01 证据升级 | 保留的限制 |
|---|---|---|---|
| R0–R8 + R4-pre 共 10 组运行的 config/manifest/log | Git tree 与历史 Findings 提及，未读本地 run | Stage B1 本地实际读取并逐组统计，整理为 W04 资料；标记为 `RECOMPUTED_FROM_LOG` | 旧 dirty source patch 无完整快照；R3 checkpoint generator-state byte equality 未加载复验 |
| W04 R4/R5/R8 末 20k 日志 | 原 GitHub 交付为空行；需修复 | 三份远端可读 JSONL 每份 1000 条，R8 另有 200 个 full-pool 评估行；R3 reviewer 独立复算 | 可复算指标不是重跑训练，R5 缺 verified final checkpoint |
| W05 C06-C/D 原始 token/Oracle/morphology/switch | 主要为报告/路径 | Stage B2 对 S1/S2/S3 做了 21 项聚合/身份检查，无 mismatch；source hash、denominator 见私有来源报告 | 不证明历史 dirty worktree 或所有失败 stdout 可恢复 |
| W06 C07 时间序列/两层/群体结果 | 原报告称 28/28，未读取每个 JSON | Stage B3 实数 28/28 population 明细 + 相关 hash/汇总对照；schedule 独立核查 | 历史 SIGILL 失败 stdout 缺失；77 tests 的旧 stdout 本轮仍未找到、未重跑 |
| 本地 Codex 对话 | 此前仅有 Git diff 与零碎检索 | Stage F 恢复压缩会话，Stage G 审查并发布 **47 个 MSA 技术 session** 的安全 excerpt 与来源定位 | session 证据仍不能等于 learner 无提示长期掌握；5 个非 MSA cwd 假阳性已排除 |
| ChatGPT 网页学习对话 | 早期 W08 无完整导出 | 用户提交 6 个 JSON；W08 私有审查恢复 **594 会话、34 个 MSA 主会话、21 条已审关键事件** | 私人完整原文不进入 GitHub；R0–R8 同期网页问答仍未定位到 |

## 2. 不能发生的错误升级

- **最新的事实状态以实际报告为准**：[Stage G 总报告](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/README.md)；[W04 R2 P0 独立关闭 R3](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)；[W08 新 ChatGPT 取证](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w08-gpt-dialogs/docs/knowledge/workstreams/W08/STAGE_D_CHATGPT_EXPORT_REVIEW.md)。
- Stage G 的 `LOCAL_OBSERVED` 和远端 `RECOMPUTED_FROM_LOG` **不能自动变为** `REPRODUCED_RUN`。源代码 dirty patch 缺失、GPU nondeterminism、完整 data/optimizer/RNG 恢复均未用重跑证明。
- W05/W06 的实验因果解释仍归其原 Workstream，不因为读到日志就把相关性升级成唯一机制归因。
- 来源分母分别是 **10 run / 47 Codex session / 34 GPT-MSA conversation / 21 抽取学习事件**，不能加成一个“原始学习记录恢复率”。
- P1/P2 Gate 不重开；W09 文档读者不得继续把“未补本地日志”说成**今天**的现状，也不得修改旧 QA 的日期事实。

## 3. 现在应该更新哪个知识判断？

W09 最核心的四个可检验维度仍然成立：**文件存在、版本身份、指标可重新计算、训练是否可重新运行**是四件不同的事。

这次实际发生的就是：同一份历史实验，原本只能看报告；现在找回日志，核对了统计，但依旧不能据此断言同样的训练轨迹能再次跑出来。这个新反例更适合进入 W09 Review，而不是写成“全部补齐”。

## 4. 验收边界

`material_quality=PASS_WITH_SCOPE`、`source_coverage=PARTIAL`（不可恢复的 dirty patch/失败 stdout 和未定位的 GPT 实验会话仍有缺口）、`last20k_remote_numeric=ACCEPTED`、`R2_NEW_P0=CLOSED`、`user_acceptance=PENDING`、`W90=NO_AUTO_MERGE`。

此文件只补更新后的证据等级和跨来源分工，不复制私人 transcript/raw checkpoint，也不重算本地 GPU。
