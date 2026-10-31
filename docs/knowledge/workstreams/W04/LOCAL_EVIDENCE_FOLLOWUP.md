# W04 · 历史对话/归档补查与本地 Codex 后续工作

> 2026-10-30 补查。本文不是新的训练结果，不改动任何 C06 原文、学习状态或源码。

## 先查 GPT 项目对话及上传的课程归档（已执行）

- 项目历史对话检索找到 **2026-10-09** 的 C06 研究方向决策：Tiny Shakespeare Dense 基线 → 单层 MSA；seq_len=128、block_size=16、top_k=2 的候选规模讨论。这只能说明用户参与了早期研究设计。
- 对 **2026-10-12–23** 的 B2/B2.5 实验（frozen Main、fixed32、LR、R0–R8、FP32 replay）的逐轮 GPT 原始对话未取到完整消息/可核对 ID；2026-10-20 仅找到课程讨论和摘要，不能伪造成具体用户原话/无提示掌握记录。
- 当前项目上传的 `02_PHASE_PACKETS_P2.zip`、`06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip` 主要是早期课程设计（后者嵌套 v1.5 skeleton），没有 2026-10 中旬的完整实验对话和原始 run logs。
- GitHub 的 `C06/findings.md`、`progress.md`、Router Playbook、Handoff 能支持已登记 **22 条 source-reported 主张**；不等于已经重算历史 run。个人学习转变的原话补全属 W08。
- 对 seed：`C06/findings` 的 `seed=2027` 可是 data_generator seed，Playbook/Progress 的 `seed=2026` 可是 train_cfg seed。当前 `engine.py` 规定 `data_generator.manual_seed(train_cfg.seed+1)`；这解释两种口径可能同时成立，**历史 R3 config/generator state 仍未直接读取**。

## 真正值得由本地 Codex 补提的缺口

历史 Handoff 声明原 `runs/`、checkpoint 并非 Git 备份，且 Playbook 提到 run manifest 未保存完整 dirty worktree patch。建议在原机器**只读**核对 R0–R8：

1. 实际存在路径与可读取 `config.json / run_manifest.json / metrics.jsonl`，源 commit/dirty patch 和 checkpoint 元信息。
2. R3/R4 matched fixed32 输入 hash、train_cfg seed vs data_generator seed、实验控制变量；R4-pre 不并入 formal。
3. R0/R2 changing-batch held-out KL 与 R3/R4/R8 fixed-pool KL，R5 0.1x 非安全停止记录；轻量重算末窗均值与历史文档并列，不隐匿不一致。
4. 完整梳理 `tracked / reported-local / observed-local / inaccessible`、`source-reported / recomputed-from-log` 的区别。
5. 本地仅导出**脱敏四文件**：`W04_LOCAL_ARTIFACT_INVENTORY.md`、`W04_LOCAL_EVIDENCE.csv`、`W04_R3_SEED_AND_FAIRNESS_AUDIT.md`、`W04_CODEX_HANDOFF.md`。不得上传 raw checkpoint、完整 metrics、原始用户会话。

## 任务安全边界和合并

这属于后续本地 Codex 的**独立只读证据提取**，不能启动 GPU 训练、改源码/训练数据、强制 Git 清理或 merge、向公共仓库上传原始 runs。详细、可直接投给 Codex 的执行任务书已经另外生成用户可下载的 `03_Codex_本地只读补提任务.md`。

W04 可在**文档一致性**维度自审 PASS，同时保持 `source_coverage=PARTIAL`、`user_acceptance=PENDING`。W90 只应在用户验收后取材，不应因为本地 evidence 待补而擅自升级任何结论。
