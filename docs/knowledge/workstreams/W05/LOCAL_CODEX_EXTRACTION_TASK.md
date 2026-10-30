# W05 · 本地 Codex 延后补查任务（只读，C06-C 阶段 1）

> 可与 W03、其它 worker 的本地 Codex 任务合并执行。**目前只确认原仓库文档把这些结果指向本地 runs，并不认为数据已经丢失。** 当前整理分支仅需记录来源可用性，不重新训练、不改变成果判定。

## 背景与目标

固定 source `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的 `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 附录 C 记载：`runs/c06_c_historical_paired_audit/` 存有对 layer1 step50k、83,616 active token 的 fixed-checkpoint 审计数据。但 run manifest 所记历史 base commit `b8164e5b25fd4f407e934bfb2068c6a141eeb887` 存在未保存完整 dirty patch。先检查**是否可读及是否与历史报告一致**，不要自造缺失的源码。

## 只读查找清单（按优先级）

1. `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json`
2. `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.csv` （只查行列数、hash；**不导出所有 token 行**）
3. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_summary.json`
4. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_table.csv`
5. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_membership.csv`
6. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.json`
7. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.csv`
8. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_casebook.md` （只看存在性/结构，不粘贴大量原文）
9. 上述产物的 `run_manifest.json`、`config.json`、生成脚本和当时的 `git status`/源码快照（若存有）。

## 执行规范

- 首先报告当前机器、仓库绝对路径、实际分支/commit，当前 worktree 是否 dirty；**绝不重置、清理、切换/覆盖原训练工作区**。
- 对每份文件标记 `observed/existing`、`missing`、`inaccessible`；记录相对路径、大小、SHA-256、可辨认的 config/model/step/dtype/hash。
- 对 summary JSON 只读读取字段名和 aggregate，核对 83,616 / 4 cohort counts 2,021/112/1,175/691 / 30+28 odd / 3,951 changed / source mean mass loss 4.24%。**字段不一致先核原始 schema，不强行补成一致。**
- 历史错误脚本第一次运行失败后重跑成功的事实独立标识；不得把未保存完整 patch 的 base commit 说成 byte-exact 重建。
- 不运行 GPU、不自动 pip install、不修改源码、checkpoint、日志，不把完整 token 数据、私密语料或大文件发往公开仓库。

## 小型交付

生成 `W05_S1_LOCAL_ARTIFACT_AUDIT.md`（存于**你获授权的本地私有工作位置**）：

| path | status | size/hash | comparable summary | discrepancies | reproduction limitation |
|---|---|---|---|---|---|

另附 `historical_code_patch=known/unknown/lost` 和 `material_access_scope`。只提交脱敏元数据到用户认可的共享位置，**不要自行合并任何知识分支**。此任务属于补全历史来源，不是 W05-S1 文档一致性验收的前置条件。
