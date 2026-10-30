# P2 实验产物可访问性审计（GitHub 远端）

> 来源：`docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`（`learn/phase3` 继承历史），2026-10-30 基于独立整理分支 Git Tree 核对。**“GitHub 未跟踪”只表示当前远端仓库查不到，不等于本地实际不存在或内容无效。** 该列表不要求将 `runs/` 原始资料全部上传公开仓库。

## 核心结果

- Playbook 中共有 **69** 个 Markdown 链接：**33** 个指向当前 Git Tree 中实际存在的仓库文件/图片/脚本，**32** 个是 Git Tree 未跟踪的 `runs/` 路径，**4** 个是外部公开参考链接。
- [既有 Router 阅读版](../learning/MSA_ROUTER_REVIEW_GUIDE.md) 的 **5** 个链接均可在当前仓库解析；这是一份已经存在的成熟 Review，不能再创造同用途的重复正文。
- C06/C07 的结构性源码/审计脚本在 GitHub 中可查，**但模型 checkpoint、run_manifest、CSV/JSON 和主要 GPU 原始轨迹不在当前 Git Tree**。
- 附录还明确说明：历史 run manifest 记录 base commit `b8164e5b25fd4f407e934bfb2068c6a141eeb887`，但运行时存在**未提交且未保存完整 patch 的修改**。即使找到了目录和配置，也不能宣称仅靠该 commit 可以 byte-exact 重建历史执行代码。
- C07 Findings 另记录 P2 closure 的本地 commit `2371cda` 当时**未 push**；这是一条历史保存风险，不能凭现在的远端分支推断它已同步。

## Playbook 中的 32 项远端未跟踪引用

以下保留原路径，作为未来 Codex **本地只读**检查的清单；目录链接、JSON/CSV 文件都按“引用项”计数，并非唯一 run 数。

### Router fitting R0–R8 (8)

- `runs/c06_b2_msa_layer1_full_until_stopped/`
- `runs/c06_b25_frozen_main_lr_sweep/smoke_1x/`
- `runs/c06_b25_frozen_main_lr_sweep/index_lr_1x/`
- `runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_10x/`
- `runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x/`
- `runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/`
- `runs/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/`
- `runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/fixed_batch_function_audit.json`

### C06 token cohort / flips / oracle / policy (19)

- `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_summary.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_table.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_membership.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_casebook.md`
- `runs/c06_c_historical_paired_audit/layer1_step50000_oracle_selection.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_oracle_selection_by_token.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_oracle_mismatch_replay.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_oracle_mismatch_replay.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_attention_block_morphology.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_attention_block_morphology_by_group_row.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_attention_block_morphology.png`
- `runs/c06_c_historical_paired_audit/layer1_step50000_attention_recency_ranking.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_attention_recency_ranking_by_group_row.csv`
- `runs/c06_c_historical_paired_audit/layer1_step50000_forced_local_counterfactual.json`
- `runs/c06_c_historical_paired_audit/layer1_step50000_forced_local_counterfactual_progression.json`

### C06 real switch & support trajectory (3)

- `runs/c06_d_review_stage100/full_checkpoint_audit.json`
- `runs/c06_d_review_stage100/sparse_checkpoint_audit.json`
- `runs/c06_d_review_trajectory5/support_trajectory.json`

### C07 schedule / SIGILL (2)

- `runs/c07_prepared/schedule_analysis.json`
- `runs/c07_sigill_repro.7LDgyT/batch_0.json`


## 下一步核验（Codex 本地环境可用时，不需修改原始实验）

1. 从实际存放历史 runs 的机器读取 repo 分支、`git status`、是否有本地 `2371cda`、历史运行时完整工作树 patch/源码快照；**先只读**，不可清理/重写未提交文件。
2. 将上表每个路径核对 `exists / missing / inaccessible / unknown`、大小、最后修改时间、manifest/source hash、历史代码版本；每份关键 JSON/CSV 做解析/行数/对应脚本检查。
3. 关键 Gate 只需要摘要证据（参数+hash+测量口径+图表/数值）；完整 checkpoint 和明细 token 数据优先保留在**受控本地/私有备份**，只上传允许公开的验证结果或不含敏感数据的 hash。
4. 如果源码 dirty patch 已丢失，即便原始 runs 存在，也应标记 **partial reproducibility**。不得重新发明历史 patch 或将过去的运行结果标为独立复现通过。
5. GPU 真实重跑属于另一个有授权的实验任务，不能自动触发；本次知识整理只生成可追溯的可访问性清单。

**证据分级**：当前 C06/C07 Wiki 内容应标 `source-reported`（仓库留档报告过该数据），不可标 `reproduced`（本次重新执行/实际核验 raw artifacts）。远端无 `runs/` 不自动否定当时 Gate，但意味着独立复现受限。
