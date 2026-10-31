# ChatGPT Reviewer · Stage G 第二轮审查（4704c6f，2026-10-31）

**审查结论：REMOTE_DELIVERY_ACCEPTED / W05_W06_SPOT_CHECK_PASS / W04_RAW_WINDOW_BLOCKED。**

审查基线：`4704c6f84e09f89a1758105bb76905ec9cdeb31b`。本轮直接通过 GitHub 读取**远端 Git tree/blob、原始 JSON/JSONL、构建脚本和数值报告**，不只接受 Codex 的 `PASS_REMOTE` 文字描述。第一次审查见 [REVIEWER_FINDINGS_STAGE_G.md](REVIEWER_FINDINGS_STAGE_G.md)。

## A. 之前缺失的 168 个 run 文件：已修复（关闭旧 P0）

- 中间提交 `04a1670c3df29b6a6e1f0e0e652bda85755649d3` 在 Git 中增加全部 **168** 个 `review_handoff/runs/` 下的 blobs。
- 本轮对 `4704c6f` **recursive Git tree** 实际点数：W04 **47**、W05 **52**、W06 **69**，共 **168**；不计 tree 目录。总大小约 **3,924,570 bytes**。
- `00_INDEPENDENT_QA.md` 已更改为 `PASS_REMOTE`，报告 **294** 个需从 Git 读取的 source publication paths、**15** 个 claim evidence paths、47 session sources/126 chunks。此类「可达性」门禁已经达到；它**不代表文件内容正确**。
- 远端 `runs/W05/...oracle_selection.json`、`runs/W06/...population_interaction_summary.json` 与各 batch JSON 均已直接可读。

## B. 新 P0：W04 三份关键 KL 末窗导出是空文件

**远端原始事实**：三个被 [claim matrix](00_CLAIM_EVIDENCE_MATRIX.csv) 引用的 `metrics_last20k.jsonl` 文件**每份仅 1 byte（仅包含 `\n`），没有一条真实 JSONL record**：

1. `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/metrics_last20k.jsonl` （R4）
2. `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_0p1x_decay/metrics_last20k.jsonl` （R5）
3. `runs/W04/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/metrics_last20k.jsonl` （R8）

**直接定位根因**：

- [`_planning/build_stage_g.py`](_planning/build_stage_g.py) 的 `copy_runs()` 从源 metrics 的每行提取 `record.get("step", -1)` 判断是否在末 20k；未匹配的行一律跳过。
- 本轮从远端 `runs/W04/c06_b25_frozen_main_lr_sweep/smoke_1x/metrics.jsonl` 实读到日志使用的是 **`global_step` 顶层字段**，且 train KL 位于 **`extras.routing_kl`**，并无顶层 `step` 字段。
- 因而该 extractor 键名用错，可以解释全部三份导出为什么是单独的换行符。对 R4/R5/R8 的具体原日志仍需由 Codex 在本机核实其字段后修正；**不得仅靠其他 run 的 schema 断言实际字段已确认**。
- `_planning/qa_stage_g.py` 的 `PASS_REMOTE` 检查 Git blob 可达和文件/JSON 解码，却没有检查上述 JSONL 的**非空 record 数、时间窗边界、聚合重算值**；1-byte 文件合法存在，因此“PASS_REMOTE”没有发现错误。

**影响**：Stage B1 的私有报告 `W04_LOCAL_EVIDENCE.csv` 虽声称 R4 train KL `0.2047992634`（1000 点）、R5 `0.2047722404`（1000 点）、R8 full-pool KL `0.2047953264`（200 点），但当前上传的三个所称原始末窗**不能支持 reviewer 独立复算**。**不等于这些历史数值判假，只是其证据交付仍不足。**

### 对本地 Codex 的精确修复要求（仅 W04，不重做 A–F）

1. 先分别读取原本机 R4/R5/R8 的原始 `metrics.jsonl` 数行，确认 `global_step`、`extras.routing_kl`、R8 full-pool 字段的真实结构与日志 cadence。
2. 修正 `_planning/build_stage_g.py` 中的 W04 `copy_runs()` 专项导出逻辑：**以实际 `global_step` 切窗口**，保留完整原 JSONL 行，不改变字段或数字；保留 source alias、原源 hash、精确 window 起止与记录筛选政策。
3. 仅重新生成并替换上面**三份** `metrics_last20k.jsonl`；**不要重运行整套构建器**导致 47 sessions/126 chunks 重生成、冻结活跃源变化或其他历史内容改变。
4. 对三份新输出验证：文件非空且每条均可 `json.loads`；有 `global_step` 且在合法窗口；`extras` 下指定的 train/full-pool 指标真实存在。对 R4/R5/R8 按**真实记录和本地既有指标定义**重新计算样本数、均值和总体 std；与私有 `W04_LOCAL_EVIDENCE.csv` 对照，发现差异则说明分母/边界/字段原因，不人为调出预期数值。
5. 将这三个导出文件纳入 `_planning/qa_stage_g.py` 的**语义门禁**：不仅有 Git blob，还需有可解析的非零数据行、合法 step 窗口、预期指标字段及已核对的 row count/mean；分别测 `INDEX` 与 `REMOTE` 可达性。QA 输出记录本轮的真实行数、训练 KL 行数、full-pool 行数、平均值及与报告偏差。
6. 提交**仅**修复的 3 个 W04 JSONL、构建/QA 逻辑及必要的 `00_INDEPENDENT_QA.md` 和 `PROGRESS.md`；普通 push，同一分支，禁止 force。新文件现为 tracked，正常精确 `git add` 即可。不要触碰原训练源码、历史 `runs/` 工件、其他 WID 或任何 checkpoint。

**Stage G 数值原文验收门**：我在 GitHub 直接读取这三份完整窗口后，能独立重算声称的 R4/R5/R8 样本数、均值与标准差，才将 W04 原始数值交付视为通过。

## C. W05 数值：部分原始聚合结构独立抽查通过

直接读取 GitHub 原文件：

- `runs/W05/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json`：`row_count=83616`，`top1_changed_count=3951`。
- 同文件四个 outcome category counts `44804+1175+691+36946=83616`，分母闭合。
- `runs/W05/.../layer1_step50000_oracle_selection.json`：`token_count=83616`、`group_row_count=167232`（Hkv=2）；Router / Oracle mean coverage 分别为 `0.9576308131217957` 和 `0.9623513221740723`；和 claim matrix 中数值一致。
- 上述结论是**核对已上传原始聚合 JSON 的数值与内部约束**，不是从未上传的全部 83,616 token 行级 CSV 独立复现该均值。故 W05 为 `AGGREGATE_CHECK_PASS / FULL_ROW_RECOMPUTE_NOT_DONE`，不把 coverage 解释为 NTP-loss 严格上界。

## D. W06 28/28 batch JSON：全部批次独立复算摘要均值通过

从 GitHub 逐个读取 **7 checkpoints × 4 batches=28** 份 `runs/W06/c07_population_interaction/<checkpoint>/batch_<0..3>.json`，按每 checkpoint 4 批取算术均值，核对 `runs/W06/c07_prepared/population_interaction_summary.json` 中对应 3 项：

- `loss_ff.mean`
- `loss_ss.mean`
- `loss_interaction.mean`

**7/7 checkpoint 的三项 mean 与 summary 的绝对差均为 0**（共 21 项均值核对通过），每组 `active_tokens = 4×768=3072`。部分可直接查的实例：

| Checkpoint | FF mean | SS mean | Interaction mean |
|---|---:|---:|---:|
| anchor_20000 | 1.3942317068576813 | 1.407023310661316 | 0.00010657310485839844 |
| fs_switch | 1.3990953862667084 | 1.4078963100910187 | -0.00008502602577209473 |
| fs_to_ss_final | 1.3950107097625732 | 1.399822473526001 | -0.001164078712463379 |
| sf_switch | 1.399797111749649 | 1.4135859310626984 | -0.0007555782794952393 |
| sf_to_ss_20100 | 1.3999183177947998 | 1.4075098633766174 | -0.000631183385848999 |
| sync_ss_20100 | 1.399875819683075 | 1.4085041880607605 | -0.00004267692565917969 |
| sync_ss_20200 | 1.3951773643493652 | 1.399743378162384 | 0.0000362396240234375 |

另外 `schedule_analysis.json` 原始记录表明：`SF→SS` 在 20010 切换、对 20100；`FS→SS` 在 20100 改变、须对 20200。因此先前 W06 不同 horizon 不混算的限制正确。上述复核**仅验证聚合一致性**，不是 GPU 重跑，也不能证明 missing SIGILL direct failure log 或 Gate 77-test stdout 已恢复。

## E. W01/W03 学习归属的独立审查

前轮已从真实 user→assistant→tool JSONL 核实 W03 的 C04 gather 和 KL 数值稳定性追问、用户明确要求 Codex 负责 F 实现；本轮没有新相反证据。仍需保留 learner-led A–E / Codex F、混合代码作者、历史测试结果≠当前测试、即时理解≠长期记忆的边界。

## F. 后续执行顺序与状态

- **旧 P0（168 runs 未入 Git）：CLOSED**。
- **新 P0（W04 三份 empty last20k 原文）：OPEN**。只修这个，恢复后再完成 W04 实际数值复算。
- **W05 聚合核对：PASS WITH SCOPE**，但行级全量重算未做。
- **W06 7×4 population 原始记录→摘要独立核对：PASS**；历史实验重复运行和缺失日志不在本次验收内。
- **Stage D ChatGPT 网页会话导出：仍 BLOCKED_INPUT_NOT_PROVIDED**，不强迫本轮补。
- **W02/W07/W08/W09 的主张级 deep review 与课程知识整合：尚未完成**。不应因为 Stage G 交付可达就视 W01–W09 整体课程已验收。
- **不得自动启动 W90 或合并其他 workstream。**

本审查报告可以直接交给本地 Codex 作为小范围修复任务。修复后上报 commit SHA，并由 ChatGPT Reviewer 读取新的三个 JSONL 与 QA，再决定 W04 是否通过。
