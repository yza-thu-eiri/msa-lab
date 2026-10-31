# MSA 本地证据提取：最终总览

## 最终状态

- Stage 0：`DONE`
- Stage A、B1–B3、C1–C3、E：`DONE_WITH_GAPS`
- Stage F compressed-session recovery：`DONE_WITH_GAPS`
- Stage D：`BLOCKED_INPUT_NOT_PROVIDED`（输入检查已完成；未提供 ChatGPT 导出或授权路径）
- 最终边界：`STOP / AWAIT_USER_REVIEW`。本轮不进入 W90、不合并、不宣称 knowledge acceptance。

## 实际检查范围

检查了 `TASK_REPO_RUNS`、`TASK_REPO_EVIDENCE`、`TASK_REPO_GIT`、`DETACHED_MSA_WORKTREE`、`CODEX_SESSIONS`、`CODEX_ARCHIVED_SESSIONS`。未提供额外 runs archive，也未对其他私人目录做 filesystem-wide 搜索。

Stage A 对两个 artifact roots 建立了单一 W09 catalog：1501 个唯一文件观察，合计 3,785,570,472 bytes，全部完成 SHA256。61 个 session source 中原有 8 个可读 JSONL；Stage F 使用系统 `libzstd` 在内存中恢复其余 53 个。最终 52 个为项目 session、9 个为非项目 session。统一索引仍为 1577 条，`source_id` 与 `actual_alias` 均 1577/1577 唯一。

## 分工作流结论

### W09

- 1501/1501 artifact files 完成 bytes SHA256；checkpoint 只做 hash/stat，未反序列化。
- 61/61 session sources 均可读：8 原生 JSONL + 53 内存解码；52 项目匹配、9 非项目。
- 重点历史 hash 初检 11/11 一致；Stage E 再独立核验 12/12 个跨 run SHA，一致。

### W04 / C06-B R0–R8

- 实际读取 R0–R8 与 R4-pre 共 10 组 config、manifest、metrics；R4/R5/R8 末窗指标由日志重算。
- R8 普通 train KL 与 full-pool 指标保持不同分母；R4-pre 未冒充 formal R4。
- R3 data seed 可由源码与 config 推得 2027，但 checkpoint generator-state byte equality 未加载复验。
- R8 tracked source config 与 run snapshot config SHA 不同，差异已分栏记录。

### W05 / C06-C/D

- S1/S2/S3 的 token、cohort、oracle、policy 与 trajectory 聚合共 21 项检查均匹配或由 raw 重算。
- preliminary/formal 是同一 trajectory 的两种分析格式，不是两次训练。
- stage100 FULL/SPARSE 与 trajectory5 的身份边界已分开；历史 dirty state 无法从 manifest 恢复。

### W06 / C07 Gate

- 6/6 checkpoint 文件 SHA 与 manifest 匹配；28/28 population JSON 实存且聚合分母闭合。
- SF→SS 与 FS→SS 的合法 horizon 分别为 20100 与 20200；训练内 FP32 eval 与后续 standalone BF16 分开记录。
- 原 SIGILL direct log 与 Gate pytest stdout/CI log 未找到；成功重放与 progress 文档没有被当作替代原始日志。

### W01 / Phase 1

- Git 证明 C02 broad Codex-labelled patch 被精确恢复；同期 session 同时证明更早的若干局部 Codex edits 获 learner 明确授权，因此最终归属为 mixed，而非“所有 Codex edits 均未授权”。
- 3 份 retained profiler trace 均可解析，但只证明文件存在，不等于本轮 GPU 重跑。
- 8 个同期 P1 session 全部恢复，直接支持 learner 在 C01、C02 A–E、C03 B–E 与 C05 profiler 中的参与；未连接到具体 session/tool patch 的行仍保持 `UNKNOWN`。

### W03 / C04–C05

- Git 直接支持 teacher GQA probability mean、两个不同 ownership 的 detach 边界、KL reduction 与 derived mode 合同。
- learner/Codex 的 A–F 和 control-flow 分工来自 tracked progress，证据等级为 `DOCUMENT_REPORTED`；没有伪装成同期逐字会话。
- checkpoint 不保存 mode；恢复后从 `global_step + warmup_steps` 派生。C04/C05 历史 pytest tool outputs 已从 session 恢复，包括 C05 中间失败、exact-resume 3-case 与后续 full-suite 40-dot exit-0。

### W08 / 本地 Codex 与 ChatGPT

- 52 个项目 session 可读；除原 4 条 10 月事件链外，已恢复 P1、W02 C01–C03 与 W03 C04/C05 的同期 user/tool locators。
- S08 仍只有 Git/planning/docs 层证据；没有相匹配的技术练习 session。
- 本轮 roots 未找到 S09/GPU-C01 实测产物。
- ChatGPT 导出状态为 `BLOCKED_INPUT_NOT_PROVIDED`；没有创建虚假 conversation metadata 或从课程文档反推 transcript。

## 统一索引、证据等级与去重

- 统一索引：1577 条唯一 source observation；1501 `HASH_VERIFIED`、52 `SESSION_VERBATIM`、9 `SESSION_DECODED_NOT_PROJECT_MATCHED`、15 `GIT_DIFF`。
- 跨工作流复用：81 条 source observation 的 `consumers` 含多个 consumer；其中 5 条 profiler source 同时具有 W01/W09 owner。复用通过单行多 consumer 表达，没有复制 source ID 或 alias。
- 专项重算结果保存在 W04/W05/W06 报告中，以 `RECOMPUTED_FROM_LOG` 等口径说明；统一索引的 evidence level 保留源文件/会话/Git observation 本身的取得方式。
- “资料中写过”“本机读到”“本机算过”“本轮复跑训练”严格区分；最后一项始终为 `NO`。

## QA 与安全边界

- 每个 workstream 至少检查 5 个高价值条目（不足 5 全查）；W04 10 行、W05 21 项、W06 35 行、W01 6 项、W03 6 项、W08 6 项均有专项 QA。
- Stage E 额外跨 run SHA 抽查 12/12 一致。
- 私有输出目录模式 `0700`，其中全部文件模式 `0600`。
- 训练、GPU、pytest、checkpoint load：`0 / 0 / 0 / 0`。
- 原始 source 上传、原始会话提交、源码/测试/runs 修改：`0 / 0 / 0`。

## 仍然存在的缺口

压缩 session 缺口已解决。仍缺历史 dirty patches 的完整 worktree snapshot、SIGILL direct log、Gate 77-test stdout/CI log、旧课程 v1.5 包、额外 run archive 与 ChatGPT 导出。部分历史 stdout 已从 session tool output 恢复，但不能据此补造未出现的命令结果。
