# 来源冲突与限制

Stage A 当时仅核验文件身份与重点 hash；Stage F 已解决压缩 session 可读性。额外 archive 未提供、dirty patch 无法由 manifest 推断，仍是明确限制。若指标重算、Git 与 session 归属不一致，继续并列来源，不覆盖历史原文。

## Stage B1 / W04

- R8 附录报告的 config SHA `4dd44c…` 对应 tracked source config；run 目录实际 `config.json` SHA 为 `6e2c77…`。两份 JSON 的语义差异仅是 run snapshot 显式加入 `resume_from: null`，另有末尾换行差异。后续字段必须分别命名 `source_config_sha` 与 `run_snapshot_config_sha`。
- R3 generator-state 与 seed-2027 重建 state 逐 byte 相等属于历史文档报告；本轮安全合同禁止加载 checkpoint，因此没有独立复验。
- R2/R3/R4-pre/R4/R6 的最后 JSONL cadence step 早于文档安全停止 endpoint；两者不是冲突，而是 logging cadence 与 final checkpoint/console 的不同观测层。本轮不从 checkpoint 内容补造 endpoint。
- R5 JSONL 到 291740、最后定期 checkpoint 为 290000，且没有 final checkpoint；退出原因仍不可观察。

## Stage B2 / W05

- S3 `preliminary` 与 `formal` 是同一 trajectory 数据的不同分析格式，不能作为两次独立训练或两个 seed 计数。
- C/D 的 58 个 odd flips 与额外 `8 + 8` controls 使用不同分母；replay 的 74 行不能直接作为 odd-flip 比率的分母。
- 四条 C06-D manifest 报告 source commit，但没有历史 worktree dirty-state 字段；commit identity 不能恢复未提交 patch。
- 已记录删除的 SIGSEGV 不完整 CSV 本轮没有恢复，当前聚合只使用实存且已登记的 raw artifacts。

## Stage B3 / W06

- `stage100_summary.json` 是较早时间性快照，其中 FS 为 `not_started`；实存 FS run、sequential continuation 与 schedule artifacts 证明后续已完成。保留两者时间语义，不把旧 snapshot 当最终状态。
- SF→SS 的合法比较 horizon 是 20100；FS→SS 因 20100 endpoint fallback，合法比较 horizon 是 20200。两者不得放在同一个 20100/20200 数值列直接排序。
- `a72ef44…` 训练引擎周期 token-stream eval 位于 autocast 外；当时 standalone evaluator 也没有 BF16 autocast。后续修正后的 standalone BF16 数字属于另一 code path，不能和训练内 FP32 混排。
- “step20200 periodic/final model tensors exact”本轮未加载 checkpoint，保持 `DOCUMENT_REPORTED`；文件 hash 本身不能证明内部 model tensors 相等。
- 原 SIGILL direct stdout/return-code log 和 Gate 77-test stdout/CI log 未在 W09 catalog 找到。成功 SIGILL 重放 JSON 与 tracked Gate progress 不能替代缺失原始日志。

## Stage C1 / W01

- Git author metadata 只证明 commit metadata，不证明某个 hunk 由 learner 亲写；只有明确标注的 Codex edit/refinement 与完整 restore 可以做较强 attribution。
- 7–8 月的 8 个同期 P1 session 已恢复。它们证明多项 learner 实现和授权边界；同时也修正了早先把 C02 broad restore 简化成“完全未授权”的表述：session 中存在更早的明确局部授权，故必须按 hunk/时间分层。
- profiler trace 可解析不等于本轮复跑 profiler，也不能单独证明 learner 当时的独立解释能力。

## Stage C2 / W03

- C04 A–E / F 与 C05 learner/Codex 分工已有同期 session user/tool locators，可升级为 `SESSION_VERBATIM + GIT_DIFF`。
- C04/C05 的多组 focused/full pytest 输出已恢复；其中 quiet mode 常显示 dots 而非文字 `N passed`。保留真实输出形式、命令选择与 exit code，不把 dots 改写成不存在的 stdout 文本。
- C05 session 同时记录一次 full-suite exit 1 和随后 isolated/full-suite exit 0；失败不能被后续成功静默覆盖。
- 最终 checkpoint mode 由 `global_step + warmup_steps` 派生；旧 v1.5 “保存 mode”的说法只作为任务背景。本轮未在可达 Git/object/path 中找到对应旧课程包，不能重建改方案的原始解释。

## Stage C3 / W08

- 可读 session 明显偏向 10 月。助手解释、keyword hit 与 compaction summary 不自动等于 learner 自发陈述或延迟记忆。
- Phase 3 转换会话只证明 learner 要求切换阶段并清理环境；S08 的技术完成度来自 Git/docs，不是同一条 session 的 verbatim evidence。
- S01–S07 没有新增可定位学习事件，S09/GPU-C01 没有实测产物，只能写“本轮授权 roots 未找到”，不能写“从未发生”。

## Stage D / ChatGPT

- 用户未提供 ChatGPT JSON/ZIP 或明确授权路径。本轮未扫描其他私人目录；本地 Codex sessions 没有被重标为 ChatGPT conversation。
- 因输入未提供，conversation 数、message 数、archived flag 与 52 条候选事件映射均保持未知。

## 全局限制

- 统一索引去重的是已观察 source alias；同一逻辑实验若保留多个真实文件，仍分别作为 file observation。81 条多 consumer 记录通过单行 consumer 列复用，没有复制 source observation。
- 原 53 个压缩 session 已全部解码；两个 source 各有一行 NUL-only padding，原文件未修改，排除 padding 后其余记录有效。
- “未找到”只限定于登记的六类 roots 与本次时间点；额外 archive、私人导出或历史未提交 patch 可能存在于未授权/未提供位置。
- 本轮没有训练、GPU、pytest 或 checkpoint load，任何 performance、pass count 或内部 tensor equality 结论都保留其真实来源等级。
