# 本地证据提取：阶段进度真源

> 创建于 2026-10-31；本文件现记录原机器上的真实阶段执行。只允许填写可公开的进度、来源别名与统计，不写私人绝对路径、raw 会话、checkpoint 内容或 token-level 数据。

## 当前执行指针

- 当前阶段：**Stage G — AWAIT_CHATGPT_REVIEW**；可读原文与数值证据入口已组装并通过 QA，等待 ChatGPT 独立审查。
- 上一个完成阶段：**Stage F — DONE_WITH_GAPS**（2026-10-31，53 个压缩 Codex session 已恢复并完成归属/运行证据复核）。
- 下一前置门：ChatGPT 从 [review_handoff/README.md](review_handoff/README.md) 独立审查并反馈；不得自动进入 W90。Stage D 的 ChatGPT 原始导出仍未提供。
- ChatGPT 全量导出：**NOT_PROVIDED / CONDITIONAL**（无用户提供资料前不执行）。
- 工作分支：`knowledge/local-codex-extraction`，仅供本地取证任务与非敏感进度。

## 执行状态

| Stage | Work | 前置依赖 | 当前状态 | 本地私有报告（仅文件别名） | QA / 缺口 |
|---|---|---|---|---|---|
| 0 | 环境、授权、私有输出根 | 用户授权 | DONE | 00_MASTER_SCAN_MANIFEST.md | 未提供额外 runs 归档根；仅限已登记 MSA worktree 与项目关联 Codex sessions |
| A | W09 总盘点 + Codex session 最小索引 | 0 | DONE_WITH_GAPS | W09/、00_CROSS_WORKSTREAM_INDEX.csv、00_EXTRACTION_QA.md | 1501 个文件完成 bytes hash；53 个压缩 session 内容不可读 |
| B1 | W04 R0–R8 | A | DONE_WITH_GAPS | W04/ 四份交付 | R0–R8 日志已读并重算；R3 checkpoint generator state 未加载复验 |
| B2 | W05 C06-C/D S1–S3 | A | DONE_WITH_GAPS | W05_LOCAL_SOURCE_AUDIT.md、W05_AGGREGATE_CHECKS.csv | 21 项聚合检查无 mismatch；历史 dirty state 未保存 |
| B3 | W06 C07/Gate | A | DONE_WITH_GAPS | W06/ 四份交付 | 28/28 population 实存；原 SIGILL 与 77-test stdout 缺失 |
| C1 | W01 P1 学习/改动证据 | A | DONE_WITH_GAPS | W01/ 五份交付 | 8 个同期 session 仅有压缩 bytes；大部分 person-level 代码归属未知 |
| C2 | W03 C04/C05 学习/改动证据 | A | DONE_WITH_GAPS | W03/ 四份交付 | 6 个同期 session 内容不可读；历史 pass counts 无 stdout |
| C3 | W08 本地 Codex 学习事件（含 W02/W07 补查） | A；可复用 C1/C2 | DONE_WITH_GAPS | W08/ 两份交付 | 真正可读事件集中于 10 月 C06/C07；W02/S08 同期会话缺失 |
| D | W08 ChatGPT 真实导出（可选） | 用户提供且授权 | BLOCKED_INPUT_NOT_PROVIDED | W08/GPT_EXPORT_BLOCKER.md | 未提供导出或授权路径；未扫描其他私人目录 |
| E | 全局来源对照与 QA | A、已执行的 B/C/D | DONE_WITH_GAPS | 00_MASTER_SUMMARY.md、00_CROSS_WORKSTREAM_INDEX.csv、00_SOURCE_CONFLICTS_AND_LIMITATIONS.md、00_EXTRACTION_QA.md | 1577 条来源观察均唯一；12/12 跨 run SHA 复核一致；D 输入缺口与历史不可恢复项保留 |
| F | 压缩 Codex session 恢复与再审计 | 用户要求先恢复压缩 session | DONE_WITH_GAPS | W09 recovery index、更新后的 W01/W03/W08 与 00_* | 53/53 解码；52 个项目 session 最终可读；未落盘明文；外部输入类缺口仍保留 |
| G | 将原会话和技术原始证据交给 ChatGPT Review | 0–F 本地输出及 PRIVATE repo | AWAIT_CHATGPT_REVIEW | [review_handoff/README.md](review_handoff/README.md) | QA PASS；Stage F 的 52 marker matches 中排除 5 个其他项目 cwd 假阳性，实际发布 47 个 MSA sessions |

`DONE_WITH_GAPS` 表示访问与报告工作完成但部分原始资料不存在/不可访问，**不是**“来源全部恢复”。Stage D 的阻塞不妨碍 E 对已取得的本地内容进行限定范围验收。

## 阶段更新模板（每完成一次填一条）

### [2026-10-31] Stage 0

- 本次使用的 MSA 原工程 root alias：`TASK_REPO`、`DETACHED_MSA_WORKTREE`；私有输出 root alias：`PRIVATE_EXPORT_20261031`。绝对路径未写入本文件。
- 授权 roots 数 / 实际已检查 roots 数：`6 / 6`（runs、evidence、Git、同项目 worktree、active sessions、archived sessions）。
- 可读取的真实来源数 / 不可读取数：`6 / 0`（Stage 0 只验证 root 可达性，不等于逐文件盘点）。
- 本轮数据处理方法：只读 `git status/branch/HEAD/worktree`、受限深度目录检查、输出目录写权限与模式检查。
- 已交付的本地私有文件**名**：`00_MASTER_SCAN_MANIFEST.md`。
- 发现的矛盾或未解限制：任务分支 HEAD 与冻结学习来源 SHA 不同，属预期的派工分支差异；未提供额外 runs 归档根；ChatGPT 导出未提供。
- QA 对照证据：任务工作树与同项目 detached worktree 均 clean；私有输出目录模式 `0700` 且可写；当前仓库可见 C06/C07 runs 与 profiler traces。
- 下一阶段与依赖：Stage A 已满足前置条件；必须复用单一 W09 catalog，后续不得重复全库扫描。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`READY_NEXT_STAGE`。

### [2026-10-31] Stage A

- 实际扫描 roots：`TASK_REPO_RUNS`、`TASK_REPO_EVIDENCE`、`CODEX_SESSIONS`、`CODEX_ARCHIVED_SESSIONS`；同一 roots 后续不再全量重扫。
- W09 artifact catalog：`1501` 个唯一 source observation、合计 `3,785,570,472` bytes，全部完成 bytes SHA256；checkpoint 仅 hash/stat，未加载。
- workstream 初分：W04 `452`、W05 `116`、W06 `230`、P1 profiler/W09 `5`、其余 W09 `698`。
- 历史重点 hash：dual-FF checkpoint、population summary、schedule analysis、C06 token-effect summary 共 `4 / 4` 与实际文件一致，证据等级为 `HASH_VERIFIED`，不等于重算技术指标。
- Codex session 候选：`61`；其中 `8` 个可读 JSONL 命中 MSA 项目标识，`53` 个 `.zst` 因本机无获准解压器而只核验压缩 bytes hash，内容标 `UNREADABLE_NO_APPROVED_DECOMPRESSOR`。
- 已交付的本地私有文件名：`00_MASTER_SCAN_MANIFEST.md`、`00_MASTER_SUMMARY.md`、`00_CROSS_WORKSTREAM_INDEX.csv`、`00_SOURCE_CONFLICTS_AND_LIMITATIONS.md`、`00_EXTRACTION_QA.md`，以及 W09 六类报告/索引。
- QA：catalog 的 source ID 与 alias 均 `1501 / 1501` 唯一；独立抽查 `11 / 11` 个高价值 SHA 与 catalog 一致；四个授权 roots 均记录访问状态。
- 实际缺口：未提供额外 run archive；较早历史 Codex 会话主要位于本轮不可读的压缩文件；manifest commit 不能证明历史 worktree clean 或恢复 dirty patch；ChatGPT 导出未提供。
- 下一阶段与依赖：Stage B1/W04 已具备 catalog 前置条件；R3 seed、公平比较和 KL 重算仍必须读取专项 config/log 后才能下结论。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STOP_AFTER_STAGE / READY_NEXT_STAGE`。

### [2026-10-31] Stage B1

- 实际读取：R0–R8 与 R4-pre 的 10 组 `config.json`、`run_manifest.json`、`metrics.jsonl`，以及 R4 function/precision audit、R5 intervention、R6/R7 preflight 与已有 console stop 记录。
- manifest：10/10 报告源 commit `b8164e5…`；这仍不证明历史 worktree clean。
- 末 20k 日志重算：R4 train KL `0.2047992634`（1000 点），R5 `0.2047722404`（1000 点），R8 full-pool KL `0.2047953264`（200 点）；均为 `RECOMPUTED_FROM_LOG`。
- 公平性边界：R8 普通 train KL 只采 D 组，未冒充 full-pool；R6 的约 `0.1134` 仅属于 8 条子集；R4-pre 未当 formal R4。
- R3 seed：实存 config 为 2026，`b8164e5` 源码实际使用 `seed+1` 生成 data seed 2027；R3 checkpoint generator-state byte equality 本轮未加载复验，保留 `DOCUMENT_REPORTED`。
- 新冲突：R8 附录 hash `4dd44c…` 对应 tracked source config，run snapshot `config.json` 实际为 `6e2c77…`；差异为显式 `resume_from: null` 与换行，已分栏登记。
- R5 边界：JSONL 到 291740，最后定期 checkpoint 290000，无 final checkpoint，退出原因未观察。
- 私有交付：`W04_LOCAL_ARTIFACT_INVENTORY.md`、`W04_LOCAL_EVIDENCE.csv`、`W04_R3_SEED_AND_FAIRNESS_AUDIT.md`、`W04_CODEX_HANDOFF.md`。
- QA：10 个 run 行唯一；独立重算 R4/R5/R8 三个末窗聚合 `3 / 3` 一致；私有文件模式已收紧为 `0600`。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage B2

- S1 raw 重算：token CSV `83,616` 行、top-1 changed `3,951`；四 cohort 为 `2021 / 112 / 1175 / 691`；odd C/D 为 `30 / 28`，另有 `8 + 8` controls，因此 replay 总行数 74 不是 odd-flip 分母。
- S2 raw 重算：Oracle 表 `83,616` tokens×2 groups，Router/Oracle mean Coverage `0.957630813 / 0.962351322`；58 odd flips 中 42 support identity、16 mismatch。
- policy 实存值：morphology `167,232` group rows；forced-local 影响 `4,681 / 83,616` tokens；forced/unforced NLL `1.656358 / 1.653112`，当前平均净值偏向 unforced，不外推为普遍定理。
- S3 身份：stage100 FULL/SPARSE 是两个独立 endpoint run；trajectory5 是从同一逻辑 step-20k source 重新运行的 dedicated pair，每 5 step 采样，20005–20100 各 20 点。preliminary/formal 是同一 trajectory 数据的两种分析格式，不是另一条训练。
- checkpoint bytes：stage100 FULL/SPARSE endpoint 的 actual SHA 与 audit JSON `2 / 2` 一致；未加载 checkpoint。
- 私有交付：`W05_LOCAL_SOURCE_AUDIT.md`、`W05_AGGREGATE_CHECKS.csv`。
- QA：S1/S2/S3 共 21 项聚合/身份检查无 mismatch；解析阶段两次口径修正已记入私有 QA，原始文件未修改。
- 缺口：四条 C06-D manifest 只报告 commit `a72ef44…`，没有 dirty-state 字段；未恢复已记录删除的 SIGSEGV 不完整 CSV。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage B3

- checkpoint 身份：dual-FF anchor、3 个 mode branch 与 2 个 sequential intervention 共 `6 / 6` actual SHA 匹配 manifest；未加载 checkpoint。
- schedule：SF→SS 在 20010 切换并于 20100 对同步 SS；FS→SS 在 20100 endpoint fallback，必须到 20200 与同步 tail 比较。两条路径的 horizon 未混算。
- precision：`a72ef44…` 训练内 token-stream eval 位于 autocast 外；后续 standalone BF16 是不同 code path。文件 hash 或内部 Tensor exact 报告不等于 eval dtype 相同。
- population：7 checkpoints×4 batches=`28 / 28` JSON 实存并聚合一致；checkpoint-mean support changed-row `0.228%–0.488%`，centered-logit interaction/FF RMS `1.068%–1.454%`。
- SIGILL：原失败 direct stdout/return-code log 未找到；`c07_sigill_repro.../batch_0.json` 是成功重放，不能冒充失败日志。后续 28 JSON 均实存。
- Gate：未在 W09 catalog 找到 pytest stdout/CI log；`77 passed in 9.96s` 仅为 tracked Gate progress 的 `DOCUMENT_REPORTED`，本轮未运行测试。
- 时间性冲突：旧 `stage100_summary.json` 仍把 FS 标为 not-started，但后续 FS/sequential/schedule artifacts 已完成；保留 snapshot 时态，不覆盖。
- 私有交付：`W06_ARTIFACT_INVENTORY.md`、`W06_SCHEDULE_AND_POPULATION_AUDIT.csv`、`W06_HISTORY_CONVERSATION_RECOVERY.md`、`W06_CODEX_HANDOFF.md`。
- QA：35 个 schedule/population 对照行无 mismatch；28 个单 batch 文件数与 summary 分母一致；私有文件模式 `0600`。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage C1

- Git 真实链：C01–C04 可定位 first-attempt、closure 与 freeze 提交；C04 的 `6c7e55a` 是无 LSE 且仍抛 `NotImplementedError` 的中间态，`acdf726` 补上可选 LSE 梯度、Q 布局恢复和完整返回。
- 权限边界：`3c73b0f` 的 C02 广泛 Codex edit 随即由 `608464a` 恢复；恢复后的 source blob 与改动前完全一致。这是 Codex 越权改动被撤销的直接 Git 证据。
- 归属边界：Git author metadata 未用作 learner 亲写证明。明确 `Codex edit/refinement` 的 hunks 归 Codex；其余 first-attempt/person-level 作者在缺少同期会话时标 `UNKNOWN`。
- 会话覆盖：P1 时间窗内找到 `8` 个 Codex session 候选，全部为已 hash 但内容不可读的 `.jsonl.zst`；可读 JSONL 从 2026-10-22 才开始，不冒充 7–8 月 `SESSION_VERBATIM`。
- Profiler 实存：3 份 trace JSON 均完成 SHA256 并可解析，event 数为 `255 / 46,455 / 102,849`；这只证明 retained trace，不是本轮 GPU 重跑。
- 学习判断：C04/LSE/axis ownership 与 Profiler 熟练度的描述来自 retrospective，未升级为 learner 自发回答；当前无法可靠填入“自发回答”，提示后修正链也因同期会话不可读保留未知。
- 私有交付：`SOURCE_MANIFEST.md`、`LEARNING_EVENTS.md`、`REVIEW_IMPACT.md`、`GAPS.md`、`PUBLIC_SAFE_SUMMARY.md`；public-safe 仍为 private draft，未上传。
- QA：5/5 交付存在且模式 `0600`；三份 trace 解析通过；C02 restore blob、C04 两个 blob 与 8-session 分母均独立对照。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage C2

- C04 最终 Tensor 合同由 Git 实证：teacher 是 Main 各 Q head 在同 support 上 softmax 后沿 GQA group 取 mean，再 `detach`；KL 沿 token 轴求和，再只对非空 row 取 mean。
- 两个 detach 属于不同 ownership 边界：`P_teacher.detach()` 阻断 Main Q/K；attention 中 `x_attn.detach()` 阻断 shared producer/backbone，但 Index Q/K projection 仍可训练。
- 归属记录：tracked C04 progress 报告 learner 完成 A–E、Codex 经明确授权完成稳定 KL/reduction 的 F；这是 `DOCUMENT_REPORTED`，不是可读同期会话逐字证据。
- C05 归属：tracked progress 报告 learner 实现 `global_step < warmup_steps` 的纯 mode authority；partial FULL path 后，Codex 经明确授权完成 FULL/SPARSE control-flow 重构。C/D test harness 的逐行作者仍为 `UNKNOWN`。
- 状态合同：`e26f62e` checkpoint payload 保存 model/optimizer/scheduler/scaler/config/trainer/RNG/data cursor，不保存 derived mode；恢复后由 restored `global_step + warmup_steps` 重建下一 mode。
- exact-resume test 源码覆盖 FULL 内、切换点、SPARSE 内 split `1/2/3`，并递归比较完整状态；这证明测试合同存在，不等于本轮或可恢复历史 stdout。
- 会话/日志缺口：C04/C05 窗口 `6` 个 session 候选均为不可读压缩文件；未找到 C04/C05 pytest stdout/CI log，因此 `4/9/18/23/36/40 passed` 等只保留 `DOCUMENT_REPORTED`，本轮未运行测试。
- v1.5：当前 worktree 与 reachable Git path/object listing 未找到所述 `02_PHASE_PACKETS_P2.zip` 或 nested v1.5；旧“checkpoint 保存 mode”只作为任务给定背景，未冒充 9 月原始对话。
- 私有交付：`W03_LOCAL_SOURCE_INVENTORY.md`、`W03_LOCAL_LEARNER_PATCH_AUDIT.md`、`W03_LOCAL_EVIDENCE_GAPS.md`、`W03_LOCAL_EXTRACTION_QA.md`，均模式 `0600`。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage C3

- session 分母：Stage A 的 `61` 个候选中 `8` 个 JSONL 可读、`53` 个压缩内容不可读；可读样本明显偏向 2026-10-22 之后的 C06/C07、Phase 3 转换和本次提取。
- 恢复了 4 条可定位的 October event chain：C06 forced-local/fault 边界复核、learner 约束塑造 C07 四路径设计、population audit/Gate closure、调查材料拆为阅读版与查账版。每条均保留 user/tool ordinal locator，报告只做脱敏转述。
- W02/C01：Git/planning 记录 learner 完成 token score→causal mask→右侧 `-inf` padding→BlockMax；首轮 11/14 的 3 个失败归于 Codex scaffold validation，而非 learner 数学。同期会话不可读。
- W02/C02：tracked progress 报告 learner 完成 A/B/C，Codex 经授权补 minimal validation/naming；stable tie 选择较小 block ID 是透明 Reference 合同。逐行归属仍不完整。
- W02/C03：tracked planning 把 Index projections/Parameters 放在 attention module ownership，fixed/dynamic 两路径在 `block_ids` consumer boundary 汇合；core runtime 记为 learner-owned、重复 regression scaffolding 可由 Codex 维护。
- W07/Phase 3：可读 10 月 30 日会话只证明 learner 要求从 P2 切到 P3 并先清理环境；S08 reduction/scan 有 Git 文档链和 learner notes，但没有匹配可读 Codex 会话，故只标 `GIT_DIFF + DOCUMENT_REPORTED`。
- S01–S07 未找到新的本地 Codex 技术练习或 learner code modification 事件；S09/GPU-C01 未在本轮 roots 找到实测产物，课程讲义不能当完成证据。
- 私有交付：`W08_LOCAL_CODEX_EVENT_SUPPLEMENT.md`、`W08_LOCAL_SESSION_COVERAGE.md`；与 W01/W03 重合内容只交叉引用。
- QA：8-session 分类分母闭合；4 条事件具 locator；无 raw 私人对话复制；两份交付模式 `0600`。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`STAGE_COMPLETE / READY_NEXT_STAGE`。

### [2026-10-31] Stage D

- 输入检查：用户未提供 MSA 相关 ChatGPT JSON/ZIP，也未授权具体导出路径。
- 边界执行：未做 filesystem-wide 私人目录搜索；本地 Codex JSONL 没有重标为 ChatGPT conversation。
- 私有交付：`GPT_EXPORT_BLOCKER.md`，状态 `BLOCKED_INPUT_NOT_PROVIDED`，模式 `0600`。
- 未创建虚假的 conversation ID、标题、archived flag、message count 或 52 条事件映射。
- Stage D 不阻塞 Stage E 对已取得本地证据的限定范围验收；未来只有用户另行提供/授权数据才可重开。
- 是否触及代码、GPU、测试、原始资料上传：`NO / NO / NO / NO`。
- Codex 状态：`INPUT_CHECK_COMPLETE / READY_NEXT_STAGE_WITH_EXPLICIT_GAP`。

### [2026-10-31] Stage E

- 统一索引最终为 `1577` 条 source observation：`1501 HASH_VERIFIED + 53 HASH_VERIFIED_CONTENT_UNREADABLE + 15 GIT_DIFF + 8 SESSION_VERBATIM`；`source_id` 与脱敏 alias 均 `1577 / 1577` 唯一。
- 跨工作流去重：`81` 条来源服务多个 consumer，另有 `5` 条 profiler 来源由 W01/W09 共同 owner；均通过单行多 consumer/owner 表达，没有重复 source ID 或 alias。
- 专项 QA：W04 `10` 个 run 行，W05 `21` 项聚合/身份检查，W06 `35` 个 schedule/population 行，W01/W03/W08 各 `6` 项高价值核对，达到每个 workstream 至少 5 项（不足 5 全查）的规则。
- 额外跨 run 复核：重新计算 `12` 个 SHA，覆盖 W04 metrics、W05 token/oracle/checkpoint、W06 checkpoint/population/schedule 与 W01 三份 profiler trace，结果 `12 / 12` 一致。
- 最终冲突账本已补入 B2/C1/C2/C3/D 与全局限制；没有静默覆盖 R8 config 双版本、时态 snapshot、不同 denominator/dtype/horizon 或缺失 stdout。
- 输出与权限：私有根目录模式 `0700`，全部私有文件模式 `0600`；公开进度只保留非敏感 alias、计数和结论，不含 raw session、个人绝对目录、checkpoint 内容或 token 行。
- 实际剩余缺口：`53` 个压缩 session 内容不可读；历史 dirty patches、部分 stdout、SIGILL direct log、Gate pytest log、旧 v1.5 包与额外 archive 未在授权 roots 中取得；ChatGPT 导出仍为 `BLOCKED_INPUT_NOT_PROVIDED`。
- QA 语义：`DONE_WITH_GAPS` 表示授权范围内提取与核对已完成，不表示缺失来源永久不存在，也不构成 W01–W09 技术证据验收或 knowledge acceptance。
- 是否触及代码、GPU、测试、checkpoint load、原始资料上传：`NO / NO / NO / NO / NO`。
- Codex 状态：`STOP / AWAIT_USER_REVIEW`。

### [2026-10-31] Stage F

- 恢复方法：确认 `.zst` 为标准 Zstandard frame、无需 dictionary；直接使用系统 `libzstd.so.1` 逐文件内存解码，没有安装依赖，没有生成完整明文 session 文件。
- 完整性：原 `53` 个 compressed source 全部解码；`51` 个为 clean JSONL，另 `2` 个各含一行 NUL-only padding。排除两行纯 padding 后，`35,808 / 35,810` 条物理行是有效 JSON records，原压缩文件未修改。
- 项目分类：解码来源中 `44` 个匹配 MSA、`9` 个不相关；加原有 `8` 个可读项目 JSONL，最终 project-readable session 数为 `52 / 61`，其余 `9` 个是已读但非项目，而非不可读。
- 统一索引保持 `1577` 条且 ID/alias 唯一；最终证据分母为 `1501 HASH_VERIFIED + 52 SESSION_VERBATIM + 9 SESSION_DECODED_NOT_PROJECT_MATCHED + 15 GIT_DIFF`。
- W01 新证据：8 个同期 session 全部恢复，直接支持 learner 对 C01、C02 A–E、C03 selected-token path 与 C05 profiler 的参与，也记录了明确授权的 Codex 局部修改。C02 broad restore 的表述从“所有修改均未授权”修正为 mixed/hunk-level permission boundary。
- W03 新证据：6 个 C04/C05 session 全部恢复；C04 learner A–E / Codex F 与 C05 learner design / Codex control-flow/test scaffold 的边界有实际 user/tool locator。
- 历史运行输出：恢复 C04 多组 focused/full pytest tool outputs；C05 恢复 exact-resume 3-case、一次中间 full-suite failure、随后 focused 9-dot 与 full-suite 40-dot exit-0。它们是历史 session evidence，本轮没有重新运行 pytest。
- W08 新证据：P1、W02 C01–C03、W03 C04/C05 的同期事件覆盖已加入脱敏 locator；S08 技术练习和 S09/GPU-C01 仍没有新增 session/artifact 证据。
- 私有数据边界：报告只保留 hash、计数、时间/ordinal locator 与技术性转述；没有把 raw 会话、个人绝对路径或完整 tool output 提交到 Git。
- 仍未解决的外部/历史缺口：ChatGPT 导出、额外 run archive、旧 v1.5 包、SIGILL direct log、Gate 77-test stdout/CI log，以及无法由 commit/manifest 完整还原的历史 dirty worktree。
- 是否触及源码、测试、runs、GPU、训练、pytest、checkpoint load、原始资料上传：`NO / NO / NO / NO / NO / NO / NO / NO`。
- Codex 状态：`STOP / AWAIT_USER_REVIEW`。

### [2026-10-31] Stage G — 完整技术证据已组装，等待 ChatGPT 审查

- 状态：`AWAIT_CHATGPT_REVIEW`。执行依据：[REVIEW_HANDOFF_TASK.md](REVIEW_HANDOFF_TASK.md)、[PUBLICATION_RULES.md](PUBLICATION_RULES.md)。
- 远端 evidence payload commit：`8020114dd50c2093d80d4e5e182e075825a24724`（已由 `git ls-remote` 核对）。
- 远端审查入口：[review_handoff/README.md](review_handoff/README.md)；不是仅有本 PROGRESS 摘要。
- 全局来源：`1577 / 1577` 个 source ID 唯一；`141 FULL_TEXT + 74 EXCERPT + 1362 INDEX_ONLY`。全部来源在 `00_SOURCE_MANIFEST.csv` 保留 alias、hash、evidence level、publication decision 与缺口原因。
- 原会话：Stage F 曾按 marker 标出 `52` 个 project-readable sessions；Stage G 依据 `session_meta.cwd` 排除其中 `5` 个其他项目假阳性，实际发布 `47` 个 MSA sessions、`126` 个 chunks。保留按冻结 source line 顺序的真实 `session_meta + user/assistant/tool response_item` 原文摘录；每块保留 source line/ordinal、原/解码/chunk SHA 与 fragment 顺序。`compacted` 跨项目历史快照、system/developer context 和强无关项目 marker records 被排除并在 manifest 计数。Stage F 后继续追加的一条活跃 JSONL 只取与 Stage F SHA 完全一致的前缀，未混入本轮内容。
- 原 run 交付：`168` 个 W04–W06 可读文件，包括 W04 R4/R5/R8 关键末 20k 原 JSONL 行、W05 aggregate/小表及大表 head/tail 切片、W06 schedule/manifest 与 population `28 / 28` batch JSON。checkpoint/权重/trace 和无必要大表保持 hash/index，不上传 bytes。
- 学习/工程链：W01/W03 原会话保留 learner→assistant/Codex→tool→result 连续记录，包含 C04/C05 authorization、patch、历史 focused/full pytest、一次中间失败与后续成功；这些是历史 session evidence，本轮没有重跑 pytest。
- 独立 QA：`PASS`。`1577` source IDs、`47` published session sources、`126` chunk hashes、JSONL/fragment 重组、UTF-8 与 required layout 均通过；高风险凭据模式残留 `0`，TNBC marker 残留 `0`。
- 安全处理：对 `2` 个 credential-like 匹配写入 `REDACTED_SECRET` 并在 session manifest 登记；原 `9` 个 non-project sessions 与新增识别的 `5` 个其他项目 cwd 假阳性均未上传。正常 MSA 技术路径、用户/Codex 原话和实验数据未做统一匿名化。
- 未提交的技术原始文件及原因：ChatGPT 网页导出未提供；checkpoint/权重、完整数据集、GPU trace、无必要的 83,616-token 等大表默认 `INDEX_ONLY`；SIGILL direct failure log、Gate 77-test stdout、旧 v1.5 包与历史 dirty worktree 仍不可用。
- 本轮未修改源码、测试、runs、CURRENT_STATE、W01–W09/W90；未运行训练、GPU、pytest 或 checkpoint load。不得自动进行 W90。

### [2026-10-31] Stage G P0 — 远端 runs 缺口已修复，等待 ChatGPT 继续审查

- reviewer 在远端 tree 发现此前声称发布的 `168` 个 run 文件实际 tracked 数为 `0`；根因是根 `.gitignore` 的 `runs/` 规则命中嵌套交付目录。
- 未重跑或重建 Stage A–F/训练结果，也未修改既有实验数据；只对 `review_handoff/runs/` 精确 force-add。payload commit：`04a1670c3df29b6a6e1f0e0e652bda85755649d3`。
- QA 已从工作树存在性检查升级为 Git index blob 与远端 commit-tree 双门禁；推送后取得 `PASS_REMOTE`：远端分支 SHA 与 payload 一致，tracked runs `168`，全部 FULL_TEXT/EXCERPT review paths 与 claim evidence paths 可从 commit 读取，凭据模式命中 `0`。
- 代表性远端 tree 核验：W04 `metrics_last20k.jsonl` 可读，W05 `layer1_step50000_oracle_selection.json` 可读，W06 population `batch_*.json` 为 `28 / 28`。
- 状态：`AWAIT_CHATGPT_REVIEW`；不自动进入 W90。

### [2026-10-31] Stage G R2 P0 — W04 三份末窗 excerpt 已修复

- R2 reviewer 发现 R4/R5/R8 的 `metrics_last20k.jsonl` 各只有换行符。根因是专项 exporter 读取不存在的顶层 `step`；三份原日志实际使用顶层 `global_step`，指标位于 `extras`。
- 只运行 `--w04-windows-only` 派生导出，未运行完整 Stage G builder、训练、GPU、pytest，也未修改原始日志或其他 Stage G 证据。
- 按既有 Stage B1 口径保留 `(last_step-20000, last_step]` 完整原 JSONL 行：R4/R5/R8 各 `1000` 条，均逐字节等于原日志选中行；R8 有 `200` 条 `fixed_train_pool_routing_kl`。
- 本地 Git index 语义 QA：R4 train mean/std `0.20479926340281962 / 0.00004173431463153981`；R5 `0.20477224043011666 / 0.00003751937105804064`；R8 full-pool `0.2047953263670206 / 0.00003399636613967931`。count/mean/population std 与既有报告 10 位小数一致。
- QA 已新增非空 JSON record、连续 cadence、窗口边界、指标字段、count/mean/population std 及 Git index/remote blob 双重门禁。payload commit `f4b8485867f54f692560abb66595d0596dedabfe` 已 push，并从远端 commit blob 取得 `PASS_REMOTE`；凭据模式命中 `0`。
- 状态：`AWAIT_CHATGPT_REVIEW`；仅修复 R2 新 P0，不自动处理其他审查项或进入 W90。

## 完成验收时应能回答

1. W09 catalog 是否来自真实本地读取，而不只是抄现有 Findings？
2. W04/W05/W06 的日志/指标重算是否与本来属于不同 run 的数据分开？
3. W01/W03/W08 的本地 learner 行为是否有可定位会话/补丁，分清 AI 与用户？
4. W08 GPT 原始导出是否真的存在，是否有明确授权与真实对话数？
5. 全部差异/缺口是否可追踪，不把“没扫到”误写成“永久丢失”？
6. 原源码、测试、课程状态、其他 worker 的工作树以及私有数据是否保持未改？

**此表未出现经本地 Codex 证实的 DONE 状态前，不得宣称任何本地取证工作完成。**
