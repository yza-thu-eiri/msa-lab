# G1 定点验收与 P1/P2 正式补丁交付（2026-11-20）

**状态：PATCH_READY / 远端回读和固定基准逐行应用模拟通过 / 尚未应用正式分支。** Learner 已明确要求“复核 Gemini 已交付的 G1 Patch，然后执行 P1、P2”。已消费 Gemini 实际完成的八文件 G1，不重做分工；P1/P2 由 GPT 完成具体 patch；Codex 在真实原 checkout 统一应用。G2 仍由 Gemini 在 P2 实际落位后完成。本次不改 CURRENT_STATE、代码、tests、runs、课程进度，不执行 GPU，不删分支。正式基准 `30a03c751590f88d86da14ac001e875ecd20dbfd`，本次最终检查远端 learn/phase3 仍在此 ref。

## 交付物（可直接由本地 Git 读取）

| 包 | 唯一可用补丁 | 预期内容变更 | 已验证 |
|---|---|---|---|
| G1 默认 | [G1_VERIFIED_20261120.patch](G1_VERIFIED_20261120.patch) | 8 文件，21 hunks，+44/-46 | blob b869134c85a7d6d2a278977da3d7c1109ef0c91b |
| G1 保留锚点备选 | [G1_VERIFIED_KEEP_BLOCKER_ANCHOR_20261120.patch](G1_VERIFIED_KEEP_BLOCKER_ANCHOR_20261120.patch) | 同8文件，21 hunks，+45/-43 | blob 0507e711fcee8d1e90194d8a8ae5c56790fbaecf |
| P1 | [P1_TECHNICAL_CONTRACTS_20261120.patch](P1_TECHNICAL_CONTRACTS_20261120.patch) | 3 文件，8 hunks，+24/-9 | blob 070ff3ac641fc964358ad7a7f621916b7129547c |
| P2 | [P2_HISTORICAL_EVIDENCE_20261120.patch](P2_HISTORICAL_EVIDENCE_20261120.patch) | 6 文档编辑+2个100% rename，15 hunks，+59/-13 | blob 9ecdffd766653b78681165c8eb09d11f54e19844 |

G1 默认和备选**二选一**，不可叠用。3 个实际工作包合计 17 个内容改动文件、另 2 个原文零字节改动迁移；19 个原始文件路径的所有权互斥，含 rename 新路径也是互斥。以上行数由 readback 解析；native git --stat 的 rename 展示以真实结果为准。GPT 已对四份远端 patch 逐一重新读取原 blob，模拟重放 Unified Diff，校验所有旧行/new offsets/hunk counts 与新增行末空白；不是在真实 checkout 运行 git apply/check。历史正负证据取自 R1–R6 已核原文，不重跑历史实验。

## Gemini 最终实施验收（2026-11-20）

Gemini 对 a3fbd19 四份实际 Patch 独立核验：G1 两版 PASS、P1 PASS、P2 conditional PASS（1 Medium + 2 Low）、G2 前置 PASS（仍待实际落位）。已核实并接受三处修正，仅 P2 中三条新增行改变：[修复提交 7d3077b](https://github.com/yza-thu-eiri/msa-lab/commit/7d3077b6723b995d795c597fc38d23eb0d1ee250)。S04 E/F 指回 §2, 分清当时未推送、固定树已有、R4 实读范围；R4 原 inventory 两组各15项（各1项 REMOTE_TEXT_READ，其余14项 tree-only）支持此判断，不宣称逐件哈希复验。两处固定来源范围收窄至 CURRENT_STATE L131–132、Router playbook L354–360。P2 新 blob 已回读，15 hunks + 2纯rename 的基准精确应用模拟重新通过；G1/P1 blob 不变。三条审查意见全部关闭，不再开启交叉复审。Codex 使用本交接单最新 ref，不使用旧 a3fbd19 P2。真实本地 apply/grep/验收仍待执行。

## G1 定点 Review disposition

实读 [Gemini Google Doc](https://docs.google.com/document/d/1fb0iZsoEqfjZ2UVKR0ZOQ945PCdr-5dFgWWe8Gc4jvI/edit)，标题《MSA-Lab G1 (Wave 0) 引导式教学体系整改精确 Patch 交付包（2026-11-20）》，revision `AHj4eMRHyvG1MKHgEtYzFhKj1KxapEBYP-MUuxIbJ609a9iKuS-gq6vrn3GUJ2haBl9zsc6odo44f3i-GXmDAGhW62lRTS89qMKPWMLpWks`。**采纳实质方案，不让 Gemini 重写。** 文档读取中的直引号替代原中文引号（coaching L54、matrix L82）、软换行及代码块/空行格式变化使部分原 hunk 无法按原字节匹配；不直接把 Docs 渲染文本交给 git apply。按正式原文归一化 patch：COACHING 使用 2de2bb9 附录 13 个精确范围，默认 397→385 行、16136→16065 字符，备选保留短指针 389行/16135字符；两版 17/17关键合同标记，14A/3B实际表行复数不变。其他7文件按原 hunk 内容应用、保留上下文真实字节；F06 明确 learner 主动参与归因而非将同对象独立基准当独立个人掌握，补正式 Handoff/Notes 链；矩阵过时“P3 未激活”改成当前章的通用权限口径；Profile 保留简短偏好/观察指针而非复制预测、止损等具体规则。八步原题/实际复盘保留。COACHING 是教学规则唯一 authority。G1 为 Gemini 方案经定点修正的可应用版本，无路线重设。

局部验收情景：已有机制清楚后默认一次有价值预测，不要求猜未知；继续即跳过当前预测；局部有效尝试约两次无进展升级最小充分支架，核心目标不泄题；合法共享读与写回区分，真实 ownership 变更时四行；R3 放行不算独立通过；真实设计正式审查一次亮硬阻塞。无需重复教学审计。

## P1 / P2 落点

P1 修改总纲（D1-D4、P5按需恢复指针、三代入口），研究候选（D4 R04、D5 CPT/K23），P2-C05 findings（FP16潜伏状态违约的完整 dated note）。实际总纲 Chapter 顺序表与各 Phase Gate 原文在模拟后精确相同；K23 不复建 value head；P5-C01 已保完整 forward Stable Combine，C02 含 grad_lse，C03 明确 teacher 概率均值、Index LSE 稳定合并而非 BlockMax、valid denominator/梯度归属；P3-C06 条件修复 FP16 并保双读取入口/clock/事件/有界退出，未实跑且不改 trainer。

P2 修改：
- P2 Gate HANDOFF：真实 learner retrospective，明确 C04/C05 技术合同≠个人独立实证；C06 真实推理/代码/运行，C07 dual-path/公平 T2C/hindsight 证据；dated P2 远端局部 raw 记录与 0.1× decay checkpoint 边界。
- C01 Learner Notes/Chapter Review/HANDOFF：S01–07 按需恢复，4处 W07/W08 链统一固定 371e5ff；修根 findings 引用；原 C02 尚未激活/本地备份说法标历史，R4 只读到指定 raw。根 findings.md、progress.md 原 blob 分别 c704cb114f9b4496271bee6a48dbd4e8f708a71b、e362c0139d4ac18f9238edb1cb7973d864302ccb；新目标 C01 内对应文件在正式 ref 返回404，patch 表示纯 rename（无内容改动）。全树其它引用由 V 实查并修链，不伪称穷尽。
- C04 HANDOFF：720个 Joint/Dense 原始样本路径及 R4 复算边界；R1/R3/R4真实个人证据和 native exit139 目标指针，R3非二次独立复验，R4次日正证，跨周 UNKNOWN；S04 E/F 在正式固定树已跟踪，R4 实读两组 stdout，其余成员仅 tree-only，未逐文件复验。
- Archive README：三代编号与精确 ZIP 内部路径；ARCHIVE ONLY，不变成教学入口。外层远端 ZIP 实际 bytes/CRC 与13件 SHA 未验。

## V（本地 Codex）直接执行入口

先读取 AGENTS 与 CURRENT_STATE，真实 checkout 核对 pwd / git rev-parse --show-toplevel / git branch --show-current / git status --short --branch / git worktree list。原工作目录、learn/phase3 和干净状态确认；HEAD 若与固定基准不同，不盲套旧行号或覆盖 learner 修改，实际 git apply --check + 定点核对；涉及冲突/dirty 停止报告，不自行 worktree/clone/切换。用 git fetch 取得本审计 ref，仅提取补丁，不 merge 整个 audit 分支。

例如以下命令应由 Codex 按真实本地环境执行（先完成上述门禁）：

```bash
git fetch origin audit/msa-knowledge-20261119
audit_ref="$(git rev-parse FETCH_HEAD)"
bundle="$(mktemp -d)"
for p in G1_VERIFIED_20261120.patch G1_VERIFIED_KEEP_BLOCKER_ANCHOR_20261120.patch P1_TECHNICAL_CONTRACTS_20261120.patch P2_HISTORICAL_EVIDENCE_20261120.patch; do
  git show "$audit_ref:_audit/msa-knowledge/$p" > "$bundle/$p"
done
# 先检查孤立小节的文本/slug/Markdown链接引用；仅定义本身不算外部引用。
git grep -niE '判断真实[ -]blocker|判断真实.*新.*api' -- . || true
# 安全时采用默认；若有实际必要保留的引用且无法立即修链，改用 KEEP_BLOCKER_ANCHOR。
g1="$bundle/G1_VERIFIED_20261120.patch"
git apply --check "$g1"
```

G1 从真实 checkout 应用**仅一份**可选 patch 后，git diff --check / stat / staged/unstaged 实际文件清单、合同和链接检查，通过后单独提交 Wave0，按 learner 的既有 Git 授权推送并回读；未批准推送时先提交报告。平台 PROJECT_INSTRUCTIONS 由 learner 手动同步。此后立即正常继续 C05，无需等 G2。

P1/P2：先 git apply --check 对应 patch，后按两包权限应用；P2 Patch 自身已含两段 rename，不能再执行 git mv 两次。检查根文件真实 Git blob 与移动后完全相同；全树 grep 引用（含 /blob/learn/phase3/findings.md、根 progress、相对路径、旧分支/固定旧 SHA 等；章节内部同名 findings/progress 不是都要改），只修确实指向旧 root 的链接。若发现跨包需修改，单独记录窄修链，不能重改教学文案。检查新引用目标、仓库正式 HEAD/active、原 CURRENT_STATE 完整文件 bytes 未变，src/tests/runs/raw 零变更、所有计划顺序和 Gate（P1 修改能力范围，不开新任务）完整保留；Git diff --check。分别提交 P1 与 P2 或一次 Wave1A/B 提交；报告真实 commit/remote、rename 字节一致及补充修链清单。不要从 audit 把 markdown/patch 归档文件整体 merge 进正式课表。实际 ZIP 校验及删分支是 Wave2，另有权限和门禁；不把本轮静态检查写成 GPU/test/ZIP PASS。

## G2 给 Gemini 的最短接力（P2 实际应用并核验后再发）

“G1、P1、P2 已实际应用并验收（附正式 commits）。正式基准用最新 learn/phase3。执行原 cb9d999 分工的 G2：CURRENT_STATE YAML 保持原 bytes，C04 历史压缩以新 C04 Handoff 中 R1/R3/R4、native139 与 raw 边界为依据，0.1× decay 290000/no final/非安全停止现有 P2 Gate Handoff 和 Router playbook 正式入口；过期端口直接删；其余 P2/R、冻结与当前真实授权保留；历史草案按既定有限治理。只生成 G2 指定文件 patch，不重审 G1/P1/P2、不改总纲/代码、不激活任务。交 Codex 应用、复核。” 

如尚未实际应用 P2，不将上述“已实际应用”作为事实发出。下一入口 V_LOCAL_APPLY_G1_P1_P2，不再启动审计或协商；用户可直接将本文件交 Codex。
