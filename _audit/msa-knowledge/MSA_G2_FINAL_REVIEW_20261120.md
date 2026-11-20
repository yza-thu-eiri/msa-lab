# G2 定点实施验收与最终应用入口

2026-11-20。**裁定：PASS after four narrow wording corrections；待 V 本地应用。** 基准 learn/phase3@bb88956f8b54419ba18baaacaa704bf27d95eed8，原 [G2 交付](https://github.com/yza-thu-eiri/msa-lab/blob/b43bd1d708af33b344f477b3109d0bf2b540e156/_audit/msa-knowledge/MSA_G2_DELIVERY_20261120.md)。原 audit/g2-20261120 与 patch 原样保留，不 merge 其两份 audit 文件。未重审 G1/P1/P2、不扩大治理范围。

## 独立实际核验

- 正式 HEAD 仍为 bb88956f8b54419ba18baaacaa704bf27d95eed8；compare formal→audit/g2-20261120 ahead1/behind0，仅新增 patch 与 delivery 两个 _audit 文件。原 patch Git blob 6f0313860951c856f433a073c24da9446f0c4113，原 SHA256 2ea7d0e4850764c54869461b067ff3550821bb53d9839d38e22a7e422e51ef22：从固定 commit 实读 UTF-8 并独立计算两者，均精确匹配。
- 独立获取七个正式基准原文件，逐行重放全部 8 hunks，验证每个旧/新 offset、计数、原文、行末空格及 full-index 基准/候选 hash；原始 patch 7/7 目标 blob 匹配。YAML fenced block 原字节相同。CURRENT_STATE 整个文件（含 YAML）177→85 行，非单独正文行数。7 paths +36/-118，删除以 C04 流水及重复历史为主。
- C04 progress L52–66、120–142、222–227、259–302 实有 S01/02、复习、E/F 和 preflight/prewarm/fixed-order；已正式 C04 Handoff 包含六组历史样本/复盘/失败边界。P2 Router playbook L349/428–430、462–471、648–752、825–841、1017–1038 与 C06 findings L507–511/598–608、C07 findings L393–401 实有被压缩的关键数字、条件性重开及两层结论。C06 task_plan L10–11 保留旧 71 tests 与 be81a97/4e4858e，L45–55 保留真实重开条件（非当前 backlog）。C02 Handoff L11–21 保留原 partial_sum、learner-owned 实验、98f0c3e/cab8171；C03 Handoff L3/L16 保留 dated Gate 和实际 Index。C01 两个历史文件已无损归位。旧端口无当前消费价值，直接删。独立训练工程可提前实践与证据抵扣仍由正式总纲 L31/58/96/119/123/169 约束，不必复制热状态。
- S01 Start Card L3/15–24/28–34 明确机制学习、纸面设计、learner 设计及不写目标 Kernel、不跑 GPU、不自动 S02；新 STATE 未改变此边界。冻结语义与成熟执行路径区别见 AGENTS L87–106；真实路线/R 无变。六份历史文件只做头注（GPT_CODEX plan 原状态句替换为 dated historical proposal），原正文与未勾验项不被倒填；没有删除模板/旧草案、没有新 Gate。

## 仅四处定点修正（不请 Gemini 再审）

1. **Medium 权限/Gate 合同**：STATE 末句“未测试、未远程回读或只有课程批准均不得标记 PASS”把归档核验泛化为 Gate 硬门槛。AGENTS L112–118 要求归档回读且明确例外；COACHING L376 要求适用 Gate 真实 evidence 与 learner 确认，下一章启动仍需明确同意。修为“Chapter 完成状态以适用 Gate 的真实 evidence 与 learner 确认为准；下一章按正式顺序准备、经 learner 明确授权启动。未验证或环境阻塞的验收项不得标 PASS；远端备份边界见上文。” 保留原 AGENTS 归档义务，不降低工程验收。
2. Low 真实个人证据：R3 明确首答两处错误、learner 自报看错并要求放行、未独立复验；不把自述当客观根因。
3. Low 恢复指针：在 +900 条件性重开处补 C06 task_plan 相对链接（实际 L45–55），避免条件去向不明，不复活旧执行任务。
4. Low Phase1 Retrospective 语义：“个人长期保持证据”改为“个人学习行为、能力边界及保持待验事项”，原 Retrospective L3/L7–13 是课内行为，非已证跨周保持。原 frozen Phase1 正文不变。

最终 [G2_VERIFIED_20261120.patch](G2_VERIFIED_20261120.patch)
- 提交 62a8e74f2fda9a8c1a832a97280d450a7821c54d
- Git blob 7de9056088b5d841c0b62defd0b4dc1c904f51dc
- SHA256 5df0cf4f631a5f16eee576b7f40932e0b31ac85c0834871e120559d8e1580ed6
- 7 files +36/-118，8 hunks；两文件目标 hash 更新：CURRENT_STATE fdad0e6d394786c57efd23be19a086004958c74f；PHASE1_SUMMARY 0be42d565d02e45936288420fdab872360845c92。其余5目标 blob 与 Gemini 相同。新 patch 实际 readback，7/7 full-index hash 与精确重放通过，YAML 原文本完全一致。原提交报告的 native checks 针对原版，不冒充修正版已实际 apply。未运行本地 git、GPU、ZIP。本轮只改原 patch 中四处新增文本及两个 index 目标哈希；未改正式分支。

## V 实施

用原本地 checkout，保留所有已有用户未提交文件。在 learner 明确授权下安全回到 learn/phase3（现报告位于 audit/g2-20261120，先核 pwd/status/branch/worktree，禁止 force/reset/stash/clean 覆盖；若真实冲突停止）。确认正式基准仍为 bb88956，或核实最新实际进度（漂移不盲套）。fetch audit/msa-knowledge-20261119，使用固定审核后 ref 中 _audit/msa-knowledge/G2_VERIFIED_20261120.patch；验证 SHA256、git apply --check，实际应用，仅暂存7目标文档，git diff --check、相对链接及真实消费者 grep、YAML bytes、active/权限/R/冻结、src/tests/runs/raw零变；反向精确 apply check，核目标 blob。单独提交 docs-only G2，推送并回读。不得 merge 两条 audit 分支、重复应用前三包或删除任何 ref。

G2 正式结果回读后即结束文档整改。Wave2 可按原授权先做独立只读核验：正式 ZIP 外层 SHA、CRC、临时路径13成员SHA；正式持久 owner 无对 audit ref 的依赖；保留 integration-staging@371e5ff 实际可达性，核 W08 旧8 commits 的非祖先关系与 ref/PR/精确引用依赖。未获另行明确删除批准时只报告，不删除 audit/g2、主 audit、W08 或其他分支。不要把新学习阻塞在归档收尾。
