# W09 · QA：工程证据整理稿对原文一致性验收

> QA 对象：`SOURCES.md`、`ARTIFACT_INVENTORY.md`、`CLAIMS.md`、`REVIEW_CANDIDATES.md`、`EVIDENCE_RECOVERY_GUIDE.md` 与 `LOCAL_CODEX_EXTRACTION.md`。**不是**历史 GPU 实验正确性或新测试验收。冻结源码 SHA：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，唯一 W00：`f533c6411a0b5c4b16f5eac7087618a733769321`。

## 20 条主张逐组原文抽查

| CLAIM | 本轮真实核对的来源 | 合法的整合内容 | 判定 |
|---|---|---|---|
| 01/20 | Gate P2 Progress L51–59 vs CURRENT_STATE L114–120；实际 GitHub GET commits | 旧‘未推’是历史时点，新状态是远端源码已可解析 | PASS；不扩展成 runs 有备份 |
| 02 | GitHub frozen tree be0f2c8；src/tests/scripts/configs 分类计数 | 257 / 49 / 13 / 34 / 29 / runs0 | PASS；仅本轮 Git tree 证据 |
| 03 | 冻结 .gitignore 全文 | 明确 runs、*.pt/pth、profile trace JSON 不跟踪 | PASS；ignore≠物理文件不存在 |
| 04 | GATE_P2/progress L21–59 | 77 passed/9.96s 为历史测试、61 文件 closure | PASS；本轮没跑 pytest |
| 05 | Gate Handoff L1–44、Gate Findings Scope Matrix | Gate PASS 限 tiny/reference、未证 CUDA/长上下文 | PASS；未夸大 |
| 06 | C06 Handoff L20–42 | Dense320716、B2138900、frozen1x84509、10x245550 | PASS；本轮不重算 metrics |
| 07/08 | Playbook L1085–1120 | R0–R8/ R4-pre 实验设置和运行路径；预跑与正式 R4 分列 | PASS；未冒称本地读取 |
| 09 | Playbook L1085–1105、CURRENT_STATE L130–139 | R5 非安全停止，无 confirmed final checkpoint | PASS；没有凭终点补写 final |
| 10/11 | run_manifest.py L15–34；Playbook L1198–1206 | manifest 不含 dirty patch；旧 base b8164e5 且未留完整 patch | PASS；当前代码与历史描述分开 |
| 12 | checkpoint.py L13–80 | 全状态 exact resume 与 model-only init 的目的不同 | PASS；不声称检查旧 ckpt 内容 |
| 13 | Playbook L1134–1184 | C06-C token/cohort/oracle/morphology 等 producer/outputs | PASS；源码脚本与 raw artifacts 不混淆 |
| 14 | Playbook L1185–1193 | C06-D paired/sparse + support_trajectory 具体路径 | PASS；路径不是存在性证明 |
| 15 | Gate Handoff L51–61 | 三个 C07 hash + 一个 C06 token hash 属历史 expected | PASS；未实测 sha256 |
| 16 | Gate Handoff / C07 progress 的中途 vs 终局 | 7×4 population 终局与中途 SIGILL 是不同时间阶段 | PASS；不改造成全程无失败 |
| 17 | evidence/profiler_traces/README.md L1–10 | JSON trace 属本地、不进 Git，延迟基准用 CUDA Event | PASS；trace 不替代 latency |
| 18 | 本轮 02_PHASE_PACKETS_P2、06_FULL_COURSE_ARCHIVE_LOCAL_ONLY、04_LOCAL_CODEX ZIP 索引检查 | 早期课程骨架没有 2026 Oct run logs/codex session | PASS；限制为已提供归档 |
| 19 | Gate Handoff L83–92；Playbook L1198–1206 | 源码已保存、本地工件存在、日志重算、实验重跑属不同层级 | PASS；没有凭 source claim 升级 |

共 **19 组覆盖 20 条 CLAIMS**，覆盖数值、文档时态、源码文件存在性、实际未执行、实验复现范围、上传归档的时间边界。其他来源提到的额外运行数字，只保存到原始 Findings/Playbook，不重复冒充本轮已审 run。

## 真实检查与可复现能力的分界

- 本轮确实通过 GitHub Tree 读取冻结源 **257 tracked blobs**，检出 `src49/tests13/scripts34/configs29/runs0`；四个历史 commit IDs 能从 GitHub API 解析。本轮没有从本地原机读取 C06/C07 `metrics.jsonl`、checkpoint、event files、dirty patch。
- 实际检查上传 `02_PHASE_PACKETS_P2.zip` 及嵌套 v1.5 skeleton 122 entries、`04_LOCAL_CODEX.zip` 的 ZIP 文件名；这不是对所有本地存储的搜索。
- Playbook 附录的 33 个 `runs/` 引用是文档路径提及，不是 33 个已实见工件；没有把解释性 `runs/checkpoints` 泛称当成真实目录。
- 关键对应：Gate 10月29日 source closure 当时 `not pushed`，CURRENT_STATE 10月30日已记为 pushed，本轮 GitHub 直接验证可解析。此历史时序差异已修正，不应再输出“需要先把 P2 源码 push”。
- **不执行** `.venv/bin/python -m pytest`、training CLI、CUDA benchmark、`torch.load(weights_only=False)`、重新训练、全量 session/隐私扫描。

## 真实整合增量和去重

- W09 只做证据路径、原始保存状态和批处理提取规则；不重复 W04 的 KL 实验机制、W05 的 NTP/token consequence、W06 的多层传播和 schedule 推导。
- [证据主阅读版](EVIDENCE_RECOVERY_GUIDE.md) 用一个 provenance 图和六节恢复层次；[短复习候选](REVIEW_CANDIDATES.md) 则突出 Git/source 与 run/source 的区别、log re-aggregation 以及历史时态。
- [单次 Codex 补提任务](LOCAL_CODEX_EXTRACTION.md) 将 W04/W05/W06 的搜索合并为**一遍 inventory + 各自专项审计**；不生成第二套互相矛盾的日志，不向公共 GitHub 上传 raw 工件。

## 残缺项、风险和退出

- local runs、checkpoint SHA、true config、历史 dirty patch/Codex 技术 session 未直接取得。可能在原机器 Codex 工作树/归档中，也可能已遗失；**本轮无法断言哪个**。
- 教学中原始 learner 个人作答/延迟提取不由 W09 确认，归 W08；W09 仅可列工程改动与最小隐私化技术会话定位。
- 如果本地 Codex 真正找到 JSON/CSV、可重算与源文不一致，应进入**新的证据比对结果**，而不能悄悄覆写已冻结历史报告。
- `material_quality=PASS_WITH_ACCESS_BOUNDARY`：现有远端与上传课程归档范围内的来源提炼正确；`source_coverage=PARTIAL`；`local_evidence_verification=PENDING`；`user_acceptance=PENDING`。
- **STOP**：独立工作包落盘、自查后停止，不并入 W90、不改源、不给任何旧 Gate 自动升级结论。
