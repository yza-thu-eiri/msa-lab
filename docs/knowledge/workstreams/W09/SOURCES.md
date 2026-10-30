# W09 · SOURCES：源码、历史记录与可访问性分层

**范围**：为 P1–P2/C06/C07/Gate 的工程证据建立可追溯资产地图，保证 W01–W08 在整理时不会把“文档记载”“Git 已保存”“本地已看到”“重新计算”混为一谈。它不是新一轮模型研究或训练验收。

**唯一源版本**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`（W09 从 W00 `f533c6411a0b5c4b16f5eac7087618a733769321` 派生）。历史 Git commit 可另由 GitHub API 验证，不能以当前文件树反推旧 dirty worktree。

## A. 已实际读取的远端事实真源

| 文件或来源 | 本轮阅读/检查范围 | 能证明什么 |
|---|---|---|
| [C06/HANDOFF.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/HANDOFF.md#L1) | 1–84 全文 | C06 阶段、数据和部分 stop steps 的**历史报告**；明确 runs/checkpoint 没进入 Git |
| [GATE_P2/HANDOFF.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) | 1–92 全文 | Gate 判定、4 个重要 artifact 的历史 SHA256、C07 交接；“当时未 push”是历史时态 |
| [GATE_P2/progress.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L1) | 1–68 全文 | 2026-10-29 Gate 77 pytest、dirty→local commit 的时序及明确未备份风险 |
| [CURRENT_STATE.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L1) | 1–152 全文 | **更新时点**记录 `2371cda`、`2f4f205` 已推上远端；不是实时进程或实验工件清单 |
| [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085) | 标题索引、附录 B–C（1085–1206），D 的协议目录 | R0–R8、run 目录/配置 hash、原始 token JSON/CSV、C07 schedule/population 入口以及**缺失完整 dirty patch**的声明 |
| [C06/findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L34) | 全文标题/章节地图；A/B（34–269）、C/D（269–726）的具体证据按主题选取 | 对应 W04/W05 的报告入口，不能据这些数字说本轮重新算过 |
| [C07/findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215) | 全文目录及迁移、审计/评价差异核心段落 | 对应 W06 的本地 anchor、intervention、population/schedule |
| [GATE_P2/findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/findings.md#L1) | 1–65 重点 | Gate 已证/未证、artifact 的证据角色 |
| [README.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/README.md#L30) 和 [COACHING_PROTOCOL.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/COACHING_PROTOCOL.md#L1) | repo 目录约束与 evidence/learner-first 规则 | 证据应归位于已有控制面，不能把脚本存在当 learner 技能 |
| [`.gitignore`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/.gitignore) | 全文 13 行 | 明确 `runs/`、`*.pt`、`*.pth`、runtime、profile trace JSON 的 Git 排除合同 |
| [`run_manifest.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/utils/run_manifest.py#L1) | 1–34 全文 | 目前写入 command/python/platform/torch/cuda/git_commit；**不存 dirty patch** |
| [`checkpoint.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L1) | 1–80 全文 | checkpoint schema 与 model-only init vs full resume 区分；不是本轮已加载 checkpoint |
| [`engine.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/engine.py#L317) | 训练 step 中 optimizer/逐层 KL 关键区间 315–405 | 代码路径存在性，不证明每条历史 run 都执行此 commit 的精确内容 |
| [Profiler trace README](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/evidence/profiler_traces/README.md#L1) | 1–10 全文 | profiler trace 本地生成、JSON 不进 Git；CUDA Event 才是正式延迟依据 |

本轮通过 GitHub 远端实际 GET 验证：提交 `2371cda1b5cee54f8697a6c36884a9adbee79972`、`2f4f205c90a51676077c3f3efffcb80652994440`、`be81a971f92b441b1181ddafde6b4208c6c8c8fb`、`4e4858e7093a0a0df6abe18b96e797ca61083550` 均可解析。该检查证明远端 commit object 可访问；**不直接证明它们包含所有当时 dirty state，也不证明本地 run 已备份。**

## B. Git 树和文档中的路径扫描（确实运行）

冻结 commit 下 257 个 tracked blob：`src/` **49**、`tests/` **13**、`scripts/` **34**、`configs/` **29**、`benchmarks/` **1**、`evidence/` **4**、`learning_tasks/` **6**、`learning_debug/` **7**；**`runs/` 被 Git 跟踪的文件数量为 0**。这不等于 GitHub 仓库内“没有 run 的提及”或本地机器没有运行结果。

在六份核心文档（Router Playbook、C06 handoff、C07 findings/progress、Gate handoff、CURRENT_STATE）中，对显式 `runs/` 路径执行文本扫描：分别获得 **33、3、0、4、4、2** 次提及（合计 46 次），包含解释性的 `runs/checkpoints` 泛指，不全部是真实文件链接。抽取的具体 run 路径可作**本地搜索线索**，不能把数量当成真实 artifact 数量，更不能声称全部访问到了。

## C. 已实际检查的上传课程归档

- `02_PHASE_PACKETS_P2.zip`：12 个 ZIP entry，包含早期 P2 C01–C07 课程合同，其中 C07 是 optional CPT，不是 2026-10 最终 C07 完整训练归档。
- `06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip`：内含 v1.5 课程 skeleton ZIP，解开索引约 122 entry，**没有路径名含 `runs/`、`metrics.jsonl` 或 `.codex/` 的实验源文件**。
- `04_LOCAL_CODEX.zip`：仅 AGENTS/INSTALL 启动规则，不含 Codex 训练 session / run。
- 这些本地课程归档只作版本与缺口核对，**不上传公开 GitHub**。

## D. 真实没找到的原始证据（只在本地 Codex 可能恢复）

1. C06 R0–R8 每条真正的 `config.json`、`run_manifest.json`、`metrics.jsonl`、TensorBoard events、periodic/final checkpoint 和完整 dirty worktree patch；
2. C06-C token-effects/odd-flips/mass-Oracle/forced-local 的 raw CSV/JSON、C06-D paired/switch trajectory；
3. C07 prepared dual-FF anchor、stage100 trajectories、schedule/population summary、queue history、intervention manifests、28 batch 明细；
4. P1 profiler Chrome trace JSON 与本地 benchmark 设备/环境记录；
5. Codex session/terminal history 中的实际错误—patch—测试—复核序列（需要按隐私授权、只提 MSA 技术片段）。

**访问结论**：`GitTree=OBSERVED_REMOTE`，`CommitObject=OBSERVED_REMOTE`，`HistoricalClaim=DOCUMENT_REPORTED`，`LocalRun=NOT_OBSERVED`，`CodexSession=NOT_OBSERVED`。请用 [ARTIFACT_INVENTORY.md](ARTIFACT_INVENTORY.md) 的矩阵与 [LOCAL_CODEX_EXTRACTION.md](LOCAL_CODEX_EXTRACTION.md) 的统一只读提取任务向前推进。不能将缺失解释为“实验从未发生”或“所有 checkpoint 永久遗失”。
