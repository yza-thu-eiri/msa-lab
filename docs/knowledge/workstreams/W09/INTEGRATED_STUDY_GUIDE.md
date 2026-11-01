# W09 · 五章整合学习版：从历史实验主张到可追溯证据

> **W09 的唯一主学习入口**。它回答“一个工程结论的证据究竟在哪里、现在能核实到什么程度、怎样补齐运行身份”，不重述 W04 Router fitting、W05 token consequences 或 W06 双层切换的学科结论。本文综合第一阶段资产清单与第二阶段 [证据判定机制](PROVENANCE_DECISION_MODEL.md)；**不运行 GPU，不修改课程源码，也不把历史报告标成新复现**。

## 如何读这五章

| 问题 | 章 | 最终应获得的能力 |
|---|---|---|
| 为什么 Git 里有完整源码还不够？ | 1. 证据对象 | 分清 source、claim、run 与 artifact |
| 一个文件“找到了”到底代表什么？ | 2. 正交证据合同 | 独立判断可访问性、身份、指标、执行可重演性 |
| 怎样恢复真实实验的身份？ | 3. Provenance join | 通过 run/config/source/dataset/eval 建立来源链 |
| W04/W05/W06 怎样共享本地证据？ | 4. 统一扫描与分工 | 设计 canonical catalog 和专项审计 |
| 现在 W09 可以宣布什么？ | 5. 验收边界 | 如实汇报已证与 unknown，不把旧 Gate 升级 |

## 1. 源码、历史结论、原始运行是不同的对象

![工程证据可追溯总览](figures/provenance.svg)

**Source**：冻结的 Git Tree 中有代码、测试、配置模板和分析脚本。对 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的远端检查确实见到 **257** 个 tracked blobs，包含 `src/ 49`、`tests/ 13`、`scripts/ 34`、`configs/ 29`、`runs/ 0`。这证明**这些代码/模板已纳入指定源码快照**，而不证明历史 GPU 正是该 clean tree 执行。[[源：CURRENT_STATE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L1) · [Git ignore](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/.gitignore#L1)]

**Claim**：如“Gate P2 在当时通过77项测试”“C07 最终7 checkpoint×4 batch=28/28”“C06 R5 不是正常安全停止”。W09 能从 Progress、Handoff、Playbook 追到这些陈述，但不能把“在源文出现”改成“本轮亲自重算”。[[Gate Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L21) · [Gate Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L13)]

**Run**：一次真实实验有自己的 command、config、data cursor、source state、optimizer/RNG、dtype 与环境。这些不是同一份 Git 代码天然附赠的。**Artifact**：这次 run 产生的 `metrics.jsonl`、checkpoint、summary JSON、CSV、TensorBoard event、profile trace，可能在本地但未被 Git 跟踪。项目 `.gitignore` 明确排除 `runs/`、`*.pt`、`*.pth` 和 profiler trace JSON。[[源码忽略策略](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/.gitignore#L1) · [Profiler trace 用途](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/evidence/profiler_traces/README.md#L1)]

这四种对象需要逐项核对而不是互相代替。例如一个 Gate `PASS` 可以在 tiny/Reference 语义合同内成立，同时“旧 runs 是否已异机备份”仍然未知。Gate 不含 P3 CUDA 性能、长上下文、深层或生产级系统的证明。[[Gate 限域](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/findings.md#L27)]

## 2. “证据等级”应拆成四个正交合同

![四个不可互换的证据维度](figures/evidence_axes.svg)

第一阶段曾给出 `DOCUMENT_REPORTED → OBSERVED_LOCAL → VERIFIED_HASH → RECOMPUTED_FROM_LOG → REPRODUCED_RUN` 的直观顺序，用于提醒不能跳级；但它**不足以表达真实工程事实**。它混合了存储可访问性、文件身份和科学验证，容易把“hash 对了”误当“指标验证通过”。

| 维度 | 自己必须问的一个问题 | 示例状态 |
|---|---|---|
| Availability | 哪里真正检查过？是否读到了文件？ | `observed_local`、`reported_only`、`inaccessible` |
| Identity/Integrity | 是否真是原报告所指的字节？ | `actual_sha256` vs `expected_sha256`，match/mismatch/unknown |
| Metric validity | 是否能按同一 window、分母、精度、时间点重算？ | `recomputed_from_log` 或 `not_recomputed` |
| Execution reproducibility | 原 run 的代码、数据与所有状态是否足够重建？ | `source_snapshot_complete/partial/unknown` |

同样“未找到”，**not found in examined roots** 和 **inaccessible** 完全不同；它们都不能推出所有机器上不存在。即便文件存在且 hash 一致，也不意味着训练可以重演。某些指标能从日志重新聚合，却可能永久缺失历史 dirty patch。

**练习实例 A**：一份 C07 `population_interaction_summary.json` 目前只拥有来自 Gate 的 *expected SHA256*；在 W09 未读取本地字节之前，只能标 `reported_only`，实际 SHA 与统计重算为空。不能写“hash verified”。[[源：Gate 哈希表](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L51)]

**练习实例 B**：某 C06 run 的 `metrics.jsonl` 如果未来找回并能重算末窗 KL，可把该**指标**标为 `recomputed_from_log`；若训练时 dirty patch 仍未恢复，整个 run 的 source snapshot 仍是 `partial/unknown`。这两个结论可以同时成立。[[源：Playbook 附录 C](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198)]

## 3. Run Identity：为什么同一个 Git commit 不是充分实验身份证

![从 Claim 回连 Run 的数据与版本](figures/join_keys.svg)

当前 [run_manifest.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/utils/run_manifest.py#L15) 记录 `command`、Python、平台、PyTorch、CUDA 可用性及 `git_commit`。这很有用，却**不包含 git diff、untracked source snapshot 或数据流的全部状态**。历史 Router Playbook 附录明确记载：多组 runs 共享 base `b8164e5...`，但运行时存在未提交源文件变更，完整 patch 没有留存。[[历史风险](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198)]

所以对任何 `claim`，应当能回连：

```text
Claim + 事实出处@commit
 → Metric(name / unit / window / denominator / dtype / horizon)
 → Run(real config SHA / command / run alias)
 → Source snapshot(commit + dirty patch or unknown)
 → Data stream / seed / cursor / checkpoint state
 → Produced artifact(real path + actual SHA or unknown)
```

**历史版本还要带时间戳。** Gate Handoff 在 10月29日称 `2371cda` 当时尚未推送；较新的 CURRENT_STATE 写 10月30日已推送。本轮 GitHub GET 确实解析 `2371cda`、`2f4f205`、`be81a97`、`4e4858e`。因此现在没有理由继续把“这些 source commit 未推送”作为 W09 的主要风险；仍需解决的是 local run/dirty state 的保存情况。[[旧时间点](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L51) · [后续记录](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L113)]

**模型权重初始化与完整 resume 不同**：冻结 [checkpoint.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L13) 区分保存 model/optimizer/scheduler/scaler/config/trainer/RNG/data generator state 的完整路径，以及只拿 model state 的初始化路径。W09 不以当前代码定义反推某个原历史 checkpoint 已亲自加载通过。

工程设计建议：未来 P3 之后的正式训练应补存 `source_snapshot_hash`（commit+dirty diff）、实际 config SHA、输入来源/data cursor、精度/evaluator 合同、产物 hash；这是 **forward-looking 建议**，不伪称原先系统已具备。

## 4. 本地 Codex 的合理分工：一次 inventory，多份科学审计

用户上传的课程包和 LOCAL_CODEX 规则主要是课程与安装资料；它们没有本阶段这些 C06/C07 的 run 原件。W09 已经定位缺口，**下一步不应该让三个 agent 各自扫描同一个 runs 目录**。

| 工作包 | 证据消费 | W09 负责/不负责 |
|---|---|---|
| W04 | R0–R8、formal vs pre-run、R5、实际 config 与 KL 汇总 | 找回文件身份/数值重算入口；**不裁定 Router 函数族根因** |
| W05 | token-effects、cohort、Oracle、forced-local、C06-D | 清点 CSV/JSON/对应脚本与统计分母；**不重新解释 NTP 机制** |
| W06 | dual-FF anchor、FF/SF/FS/SS、schedule、population、SIGILL 时间线 | 清点 checkpoint/JSON/28 batch 及 dtype/horizon；**不重评最优切换策略** |
| W08 | GPT 历史对话中的 learner 真实回答 | 只从授权的 Codex 会话提工程技术决策线索；**不替代 GPT 全文** |

实际交付应分两层：

1. **W09 canonical catalog**：只做一轮受授权范围约束的只读扫描，登记 `run_id/artifact_alias/examined_root/availability/hash/source_snapshot/config/eval`；原始文件仍留本地。
2. **W04/W06 专项视图**：由同一个 catalog **派生出各自早已承诺的四份交付**，再按原任务做不同的指标口径核对。W05 先留材料入口，等待其独立工作卡明确验收。

这不是“统一 W09 六份文件即可代替所有工作包”。新版 [Codex 批处理提取任务](LOCAL_CODEX_EXTRACTION.md) 已将独立交付与字段合同写清，避免重复扫描又漏掉专项成果。

**隐私与安全边界**：只在明确授权的 MSA 根目录和技术 Codex session 范围内读取；不全盘扫私人目录、不反序列化未经审查的 checkpoint、不跑 GPU/pytest、不上传 raw metrics/checkpoint/全量会话、不擅自改源码或 Git 工作树。

## 5. 验收 W09：哪些可以 PASS，哪些必须留为 unknown？

| 检查对象 | 目前可说什么 | 不能说什么 |
|---|---|---|
| 远端 Git Tree / commits | 冻结源资产及特定四个历史 commit 已通过远端 GET 核查 | 旧 run 的 dirty worktree 一定已保存 |
| C06/C07 原始实验 | 现有 Findings/Progress/Handoff/Playbook 中有明确实验记载和产物线索 | W09 已找回或重算它们 |
| Gate / 测试 | 旧记录报告 77 passed，Gate P2 在 declared tiny 范围 PASS | 本轮重跑测试/验证了生产性能 |
| 本地 Codex 缺口 | 已给出受权限约束的可执行扫描任务和四轴 evidence contract | 旧原件在某台机器一定存在或一定丢失 |
| 个人学习证据 | 现有技术记载有 learner decisions 线索 | 学生当前能无提示回忆、跨周保持已证实 |

**保留结论**：`material_quality=PASS_WITH_SCOPE` 只评价文档整合忠实性；`source_coverage=PARTIAL` 因为真实 local run/Codex session 未取；`user_acceptance=PENDING` 直到用户审核。**W09 不合并到 W90，不变更 Gate 和源代码**。

## 一分钟自测

1. 同一 `git_commit`、同一 `config.json`，是否必然能复现实验？请从 dirty patch/data cursor/evaluator 解释。
2. “hash 已核实”与“KL 已重算”为什么是不同命题？
3. 为什么 W09 一遍扫描之后仍需让 W04/W06 分别出领域审计？
4. 10月29日“尚未推送”的文字，在今天是否仍能当作当前状态？如何校验？

## 深查索引

- [原始来源范围](SOURCES.md) · [资产地图](ARTIFACT_INVENTORY.md) · [20 条主张账本](CLAIMS.md)
- [证据判定机制专题](PROVENANCE_DECISION_MODEL.md) · [原有第一阶段阅读版](EVIDENCE_RECOVERY_GUIDE.md)
- [阶段一 QA](QA.md) · [第二阶段整合 QA](INTEGRATION_QA.md) · [统一 Codex 只读任务](LOCAL_CODEX_EXTRACTION.md)

**三张图仅为可编辑机制示意，不是新获得的实验结果。**
