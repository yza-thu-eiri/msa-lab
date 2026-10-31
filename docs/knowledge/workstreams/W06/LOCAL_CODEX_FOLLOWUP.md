# W06 · LOCAL_CODEX_FOLLOWUP：本地 Codex 只读证据补提

> 任务目的：补齐**已完成的 P2-C07/Gate 的历史实验资产与会话出处**，不是重新设计研究，也不是重跑训练。可同 W04/W05/W09 的本地补提任务一起批量执行；各任务的输出保持独立，统一由用户回收后再验收。此文件为来源缺口清单，不在聊天中自动执行。

## 第一优先级：原仓库及归档位置，只读

在**真正保存 C07 实验的本地机器**确认 repository、git branch、`git status --porcelain=v1`、当前 HEAD、`git cat-file -t 2371cda`、`git log --oneline --all --grep='close phase 2'`。不得 checkout、reset、clean、commit 或 push；如果有未提交内容，先记录存在性及相对路径，不自行修复。

按原始资料中记录过的名称检查（允许路径在不同机器不一致，但必须留下匹配依据）：

- `runs/c07_prepared/checkpoint_step_20000_dual_ff.pt`
- FF/SS/SF/FS 四段 `stage100` run 的 `config.json`、`metrics.jsonl`、`run_manifest.json`、final checkpoint 元数据；
- `runs/c07_prepared/sequential_continuation_manifest.json`、`sequential_queue_status.json`、`postanalysis_queue_status.json`；
- `runs/c07_prepared/schedule_analysis.json`、`stage100_summary.json`；
- `runs/c07_prepared/population_interaction_summary.json`，以及 7 checkpoint×4 batch 的明细结果；
- 原 `C07/progress.md`、`findings.md`、`task_plan.md` 相邻本地或归档修订版本，关注10月23–29日产生的差异。

对 Gate Handoff 记录的三个关键 SHA256 先比较 `sha256sum`（只读、允许读取本地二进制，**禁止上传原文件**）：

- `checkpoint_step_20000_dual_ff.pt`: `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8`
- `population_interaction_summary.json`: `50db4dccd9c7a39e49c0d60f3719a46ac60072b10237366772d4843bf556fdae`
- `schedule_analysis.json`: `f79ba82945be7221103d411ad07d0e873142aea506fca286a7a99d8b9d6b9ddd`

这些是**历史资料记录的 expected hash**，当前未重新实测；缺文件标 `not_found_here`，不能推断文件在所有机器都不存在。

## 第二优先级：仅由原日志重算读数，不跑模型

在文件可读且安全时，使用 Python 标准库读取 CSV/JSON/JSONL：禁止调用 `torch.load` 对不可信 checkpoint 做反序列化；checkpoint 仅允许大小、SHA、manifest 中的元信息。

核对并输出历史文档对照（包括原值、重新统计值、差异、来源路径/hash、是否是不同精度/数据口径）：

1. 4 paths 是否同源 step20000 dual-FF anchor，FF/SS/SF/FS 100-step 轨迹与续训/同步 tail 的真实 global step/horizon、model/optimizer/RNG/data cursor 维护；
2. SF=20010、FS=20100(fallback) 的 hindsight 选点证据；zero-update jump 0.008180/0.002788 与实际 first logged point 要分开；
3. SF→SS@20100 的 quality gap −0.00043318、Main pairs 1.09333×、forward proxy 1.00631×；FS→SS@20200 的 −0.00016937、1.46667×、1.03155×；不得将两个不同 horizon 的计数混比；
4. 精度：训练内 FP32 token-stream eval 与 standalone BF16 eval 原记录分别来自什么代码/配置；`periodic/final checkpoint exact` 是否有已保存验证日志；**不启动任何 GPU eval**；
5. population `7×4=28/28`，每 checkpoint 3,072 active tokens；support-changed 0.228%–0.488%，Jaccard 0.99597–0.99822，interaction/FF RMS 1.068%–1.454%，top-1 changed 范围和样本分母；
6. SIGILL 失败记录与最终恢复完成记录，要按**时间顺序**保留，不把失败改成“从未发生”，也不把早期失败冒充 final status；
7. Gate 本地 77 tests 的原始 stdout/CI/log 若存在，只核对来源与是否可重放，**本任务不执行 pytest 或 GPU**。

若统计需要新增代码，脚本只能在任务的独立临时输出目录运行，且应通过显式输入文件，不调用任何训练 CLI。原日志不能读取就填 `not_observed`，不能从 Findings 反填“重新计算结果”。

## 第三优先级：本地 Codex 会话/归档是否含学习者决策证据

先寻找仓库内 `docs/course_context/courses/phase2/C07/`、`docs/learning/`、本机已有的 Markdown task/progress、以及在**用户授权可访问**前提下的本地 Codex session/archived session 索引。只搜索 2026-10-23–29 的 C07 相关任务关键词（`FF SF FS SS`、`time-to-final-convergence`、`online oracle`、`population audit`）；不可访问标 unknown。

提取的优先顺序是“真实用户/learner 修正原话及时间 → 模型解释 → 本地 Codex 执行动作”；只能回传**与 MSA 技术学习有关的最小摘录/去标识摘要及会话定位信息**。不要导出其它项目、个人秘密、全量会话或密钥。

## 仅输出四份脱敏文件

放入用户指定的 **非公开本地交接目录**（例如 `w06_codex_evidence_out/`），不向公共 GitHub push：

1. `W06_ARTIFACT_INVENTORY.md`：逐项 `observed-local/not-found/inaccessible/only-reported`、源版本、size、SHA、是否可重算；
2. `W06_SCHEDULE_AND_POPULATION_AUDIT.csv`：`claim_id,measure,source_value,recomputed_value,unit,precision,horizon,artifact_path,sha,status,notes`；
3. `W06_HISTORY_CONVERSATION_RECOVERY.md`：旧计划与新 C07 的变迁、检索到的 learner 技术决策证据与不足项；不包含私密完整转录；
4. `W06_CODEX_HANDOFF.md`：实际执行了什么、错误/访问限制、引用依据、仍须 GPT/W90 判断的差异。

**退出条件**：只读核查结束即停止；如果原实验产物确实不可访问，仍交付带 `unknown` 的四份文件，不擅自补跑实验。禁止 Git reset/clean/force push、修改旧论文或课程状态、上传 checkpoint 或 `LOCAL_ONLY`、调用后台自动化训练。

供 W90 判断的缺口等级：`document-reported` → `observed-local` → `recomputed-from-log`，三者不得互相替代。
