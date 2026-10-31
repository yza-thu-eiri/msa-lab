# Codex 独立任务 · W01-P1 学习过程与本地代码备注只读回收

> **用途**：供用户日后统一调度 Codex 时直接启动。现在**不执行**、不修改 P1 冻结源码、不上传原始会话、checkpoint 或 profiler trace。本任务只填补 W01 的学习过程证据，不负责 P2 / P3，也不更改 `CURRENT_STATE.md`。
>
> **GitHub 关联**：`knowledge/w01-phase1`，资料源 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；W01 输出 `SOURCES / CLAIMS / REVIEW_CANDIDATES / QA` 可作为问题线索，但不能替代原始记录。

## 要回答的五个有边界的问题

1. C01–C03 是否确实很快理解？哪些 shape / group / causal/support 的问题曾反复追问、由 learner 自行纠正？
2. C04 哪几次卡在数学公式到张量、收缩轴、`grad_output`、同一原 K/V 位置累加的**代码实现**？请找第一处错误、后来修改以及是否能自主解释。
3. C04 `LSE` 作为 saved state 和 differentiable output 的 confusion 出现在哪里？是否有真实二次纠错？
4. C05 的新障碍具体是 profiler schedule / `prof.step()`、Self CPU/CUDA、trace 导出、`.item()`/synchronize、Python 关键字参数，还是整体实验模块设计？优先找有 learner 追问/修改的记录。
5. 哪些“会解释”只发生在当次提示后，哪些有独立第二次使用的证据？禁止从测试通过或 Codex 写出的代码直接推断 learner 熟练度。

## 只读检查范围（先查本地工程，不扫描其他私人项目）

1. 定位实际的 `msa-lab` 仓库，`git status --short` 和 `git branch --show-current`。**只读取、不 checkout/reset/clean/commit/push/修改。**
2. 读取冻结文件及在此之前的历史差异：`src/msa_lab/contracts/support.py`、`src/msa_lab/reference/masked_dense.py`、`gathered_sparse.py`、`gathered_sparse_backward.py`。
3. 特别读取 `benchmarks/reference/benchmark_forward.py`、`evidence/p1_c05_gpu_facts.md`、`evidence/profiler_tables/minimal_self_time_tables.txt`、`evidence/profiler_traces/README.md`、`docs/learning/PYTORCH_PHASE1_NOTES.md`、相关 `docs/course_context/P1_C04_FREEZE.md` / `P1_C05_FREEZE.md`。
4. 按仓库内 P1 相关 commit/branch/history 和**用户许可的本项目 Codex 会话目录**查找 2026-07-26 至 2026-09-05 的实现、debug、学习备注。若 `~/.codex/sessions` 或其他 Codex 本地会话存储不可访问，请标 unavailable；**不要扩大搜索到整个 home 或其它项目**。
5. 若存在历史 worktree dirty patch 未保存、代码版本差异或遗失的会话，只报告 `missing/unknown`，不得根据当前源码还原为虚构的原始学习对话。

## 提取格式和证据等级

每个有价值的学习事件写一行：

`P1 chapter | date/approx | source file / session locator | learner question or correction (brief paraphrase) | code shape/axis/line or changed snippet | what was actually demonstrated | still unknown | confidence`

- **Level A**：可读取的本地原始 Codex 用户消息/学员亲写代码与修改记录，准确给文件/会话定位；仅摘取与学习机制直接有关的最短必要片段。
- **Level B**：本地 `findings`、笔记、提交信息或注释说明的学习过程，但无法直接看到 learner 原话；写 `document-reported`。
- **Level C**：Git commit/测试通过/AI 解释等间接证据，**不能**自动当 learner 掌握。
- **Unavailable**：实际无法读取的会话或 trace，不猜测。

## 输出（本地私有目录，默认不上传 GitHub）

在仓库**外**的用户允许目录创建 `P1_LOCAL_EXTRACTION/`：

- `SOURCE_MANIFEST.md`：已查/未查的 repo 版本、路径、冻结 hash、可访问性；别把 Git blob SHA 当 session hash。
- `LEARNING_EVENTS.md`：与五个问题有关的证据事件，按 Level A/B/C 标明；仅最短必要引文。
- `REVIEW_IMPACT.md`：指出 W01 现有五张卡哪些应保留、降权、修改、补充，具体依据是什么；不用重新写整套 P1 教材。
- `GAPS.md`：未找到的 GPT 网页对话（Codex 不能读时）、缺失 Codex 会话、临时 dirty patch、不能获取的 traces。
- `PUBLIC_SAFE_SUMMARY.md`：可在用户**明确审阅并授权**后提交到 W01 的最小脱敏摘要；原始聊天、个人路径、token、checkpoint 绝不直接上传。

## Codex 自验收与停止

- 已核对所有引用来源实际存在与对应的 Git commit；随机检查至少 5 个高价值学习事件的原始片段与摘要是否同义（不足 5 全查）。
- 分清“本人原话”“Codex 解释”“代码修改”“独立复现”；没有直接证据不写 `fluent`。
- 没有运行 GPU、没有更改 repo 工作树、没有导出隐私到公共仓库。
- 输出目录、本地文件清单、实际已读/未读来源、QA 与剩余缺口；**然后停止，等待用户人工复核与统一调度**。

### 给 Codex 的启动词

> 请只执行本任务单的 P1 本地证据回收。目标是从允许访问的 msa-lab 本地 Git 历史、注释和 Codex 项目会话中，找到用户当时的真实学习困难、修改过程与独立理解证据，补足 W01 对话复盘。所有输入只读，只能在仓库外的 `P1_LOCAL_EXTRACTION/` 写结果；分 A/B/C 证据等级，任何来源不可见均标 unknown。不得修改/提交源码，不运行 GPU，不上传会话/trace；完成五份输出和自验收后停止。
