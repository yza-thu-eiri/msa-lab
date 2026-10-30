# W04 · SOURCES：已读范围与来源权威

**任务**：P2-C06 A/B/B2.5：real-text Dense baseline、Main/Index 训练接线、Router fitting 与 KL plateau。  
**基线**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；worker 从 `knowledge/dispatch-base@f533c6411a0b5c4b16f5eac7087618a733769321` 派生。  
**状态**：文档章节的选定范围已读，历史 `runs/` 原始文件尚未检查；**本轮只进行文档整合 QA，不重新验证实验数值**。

## 已实读的原始档案

| 来源 | 本次实际审阅 | 处理目的与边界 |
|---|---|---|
| `docs/course_context/courses/phase2/C06/findings.md` | L34–269（完整 A/B/B2.5 的实验结果区段） | 数据、Dense baseline、B1 fairness、B2 联合、B2.5 fixed pool、最终 function audit；L269 后 C06-C/D 不进入本包 |
| `docs/course_context/courses/phase2/C06/progress.md` | L114–213，L247–438，L457–515 | 历史实施与完成时点、预跑/正式 control、seed/hash 和停止流程；其余过程日志只在问题需要时补读 |
| `docs/course_context/courses/phase2/C06/HANDOFF.md` | L1–84 | C06 整体已关闭、后续入口与公平比较条件；C/D、C07 只作为边界，不抽为 W04 成果 |
| `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` | L94–452、L1085–1128 | 主案 I–III，R0–R8 实验定义与部分 config hashes；没有阅读全文（C/D 和多层属于其它 worker） |
| `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` | L1–103 | 既有成熟 Router 阅读版的结论、术语、问题一；保留其作为首选复习入口，不另写平行教材 |

## 已检查的当前源码合同（只读）

| 来源 | 本次已读 | 能支持的断言 |
|---|---|---|
| `src/msa_lab/training/engine.py` | L145–201、L250–277、L317–404；其余代码仅检索相关符号 | Main 冻结、Index-only optimizer、LR multiplier、计算/优化 KL 的分支；不反推历史 dirty worktree |
| `src/msa_lab/training/eval.py` | L106–184 | held-out LM 按 token 数加权、Routing-KL 按 `B×T×Hkv` rows 加权；使用 `no_grad` |
| `src/msa_lab/training/parameter_groups.py` | L1–35 | Main/Index 参数集合 disjoint + exhaustive 的静态检查 |
| `docs/learning/COACHING_PROTOCOL.md` | L40–66 | Archive/Review/closure 的职责、避免重复写教材与倒填 learner 掌握 |
| `docs/course_context/CURRENT_STATE.md` | L40–65 | P2 已冻结、P3 进行中；W04 不更新任何动态学习状态 |

## 明确没有读/没有独立核验的部分

- `C06/findings.md` 的 C06-C/D、`C06/progress.md` 的 C/D 运行与后续 token-level、`Playbook` 的主案 IV–VII/全部附录：**W05/W06 归属**，未当作已审。
- `src/msa_lab/training/engine.py` 全篇所有控制分支、所有历史 commit 的差异及训练配置 JSON：只抽核本包需要的当前合同，不能称为整文件代码审计。
- `runs/c06_b2_*`、`runs/c06_b25_*` 的 JSONL、checkpoint、event 文件、本地 dirty patch：**当前 Github Tree 无可重放原始产物，不等于它们历史上不存在**。本轮历史数字标 `source-reported`，非 `reproduced`。
- GPT 原始全量聊天/learner 延迟保持评估：本次没有对话全文，不能推断今日掌握水平。

## 冲突/疑问源文定位

- **R3 两种 seed 口径需分清**：[C06 Findings L189–205](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L189)写重建数据生成器的 seed **2027**，而 [Playbook §8](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L269) 和 [C06 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/progress.md#L457) 写 seed **2026**。[engine.py L188–190](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/engine.py#L188) 规定 `data_generator.manual_seed(train_cfg.seed + 1)`，**因此配置 seed=2026 与数据 generator seed=2027 可以同时正确**；文本未必冲突。尚未直接读取历史 R3 `config.json`，所以仅标 `EXPLAINED_BY_CODE_CONTRACT / RUN_CONFIG_UNVERIFIED`，不能声称已核对实际 run 配置。
- B2 当时的 live snapshot 与事后最终停止结果不是同一个阶段；R4 先启动的预跑与正式 matched control 不是同一可直接比较的实验。整合只以有清楚状态标记的最终报告为最终读数。

## 权威优先顺序

具体运行数值和过程：C06 Findings/Progress → Router Playbook（综合证据账）→ Handoff（关闭范围）→ Router Review Guide（简明复习）。这些**不互相覆盖版本冲突**；源代码仅确认冻结版本中的设计合同。待验证 seed 不从阅读版中猜测答案。
