# W02 · SOURCES：已读范围及来源边界

> 固定只读版本：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。仅说明本次**实际读过哪些材料**；阅读 ≠ 重新执行代码测试 ≠ learner 今日无提示掌握。全部成果仅写 `docs/knowledge/workstreams/W02/`。

## 固定必读源：5/5 已读

| 来源 | 此次真实读取范围 | 角色与限制 |
|---|---|---|
| [`docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md) | L1–329 | 全篇：C01 score/causal/BlockMax、Gate、API bridge |
| [`docs/learning/P2_C02_SELECTION_DESIGN_TASK.md`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md) | L1–175 | 全篇：canonical selection、最小 validation、tie/padding/gate |
| [`docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) | L1–736 | 全篇：C03 learner 设计转折、shape ledger、fixed injection、Reference vs production、Gate 和 C04 边界 |
| [`docs/learning/PYTORCH_PHASE2_NOTES.md`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md) | L1–275 | 全篇：C01–C03 API 学习条目；F3 通用 API 独立区分 |
| [`src/msa_lab/model/msa_attention.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py) | L1–274 | 全篇：当前基线 Main/Index projection、动态/固定 selection、full/sparse 路径、aux |

## 为跨文档一致性补读：3 份

| 来源 | 此次真实读取范围 | 为什么必须补读 |
|---|---|---|
| [`src/msa_lab/reference/index_blockmax.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py) | L1–149 | 额外全篇：BlockMax 具体执行顺序与 padding 不变量 |
| [`src/msa_lab/reference/selection.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py) | L1–167 | 额外全篇：临时 +inf、stable sort、Nb sentinel、-1 尾部 |
| [`src/msa_lab/contracts/support.py`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py) | L1–311 | 额外全篇：合法 block metadata → effective token support；验证边界 |

## 已读取但不作为个人学习事实源

- `AGENTS.md` L239–311、`docs/learning/COACHING_PROTOCOL.md` L40–64：规范与学习记录写入要求；用来限制本轮如何解释历史“理解/通过”。
- `docs/course_context/CURRENT_STATE.md` L1–75：P2 已冻结，P3-C01 为当前课程；**知识整理不推进该状态**。
- W00 [W02 任务卡](../../dispatch/tasks/W02_p2-index.md)：声明本包的独占目录与退出条件。
- 原 `chore/gpt-codex-knowledge-rebuild`：**未用作源事实**，不把旧试点的总结当成新的独立证据。
- 两个尝试查找的 `docs/course_context/courses/phase2/C02/HANDOFF.md` 和 `C03/HANDOFF.md` 均返回 404；它们**不在本包必读源**，不能凭文件名构造 handoff 引用。

## 源间的时间/权限分界

1. C01/C02 TASK 是**冻结的历史完成状态与算法合同**；其中记录的通过数属于历史源报告，本次没有运行 pytest。
2. C03 Closure 是**C03 完成时的历史切面**；当前 `msa_attention.py` 已包含后来 C04/C05 的 Routing-KL/Diagnostics、Full/Sparse mode。不能用今天源码新增的控制路径反驳当时 C03 阶段边界。
3. C02 的 producer 规范要求 canonical 有效前缀按 ID 升序；Phase1 `validate_fixed_block_ids` 的 consumer 语义只强制合法、无重复、padding 在尾部，**不强制已经升序**。这是 producer 更严格、consumer 接受范围更广，不是假冲突。
4. `PYTORCH_PHASE2_NOTES.md` 的 API 条目记录了当时讲过的操作与错误模式，**不能直接证明现在能独立重建所有代码**。
5. 目前来源不足以给出跨周无提示保持成绩；应留到 P3/P4 的自然消费者任务验证。

## 本包完成范围

已覆盖 W02 的 5/5 固定必读文件全文，并补读 3 个直接消费者实现，提炼 [CLAIMS](CLAIMS.md)、[REVIEW_CANDIDATES](REVIEW_CANDIDATES.md)，逐条来源验收在 [QA](QA.md)。

未做事项：原始 GPT 聊天逐条导出（W08）、GPU 重新测量、C04+ 训练/梯度证据、新的 Kernel 设计、全部历史 test stdout 重新验证。这些**不属于 W02 文件整合范围**。
