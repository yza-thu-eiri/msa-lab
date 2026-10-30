# Phase 2 · Learner Retrospective（历史证据复盘）

> 本文不是技术 Gate 的重审。对 learner 的“曾经卡住/怎样理解”只根据已落盘的真实互动或技术调查记录；对当下熟练度保持 **unknown**。技术已验收事项见 [P2 Gate Handoff](courses/phase2/GATE_P2/HANDOFF.md)。

## 可迁移的学习收益

**系统集成的思考方式**：C03 记录从“一个输入 → 一个局部函数”转向 `public input → semantic intermediates → 参数与 Tensor ownership → consumers → public output → evidence`。这是后续编译器 Pass、GPU Kernel pipeline 与 runtime 设计的共同方法。来源：[C03 收尾 §3/§10](../learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)。

**API 学习与数学学习的分层**：P2 的 `permute`、broadcast、`masked_fill`、`sort(stable=True)`、`scatter`、`-inf`/sentinel 通过小 Shape 例子被记录；不能因为 API 不熟就重讲完整 selection 算法。来源：[P2 API Notes](../learning/PYTORCH_PHASE2_NOTES.md)。

**实验判别力**：C06/C07 的工作强调“观测 → 竞争解释 → 控制变量实验 → 结论边界”。KL/Coverage 不能代替实际 logits/NTP 后果；两层观察不能自动外推十层、长上下文或 production sparse GPU。来源：[Router Playbook](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)、[C07 findings](courses/phase2/C07/findings.md)。

## 历史难点及下一阶段处理

| 学习摩擦 | 有来源的表现 | 后续教学动作 |
|---|---|---|
| 局部实现好懂，但整体模块职责难形成心智图 | C03 学习过程明确从函数视角过渡到参数、数据、下游消费者的整体视角 | 开课先呈现全链路；在局部代码前确认输入/输出与负责者 |
| 易把 Pytorch API 细节与算法本身混在一起 | Notes 反复记录 singleton/broadcast、排序、索引与 Tensor 轴的具体陷阱 | 必要时用一个极小 Tensor 算例桥接，不重复整个数学课程 |
| 指标过度泛化 | C06/C07 经多次对照后区分 support、representation、logits 与 task-level loss | 一次只让指标回答一个因果问题，给出反例和证据边界 |
| 实验流水庞大不易复习 | C06/C07 大量 findings/progress；C07 又明确提出“按问题和假设消去”组织调查笔记 | Archive 继续长期完整保留；Review 只抽象关键模型与判断差异 |

## 不能替用户认定的能力

- P2 的真实测试通过、训练成功和两层对照，**证明项目 Gate**，不证明学员能在无提示下重写所有实现。
- `findings` 出现过某个技术结论，不意味着它一定是 learner 本人独立提出；缺少对话原证时不标记“自发得出”。
- 对于真正的长期记忆，后续在 P3/P4 的自然使用中进行无提示提取，区分“忘记语法”和“机制根本未构建”。结果以 [知识保持矩阵](../learning/KNOWLEDGE_RETENTION_MATRIX.md) 为准。

## 推荐冷启动题（后续自然复用，不立即补考）

1. 给固定 `block_ids`：画到 selected `K/V` 与 `O/LSE` 的数据流，标注可见 token 与非法尾部。
2. 画出 Routing-KL 对 `Qidx/Kidx`、Main Q/K/V 与 shared `x_attn` 的梯度作用。
3. 如果 Router KL 未趋零而 NTP loss 变化很小，至少提出两种不同的解释和一项能区分它们的受控实验。

> 此文档可从 Gate 资料与 GPT 对话进一步完善，但更新必须有可核验的新证据。与 [P2 Review](P2_LEARNING_REVIEW.md) 配合使用；原 P2 Gate 状态不变。
