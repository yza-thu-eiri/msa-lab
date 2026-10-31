# W04 · V2_QA：类型 D 诊断卡的来源与恢复任务检查

> **只审本轮新增** [V2_QUICK_RECALL.md](V2_QUICK_RECALL.md) 与 [V2_COMPARISON.md](V2_COMPARISON.md)。原 `REVIEW_CANDIDATES.md` / `SOURCES.md` / `CLAIMS.md` / `QA.md` 完全保留。冻结事实源：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；共同 W00：`f533c6411a0b5c4b16f5eac7087618a733769321`。

## 1. 八项源文逐项核对（source-reported，不是新运行）

| 主张/教学情境 | 原文固定定位 | 新 V2 读法与限制 | 自验收 |
|---|---|---|---|
| Q1 接线诊断 | [C06 Findings L115](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L115) | Index Q/K gradients、parameter deltas 非零；不把 KL 上升解释为“没 train” | PASS |
| Q2 moving teacher | [C06 Findings L115](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L115)、[L153](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L153) | 联合训练 teacher/student 分离；冻结 Main 仍 plateau，说明 moving teacher **不是唯一原因** | PASS |
| Q3 R3 的因果归属 | [Playbook L169](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L169)、[Findings L153](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L153) | fixed-batch R3 同时变 data-flow+LR，因此不能单独归因 10×；train 约0.205、held-out 约0.288 | PASS |
| Q4 R3/R4 正式对照 | [C06 Findings L189](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L189)、[L220](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L220) | 32×128 fixed pool、共同 source，R4 1× 是 matched control；R4-pre 不合并 | PASS |
| Q5 小池与全池 | [C06 Findings L250](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)、[Playbook L396](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L396) | R6 8 条约0.1135 与 full32 不同 objective；R8 full32 末窗0.2047953 不意味着当前微批 train KL 可代替 full-pool 评价 | PASS |
| Q6 参数/函数/聚合层 | [Findings L232](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)、[Playbook L224](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L224) | 权重→M→centered-logits/student probs→row KL→aggregate；row 赢/输接近50/50，参数继续移动不推出总目标改善 | PASS |
| Q7 精度与衰减 | [Playbook L354](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L354)、[L378](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L378) | R5 仅微弱改善并为非安全停止；固定权重 FP32 replay 不是 FP32 training | PASS |
| Q8 未解的容量问题 | [C06 Findings L250](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)、[Playbook L435](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L435) | didx16/shared K/teacher mixture 仍未隔离，不可断言 didx16 唯一瓶颈；下游功能后果属 W05 | PASS |

## 2. 额外来源/语义风险

- **Seed 两种口径**：原 Findings 的 generator `2027` 与配置 `2026` 可由当前 `engine.py` 的 `train_cfg.seed+1` 解释；历史实际 R3 `config.json` 与 generator state 未在第二轮读取。因此新卡只在末尾标 `run-config unverified`，不靠当前代码推断旧 run 已证。来源：[engine.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/engine.py#L188)。
- **比较口径**：`R3↔R4` 是 matched 1×/10× 的固定池对照，**不是** R2 changing pool vs R3 fixed pool；`R6` 是另一 objective；`R8` 的优化步与 full-pool passes 预算不可混。
- **强弱措辞**：“平台更像当前函数族的联合目标折中”是当前证据支持的解释，而**不**是已证明某个容量唯一原因；“需要消费者验证”仍明确归于后续 workstream。
- **本地数据缺失**：没有重新访问 R0–R8 的 metrics、checkpoint、dirty patch 或旧 ChatGPT 逐条对话。W04 原 [LOCAL_EVIDENCE_FOLLOWUP](LOCAL_EVIDENCE_FOLLOWUP.md) 任务照常待批量执行。

## 3. 任务类型与去重检查

- **主类型 D**：V2 首屏是未知异常下的竞争假设/最小实验任务，随后是诊断树和反例；并非按 R0–R8 依次复述数字。辅类型 M 只用于参数→有效映射→函数→row→mean 层级判断。
- **旧稿保留**：旧 [REVIEW_CANDIDATES](REVIEW_CANDIDATES.md) 和成熟 [Router Review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 仍为解释入口；V2 仅提供问题先行的“5 分钟诊断恢复”而不竞争主文。
- **至少三项 head-to-head**：`V2_COMPARISON.md` 对 ①竞争解释 ②matched LR ③8vs32/rotation ④参数—函数层提供原稿/新稿的文档适配比较；未宣称用户已经答对。
- **图形**：保留等宽树即可表达判断路径，新增装饰性曲线或机制图不能提高来源可验证性，故本轮不额外制图。

## 4. 自评结果（不替代独立 reviewer）

| 维度 | 结果 | 证据 |
|---|---|---|
| `source_fidelity` | PASS | 上面 8 项及否定前提核对通过，未新增未证实验读数 |
| `type_fit` | PASS | D 型 competing hypotheses → discrimination，而非第二份 Router 教材 |
| `recoverability_self_check` | PASS_AS_DOCUMENT_DESIGN | 四道新情境题可从卡内/原文找到验证路径，**没有实际让 learner 冷启动回答** |
| `source_coverage` | PARTIAL | 固定文档已核对；本地实验原件/部分历史对话仍缺 |
| `user_acceptance` | PENDING | 本包 V2 只供用户查看效果 |

**静态验收需在提交后再检查 W00 diff 与链接**；本轮不执行 GPU、pytest、不重开 W05 科学结论，STOP 等待用户验收。

## 并行 FINAL_REVIEW 版本核对（终检补记）

终检发现本分支的 [FINAL_REVIEW.md](FINAL_REVIEW.md)、原 `REVIEW_CANDIDATES.md` 导航与旧 QA 在 V2 制作期间也有其他提交。它们不是 V2 自己修改的。现在的最终对照对象应同时包括原稿和并行完整 Review，而不是只比较首次读取的旧卡。

- W04 并行最终 Review 已包含 R0–R8 判别表、参数/函数变化与控制变量反例，并在末尾设置三道恢复题。V2 的新增点缩小为**先不看解释、独立选 probe**，不是新增实验史。
- 在 `V2_COMPARISON.md` 已把它列为并行参照。**阅读稿的主稿采用哪一份并未自动裁决**，需用户选择。
- 不修改并行版、原始课程/源码、其他 workstream；此 QA 只证明新增 V2 自身的来源一致性，不能认证并行 FINAL_REVIEW 经过了本 QA 的全面逐条核验。
