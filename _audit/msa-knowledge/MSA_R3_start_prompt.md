# MSA 历史课程知识资产整理 · Round 3：教学承接与可恢复能力审计

仓库 `yza-thu-eiri/msa-lab`，学习分支 `learn/phase3`。本轮独立于正式学习；只读，不变更 CURRENT_STATE、不激活任何 Study Unit、不改库、不运行 GPU、不读取会泄露 learner 当前自主设计答案的官方实现。

## 输入与基准

R1/R2 基准 `20c819d26d78f6195e6554db5968bed59306c960`：先核对远端分支 HEAD，若变化仅审查对本轮消费者和证据的影响；固定实际审计 SHA。读 AGENTS、CURRENT_STATE、PROJECT_INSTRUCTIONS、COACHING_PROTOCOL、AI_INFRA_CURRICULUM、KNOWLEDGE_RETENTION_MATRIX、LEARNER_CURRICULUM_PROFILE（按需）、相关 TASK/Start Card/Handoff/Review/Learner Notes。三代编号分开：2026-07-26 V1.5 和部署包，2026-10-30 dbe2d49，2026-11-18 现行 P3–P7。

附 R1 inventory、section_map、issue_register；R2 knowledge_matrix、source_trace、current_sources。本轮以它们为索引，不重做 R1/R2。R2 是已提取 92 条知识的机制审计，66 个历史文件未映射独立知识 ID（多为教学、管理、历史快照，亦可能存在残余技术条款），不视为已穷尽。优先解决 R1 T-01–T-07、S-02/S-03 及 R2 中标为 R3 的机制；其中 K01–K20 尤其注意其教学先修关系。保持 R2 建议与正式课程 authority 的区别，不以 R2 提案代替 learner 授权。

## 本轮范围

1. 逐条读历史 learner/、phase_handbooks/、gates/、templates/ 与 execution_readiness 中有教学价值的条款，以及 R2 source_trace 未归属的残余文件；对发现的新技术机制只增量登记，不重新盘点。对重复内容通过 R1 的 SHA/section_map 追溯原始 owner。
2. 核对现行真实学习记录：已学/实现/设备验证/引导复述/无提示新任务迁移/跨周保持分别标记。重点核对 C01 S01–S07 的复习入口（勿由 notes 缺段断言知识未学）、P2 retrospective 的真实路径（先查找再记录缺失）、C02–C04 实际卡点、既有 A/B/C 保持矩阵。不得倒填虚构 learner 表现。
3. 为每个重要的未来消费者识别教学起点、缺失机制、合适的独立 worked example、何时从主动讲授转向 learner 自主设计、应保留的反事实和错误诊断。重点审 K04–K20 的 reverse/pack/chunk/slot/partial/combine/gradient/KL LSE/静态与动态调度之间的教学依赖，但不为未备课的未来章节锁定 API、实现和数值验收条件。
4. 审查旧提示梯度、anchor cases、故障定位、陌生代码学习、三源对照协议是否有可复用独特条款；明确哪些已被新版 coaching 取代，哪些可按真实消费者恢复，避免恢复旧 Codex 代写与固定 Gate 数量。对非技术模板不强制建立新文件。
5. Hybrid autograd 的独立非 MSA worked example 可审教学设计，不给 learner 目标实现答案。C05 当前任务只允许读取教学合同、已冻结 C04 素材及现有 learner 记录；不提前做目标设计、不读官方答案。
6. 识别应留到 R4 的工程事实缺口（源码全链、raw evidence、dtype/stride/fallback、state、split parity、通信、工具可用性），不以教学计划替代工程证据；R5/R6 负责实际迁移、去重及治理，R3 不修改。

## 交付

- 教学承接矩阵：知识 ID / 历史教学条款与路径 / 现行 owner / 学习记录证据和边界 / 未来消费者 / 先修与教学增量 / 示例或练习类型 / 自主程度 / 恢复触发点 / 保留或排除 / R4 待核。
- 已有真实能力证据、复习入口缺口、教学恢复风险及优先级；逐条给出证据，而非章节级判断。
- 对 R2 66 个未映射文件的残余核查结果，以及可能新增的知识 ID（若有），明确仍未核实的边界。
- 需要 learner 决策的少数事项，不自动更改课表；Round 4 的具体工程证据清单与独立启动 Prompt。

已经关闭的 Gate 不重开。知识是否曾学、能否独立恢复、未来是否有消费者是不同维度。未来章节未备课不等于缺失，只需指明必要机制和承接节点，不提前设计目标答案。直接开展资料检查，不复述任务要求。
