# W06 · Round 3 阅读入口裁决：一条路径，不再增加并列主稿

> **工作类型**：A（复杂系统架构与工程决策）主，S（训练状态）/D（受控实验）辅。本文只裁决已有材料的使用关系，**不是第五份 C07 综合正文**，也不是 C07 实验的新 QA。依据 [ROUND3_FINISHING_DISPATCH.md](ROUND3_FINISHING_DISPATCH.md)、[V2_DISPATCH.md](V2_DISPATCH.md)、[V2_COMPARISON.md](V2_COMPARISON.md)、[V2_QA.md](V2_QA.md) 与冻结原文 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

**本轮最终裁决（候选、未获用户验收）：**

```text
MAIN_SELECTED=INTEGRATED_STUDY_GUIDE
QUICK_SELECTED=V2_QUICK_RECALL
DEEP=2
user_acceptance=PENDING
```

## 1. 唯一默认阅读链

1. **先不看答案，冷启动 Quick**：[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)。四道系统决策题，按 *状态权威 → 四态因果 → 累计成本 → 证据/Gate* 组织；答案核对在问题之后。它用于检验“当前能否重建”，不声称实际改善记忆保持率。
2. **遇到解释缺口，进入唯一 Main**：[INTEGRATED_STUDY_GUIDE.md](INTEGRATED_STUDY_GUIDE.md)。五章依次把 *checkpoint authority → 同权重 FF/SF/FS/SS 因果 → 同质量 Q 的 schedule 成本 → 单例/population/训练时序证据 → Gate 及重开条件* 连接起来。图只在 Main 对应位置展示一次：[ownership](figures/ownership.svg)、[propagation](figures/propagation.svg)、[schedule](figures/schedule.svg)。
3. **只在对应问题未解决时进入两个 Deep Dive**：
   - [STATE_OWNERSHIP_AND_MIGRATION.md](STATE_OWNERSHIP_AND_MIGRATION.md)：需要重建参数映射、Adam moments、scheduler/scaler/RNG/data cursor、model-only init / exact resume / mode intervention 的不同状态合同时阅读。
   - [SCHEDULE_EXPERIMENT_DESIGN.md](SCHEDULE_EXPERIMENT_DESIGN.md)：需要独立设计 comparison arm、common quality Q、hindsight/stopping rule、累计 Main pairs / forward proxy / wall-time 对照及 FP32/BF16 评价时阅读。
4. **原始证据不是默认教材**：需要核对原话、数字、分母与历史时态才进入 [SOURCES](SOURCES.md)、[CLAIMS](CLAIMS.md)、[QA](QA.md)、[INTEGRATION_QA](INTEGRATION_QA.md)，并从其中定位冻结的 C07 Findings/Progress/Task、Gate Handoff 与 Router Playbook。

**Alternative/Archive（全部保留，不并列推荐）**：[FINAL_REVIEW.md](FINAL_REVIEW.md) 是按“三类实验 → 传播 → 成本 → Gate”压缩的备选讲解，[QUICK_RECALL.md](QUICK_RECALL.md) 是答案先行的旧查阅卡，[REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) 是初版机制候选；[V2_COMPARISON.md](V2_COMPARISON.md)、[V2_QA.md](V2_QA.md) 和旧阶段文件继续承担版本审查记录。它们**没有被删除、覆盖或宣布内容错误**。

## 2. FINAL_REVIEW vs INTEGRATED_STUDY_GUIDE：同题逐对比较

比较的是**文档支持的认知操作**，不是用户已参加测试。每项必须同时能指明 Quick 测什么、Main 解释什么、Deep 在何处补充。

| 再进入任务 / 可观察成功条件 | `FINAL_REVIEW` 能完成什么 | `INTEGRATED_STUDY_GUIDE` 能完成什么 | Quick / Deep 的分工与入口裁决 |
|---|---|---|---|
| **① 双 step20000 checkpoint**：回答为什么不能合并 Main/Adam，画出唯一 authority；分清 layer0 Index weights 的初始化、原参数 Adam、RNG/cursor、mode intervention 与 exact resume | A 段说明同模型四态与 intervention，不构成完整权重/优化状态迁移流程；读者还需跳转专题 | **第1章**同一处列出 Main/Index/Adam 与训练状态的 owner、2.989763→0.224693 的 initializer 对照、FF parity、30 个参数 state 与一步 smoke；直接区分三种 checkpoint 动作 | **V2 Q1 先测**；答不全读 Main §1，需审计 exact state 时进 **State Deep**。**Main 明显更完整** |
| **② 同权重 FF/SF/FS/SS**：能解释 FF→SF 的上游传播、FF→FS 的局部效应、SF→SS 的扰动输入上局部效应；support 不变为何 logits 可变，`I=L_SS−L_SF−L_FS+L_FF` 为何不是“必然放大” | **B 段**简明正确，并带同一张 propagation 图和 population 区间；适合快速识别混淆 | **第2章**在同一因果链里进一步放入 CPU FP32 batch1 连续扰动 / 零 support flip 的**反直觉实例**，再转到 BF16 population 的有限推广 | **V2 Q2 先测**；Main §2 给机制与对照，额外领域 Deep **不必新建**。FINAL 的短叙述有便捷性，**没有独有不可替代的机制** |
| **③ FS/SF schedule 决策**：不能只看 FS 第二跳；能定义 comparator、共同 Q、相同 horizon/dtype、累计中间态成本，且分开 Main logical pairs / whole forward proxy / GPU wall time | **C 段**有成本公式、两个 matched horizon、1.09333×/1.46667× 和短期/长期界限，能作快速决定提醒，但未展开 pilot hindsight/online 的判定演进 | **第3章**先给比较对象和估计对象，再推分段成本、step20010/20100 的 hindsight/fallback、不同 horizon 的数字；配真实 step 时间轴，**第4章**接评估精度边界 | **V2 Q3 先测**；Main §§3–4 解释，细究 `min_t Cost(t,Q)` 和 false oracle 时用 **Schedule Deep**。**Main 更适合重建设计** |
| **④ 三类证据到 Gate**：说清 7×4 frozen population、100-step paired train、77 tests 历史 Gate 各证明什么，缺什么同 cadence held-out recovery 与生产吞吐证据 | **A 段有“三种实验不可混”对照表，D 段给 Gate 限域**。这种“三类证据同屏对照”是有价值的**表达方式**，但不是主稿以外的新事实 | **第2–5章**依次给 CPU single probe、CUDA population、短程 train、few held-out endpoints、Gate scope 和深层触发条件；更完整且可逐层追溯 | **V2 Q4 先测**，Main §§4–5 核对。不再把 FINAL 当并列主稿；若将来用户发现“三类证据同屏”确实提高辨析效率，可在 **W90 人工归位时**考虑一张小表，不在本轮复制成新教材 |

### 独有性与冗余的明确结论

- `FINAL_REVIEW` 最有辨识度的是 **A 段将三类实验并排摆出**，以及用约一篇短 Review 完成“传播/切换/Gate”的提醒。这是 **压缩组织优势**，不是原主稿缺失的机制或新数据；目前**无必须为它保留独立 Main 入口的独有事实**。
- 主要重复：`FINAL_REVIEW` B/C/D 分别重复 Main §§2/3–4/5 的同权重四态、两张相同 SVG、20100/20200 matched horizon 数字与 Gate 否定范围；末尾四道题也与 V2 Quick 覆盖同一认知操作。
- `INTEGRATED_STUDY_GUIDE` 更强在 **S→A→D 连续推理**：从训练状态合法性决定什么干预可比，再借四态分离传播，最后把成本/证据强度用于工程默认；无需读者自行在几篇卡之间拼接。**选择 MAIN，不是因为篇幅更长**。
- 可选未来整合点仅为 FINAL 的“三类实验同屏对照”；当前已经由 Main 章节导航和证据表共同覆盖。**本轮不移动、不合并、不复制**其文本或 SVG。

## 3. 用户任务 → 入口 → 深度 → 边界

| 实际目的 | 推荐入口 | 需要读到的深度 | 适用边界 / 何时查原始证据 |
|---|---|---|---|
| **第一次理解**：从双层 checkpoint 到策略决策建立完整模型 | **Main** §§1→5 | 必须能连起 owner、四态干预、累计成本与 Gate；图随正文看 | tiny 双层、当前 Reference/C07；不是深层普遍定理 |
| **遗忘后回看**：某个概念和结论不记得 | **Main** 对应章节；若只想迅速找答案，旧 [QUICK_RECALL](QUICK_RECALL.md) 可作非默认检索 | 先恢复关键因果链，再看反例；非必要不重复完整五章 | 旧 Quick 答案先行，不可据此判断无提示能力 |
| **先测自己**：几周后不看提示重建决策 | **V2 Quick** 四题→核对表→必要时跳 Main | 先独立写出 owner/四态/`Cost(Q)`/证据缺口；核对前不要看答案或图 | 这只是可执行自测设计，**目前没有真实延迟保持数据** |
| **状态迁移疑难**：需要安全区分 init/resume/intervention | **State Deep** | 参数与 optimizer/RNG/data cursor 的 owner、迁移 parity、失败反事实 | 当前只验证过 C07 所记 tiny 迁移，未证 FSDP/多机 |
| **设计新切换实验**：要做可比较的质量-成本决策 | **Schedule Deep** | 冻结目标 Q/comparator/eval dtype、累计成本和 oracle 信息权限 | 尚无完整 long-run convergence 或部署时 online optimum |
| **查原始证据**：数字/时态/hash/分母争议 | **SOURCES→CLAIMS→原 C07/Gate**；Stage G 复算见下节 | 核对具体 sample、checkpoint、FP32/BF16、step 与原记录，而不只读概括 | 原始报告/聚合一致性不能冒充重跑模型；缺证据时保留 unknown |

## 4. 实验来源新进展与不能自动外推的区域

- 冻结事实源仍为 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。C07 原文记录：两份同 step20000 checkpoint 的 Main/Adam 不 exact；同权重四态可分上下游传播；SF→SS 与同步在 **step20100**、FS→SS 与同步在 **step20200** 分别按相同 horizon 比；train-loop FP32 与 standalone BF16 不可混排。参见 [C07 Findings：authority](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215)、[传播](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L253)、[schedule/precision](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)。
- **Stage G 新证据只升级“部分原始聚合可核”**：[Reviewer R2（`4704c6f`）](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R2.md) 记录 Reviewer **直接读取 28 份 batch JSON**，对 7 checkpoint 各自的 `loss_ff.mean`、`loss_ss.mean`、`loss_interaction.mean` 按四批重算，**21/21 个摘要均值绝对差为 0**，每 checkpoint **4×768=3072 active tokens**。这是**原始 batch JSON → summary means 的聚合一致性核对**，**不是**重新训练/CUDA kernel 重跑；不覆盖其它 population 统计量、SIGILL 原始失败证据、Gate 77-test stdout 或完整 held-out recovery。本轮只引用，不复制 raw JSON/旧 R2 文档到 W06。
- **不自动进入**：更深层或多层长上下文的 support 级联、生产 GPU/P3 Kernel 实际吞吐、长期 time-to-final-SS-convergence、全时机 hindsight oracle、部署时 online optimal schedule。当前“同步 FF→SS 是 tiny 两层默认”以原 C07/Gate 的窄证据为限；未来若测到随深度增长的 support 级联、持久 interaction 或恢复时间显著增加，才有理由重新评估逐层/分组策略。
- **Gate**：原始 [Gate P2 Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) 记载 77 passing regressions 的 tiny/transparent-Reference 语义闭合；Stage G 复算 21 项 mean **不替代**此 Gate 的测试记录，不验证生产/长上下文能力。
- **学习效果未验证**：head-to-head 是**同题文档适配性判断**，不是新的用户无提示作答、跨周保持率实验或已获得 `ACCEPTED`。

## 5. 收口与保留原则

**本轮选择**：`KEEP_EXISTING_MAIN + SELECT_V2_QUICK`（V2 之前的主文 `KEEP_EXISTING`、quick `MICRO_REVISE` 结论保持）；无证据支持再写一份 `V3_MAIN_REVIEW`。

- 保留 Main、两份 Deep、三幅 SVG、`FINAL_REVIEW`、旧 Quick、`REVIEW_CANDIDATES`、V2 比较与 QA、原 SOURCES/CLAIMS/QA 及所有历史原始档案。
- 唯一新交付是**这份入口裁决**；已有文档若更新，仅允许短导航勘误，不变更它们的历史科学判断。
- `material_quality=ENTRYPOINT_DECISION_SOURCE_CHECKED`（限本文来源和对比逻辑）；`user_acceptance=PENDING`。此文件没有证明重新教学、长期记忆改善或 C07 GPU 实验重演。
- 分支停在 `knowledge/w06-p2-c07-gate`；**不触碰 W90，不修改其他 Work。**
