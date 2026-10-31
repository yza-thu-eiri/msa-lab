# W06 · V2_COMPARISON：系统集成型 Review 的相对选择

事实基线 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。派工 `W06/V2_DISPATCH.md` 与原 `W06_p2-c07-gate.md`。主类型 **A：系统集成/工程决策**，辅类型 **S：状态与 D：受控实验**。本轮是阅读材料适配性比较，不是新训练结果或用户延迟记忆测量。

## 决策：MICRO_REVISE，只改快速恢复形式

**保留现有主稿**：[INTEGRATED_STUDY_GUIDE.md](INTEGRATED_STUDY_GUIDE.md) 已将唯一 checkpoint authority、同权重四态层间因果、共同质量与计算口径、单例/population/短训练的证据层次、Gate 的适用范围串成可读系统逻辑，并有三张已编辑的机制图。两篇 [状态所有权专题](STATE_OWNERSHIP_AND_MIGRATION.md)、[Schedule 设计专题](SCHEDULE_EXPERIMENT_DESIGN.md) 负责深推导，**不应再写第五份综合正文**。

**旧 QUICK_RECALL 的问题**：[QUICK_RECALL.md](QUICK_RECALL.md) 以“概念 → 90 秒答案”表格开始，随后展示两张图及现成结论；很适合复习前**找回**熟悉内容，却不适合衡量“自己是否能重建这套工程判断”。其中“三道主动题”出现在答案之后。

**必要微改**：[V2_QUICK_RECALL.md](V2_QUICK_RECALL.md) 变成“四道冷启动题先于答案 → 一张最小核对表”。不重画图、不复制整个五章，完整机制仍链接旧主稿。V2 卡的文本略长于旧卡，但**没有两张全幅插图**；效果属于待用户验证的材料设计假设，不宣称更短的阅读时间已实测。

## 按 v2 派工的四项 head-to-head（只是文档适配）

| 派工再进入题 | 现有材料的支持 | V2 改变 | 对比 |
|---|---|---|---|
| ① 两份 step20000 Main Adam 为何不能合并？FF→SF/FS 改哪层？ | 主稿第1章完整解释；旧 quick 直接显示 authority 结论 | 先让读者自己从状态和执行两类 owner 重建，再核对 | **主稿持平；V2 比旧 quick 更适合 cold recall** |
| ② layer1 support 不变但 hidden/logit 变化，如何解释 `I`？ | 主稿第2章有单例、传播图，旧 quick 已给答案 | 先提出新情境，需要分别论述连续/离散两条路径 | **V2 更适合无提示判断** |
| ③ FS 第二跳更小，却是否整体更省？ | 深读和旧 quick 已列累计成本，但旧 quick 先给结论 | 要求先写成本式、同 horizon/dtype/comparator、Main vs whole proxy | **V2 更适合迁移；详细推导仍旧专题更好** |
| ④ 28/28 population + 100-step trajectory 能推出长期 held-out recovery 吗？ | 旧主稿第4/5章给出正确证据等级 | 冷题要求指出**还缺什么测量**及当前默认/重开触发 | **V2 更适合判断边界；主稿持平** |

## F/T/R/X/N（0–3；逐项给出具体原因）

| 指标 | 旧 `QUICK_RECALL` | 新 `V2_QUICK_RECALL` | 相对评价 |
|---|---|---|---|
| **F** 原文保真 | **3** | **3** | 都保留两层限域、非全局最优、28/28 非 recovery；**持平** |
| **T** A 类型贴合 | **3** | **3** | 旧的“架构→状态→传播→决策”链条正确，V2 同样没有换成孤立实验题；**持平** |
| **R** 重新构造推理 | **2** | **3** | 旧稿先泄露答案，新稿四题先行并把自核表隔开；**预计 V2 优，仍需真实测试** |
| **X** 新故障/策略迁移 | **2** | **3** | 新稿先给反事实情境、需比较共同 Q/horizon 和证据等级；**V2 优** |
| **N** 信息密度与去重 | **2** | **3** | 旧 quick 有两张已在主稿使用的图；V2 文本稍长但不复制大图，只保留一个对照例；**偏向 V2，用户决定** |

**主文比较结论**：原五章综合稿 vs “另写新五章” = **KEEP_EXISTING**；快读版 vs 改成 questions-first = **MICRO_REVISE**。W06 作为工作包最终选择 `MICRO_REVISE`，而不是 `RESTRUCTURE`。

## 什么仍由用户决定

V2 的“先作答”是否真的帮助你在新问题中无提示调用状态/因果/成本机制，目前是**文档适配假设**。两版同时保留；如果你只需要快速检索结论，旧 Quick 的答案表可能反而更好。无真实学习者作答就不能给“记忆保持提升”或“通过 Gate”的结论。

## 并行 FINAL_REVIEW 版本核对（终检补记）

本次 V2 编写过程中，该独立分支还出现了 [FINAL_REVIEW.md](FINAL_REVIEW.md) 与旧 `REVIEW_CANDIDATES.md` 的导航更新，属于**并行的完整 Review 版本**，不是本 V2 生成、删除或覆盖的内容。此更新发生于本轮首次快照之后，因此不能把旧卡当成分支上唯一已有成品。

- **W06 FINAL_REVIEW**：按架构/同状态四态传播/累计成本/Gate 组织综合叙述，并在末尾给四道自主题；和现有五章主稿有部分内容重叠。
- **V2_QUICK_RECALL**：不新增综合正文、不开新图；把四个系统决策问题放在答案之前，主要检验冷启动恢复。
- **修正后的相对判断**：`FINAL_REVIEW` 更适合**带着解释学习/查答案**；V2 更适合**先不看答案做恢复**。两者仍须用户在真实使用时决定是否共存；V2 的 `MICRO_REVISE` 不意味着淘汰并行 FINAL_REVIEW。

**权限处理**：本 V2 只新增 `V2_COMPARISON/V2_QA/V2_QUICK_RECALL` 并更新自己的 V2 文件，不修改 `FINAL_REVIEW` 或既有 Review/QA；把并行版本列入对照而非擅自回滚。


## Round 3 入口裁决勘误（不改写 V2 观察）

此前“FINAL_REVIEW 与五章主稿是否共存”尚未裁决。现依 [REVIEW_ENTRYPOINT.md](REVIEW_ENTRYPOINT.md) 的四项同题对照：**唯一 Main 选 `INTEGRATED_STUDY_GUIDE.md`、默认先测 Quick 选 `V2_QUICK_RECALL.md`、Deep 维持两篇**。`FINAL_REVIEW.md` 的三类实验同屏表是有用的压缩呈现，但没有独有到必须另立主稿的技术事实；保留 Alternative/Archive，旧 `QUICK_RECALL.md` 答案先行，作为非默认查阅卡。此裁决是材料比较，不是学习者长期记忆测量；原 V2 记录、数据与 QA 解释保持原样。
