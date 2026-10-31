# W06 · REVIEW_CANDIDATES：三张候选机制卡，非第二份 Router 教材

> **正式集成后的唯一阅读入口**：请优先打开 [W06 阅读导航](REVIEW_ENTRYPOINT.md)，其指定 [新版 Quick](V2_QUICK_RECALL.md) 和唯一 [五章主稿](INTEGRATED_STUDY_GUIDE.md)。本文与 [旧 Final Review](FINAL_REVIEW.md) 都保留为**历史候选/短查阅**，不再作为与五章主稿并列的最终入口。


> 完整证据仍在 C07 Findings / Progress / Task Plan 和 [Router 探案查账版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L945)；快速阅读仍优先用 [既有 Router 阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md)。本文件只提供面向 P3/P4 的**迁移练习和拒绝过度概括的边界**。

## 候选 A · 同一个模型的四状态：观察因果，而不是比较四套权重

- 固定双层 MSA、共同 checkpoint、同一 held-out 数据；四态 FF、SF、FS、SS 仅改变逐层 Main execution。
- `FF→SF` 隔离 layer0 的 upstream propagation；`FF→FS` 测 layer1 原输入的 local sparse effect；`SF→SS` 测扰动输入上的 downstream local effect。
- 交互项 `I=L_SS−L_SF−L_FS+L_FF` 可为正、负或零；它是二者的**非可加交互**，不能单看符号说“放大/补偿”。连续张量传播和离散 support-flip 应分别报告。
- C07 最终 population 的 support changed-row 0.228%–0.488%，但 interaction 仍非零；**没有大面积 support 级联 ≠ 没有任何连续扰动**。

**自然复习题**：如果你测得 layer1 block-output delta 比输入 delta 更大，但 layer1 support 100% 不变，是否矛盾？如何区分 continuous propagation 和 top-k boundary crossing？

原文：[C07 Findings §local propagation](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L253)；[§population](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389)。

## 候选 B · 切换 schedule 看“共同质量下的累计成本”

- 比较 `FF→SS`、`FF→SF→SS`、`FF→FS→SS`，共同 checkpoint / 数据游标 / 质量或 horizon，**逐层中间态的全部训练都必须计入**。
- 中间态更稳定或第二次 switch jump 更小，可能只是以额外成本换来的；SF/FS 的恢复速度也不对称。当前 FS 100 步的 mean gap 较 SF 更大，却在更晚切换时有更小的第二次 jump。
- 把层内 Main QK/AV pairs、whole-model forward proxy、当前透明 Reference wall time 和 `time/compute-to-final-SS quality` 分别记录。N=128 的 Main-only 稀疏节省很明显，而 whole-model forward proxy 仅约 1.88%，不能推断 GPU kernel 速度。
- 本章只有固定约100步和共同 horizon 的方向性比较，非完整 final convergence 曲线；同步是**当前两层模型的默认选择**，不是证明数学上的全局最优。

**自然复习题**：如果 FS→SS 的 zero-step jump 比 SF→SS 小，为什么仍可能更差？给出最小公平对照的四项条件。

原文：[C07 Findings §cost](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L69)；[§schedule](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)。

## 候选 C · 横截面 robustness 不能补写为 recovery dynamics

- CPU FP32、batch1 单例说明 instrumentation 能测上下游效应；CUDA BF16 的7×4 population 是冻结 checkpoint 上对多输入的 robustness audit。
- train trajectory 每5步采样；held-out 只在少数 endpoints 完整评估。因此已得到短程训练曲线与多个冻结点的 held-out 正确性，但**没有同 cadence 的 held-out recovery time series**。
- CUDA BF16 与 FP32 可能让 `1e-4` 量级的路径名次改变；未来 P3/P4 Kernel parity 不能单靠 top-1 accuracy 决策。
- 下一次深层回访要提前同步设置 fixed train probe + lightweight held-out probe；只有观测到深层级联、显著恢复延长等，才启动分组/逐层在线策略。

**自然复习题**：现有7 checkpoints×4 batches 是否证明“SS 在训练过程中对 held-out 的恢复速度更快”？若否，缺的最小数据是什么？

原文：[C07 Findings §recovery](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)；[Gate P2 未证范围](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/findings.md#L39)。

## 两个机制深读入口（本轮增量，不复制 A/B/C）

- **[状态所有权与 checkpoint 迁移](STATE_OWNERSHIP_AND_MIGRATION.md)**：用于回答“相同 global step 为什么不能 merge optimizer”“能移植 Index weights 却不移植 Adam moments”“exact resume 与 mode intervention 差别是什么”。它将 CLAIM 01–06 中原本较薄的 owner 合同恢复为可推导规则。
- **[公平的动态 schedule 实验设计](SCHEDULE_EXPERIMENT_DESIGN.md)**：用于回答 comparator、time-to-final-convergence、hindsight coarse/optimal oracle、同质量累计成本与精度口径；它补足 CLAIM 10–15/21–22 的实验设计推理，而非增加一遍结果摘要。

**阅读建议**：快速恢复先看原 Router 阅读版；需要自己设计下一轮双层/深层实验时，才读这两篇。二者已独立标注原文证据与未证边界，不代表新一轮实验或用户延迟提取通过。

## 不新增的内容

- 不复制 C07 402 行 Findings、275 行 Progress 或 Router Playbook 主案 VII 的长篇研究叙事。
- 不把 W05 的 forced-local、BF16 token odd flips、mass-Oracle 重新归为 W06。
- 不写 learner 目前能独立回忆四状态或已掌握 schedule，原始逐条对话证据尚不完整。
- 不把 Gate PASS 解读为 production GPU kernel 性能已证明。

**W90 集成建议**：优先让现有 Router 阅读版继续作为正文；如果已有 Wiki 包含等价机制，保留链接即可。W06 最有价值的新增是**证据分层、复习问题和历史版本/本地资产缺口清单**。
