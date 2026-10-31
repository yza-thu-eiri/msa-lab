# W06 · 最终 Review：双层稀疏切换的因果、成本与证据边界

> **按 W06 dispatch 限域**：只恢复 C07 的四状态、双层传播、动态 schedule 和 Gate P2 结论。已有 [五章机制深读版](INTEGRATED_STUDY_GUIDE.md) 和两份专题解释源上下文；本卡是简短的、可独立回忆的研究判断，不把同一章节重写成另一份教材。

## A. 两种“实验”不能混成一种

| 观测设计 | 变化的是什么 | 可以回答什么 | 不能回答什么 |
|---|---|---|---|
| 同权重四态 replay（FF/SF/FS/SS） | 同一 checkpoint 下两层 Main 的 F/S execution | 上游 local/传播、downstream local、交互 | 训练适应速度 |
| 三种训练切换 schedule | FF→SS、FF→SF→SS、FF→FS→SS 的真实训练段 | 短程恢复、累计成本与共同终点的 quality | 任意时点的全局最优策略 |
| 7 checkpoint ×4 batch population | 多个冻结点、多 held-out batch，BF16 四态审计 | support/logit/token robustness 的横截面 | 与训练步数同 cadence 的 held-out recovery |

**FF→FF 是控制组**；FF/FS/SF/SS 是同一个双层 MSA 模型在不同 mode 下的计算，不是四套权重。训练 segment 之间的 mode intervention 也不是无变更的 ordinary exact resume。[[C07 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C07_TWO_LAYER_INTERACTION_TASK.md#L1) · [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)]

## B. 为什么四态能拆传播机制？

`FF→SF` 让 layer0 稀疏，从 layer1 input 开始观察**上游传播**；`FF→FS` 只改 layer1，观察原输入下的 **local effect**；`SF→SS` 在上游已变化的输入上观察 **downstream local effect**。

`I=L_SS−L_SF−L_FS+L_FF` 衡量非加性交互，不因 `I≠0` 就断言“越来越不稳定”；`support` 没翻转也不代表连续输出没变。

最终 **28/28** BF16 population 里，上游引起的 layer1 support-changed rate 为 **0.228%–0.488%**，centered-logit interaction/FF RMS 为 **1.068%–1.454%**。这意味着**当前 tiny 双层冻结样本上**没有观察到广泛离散级联，同时连续交互仍存在。不是深层定理。[[源文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389)]

![同一权重下四状态拆解](figures/propagation.svg)

## C. 为什么切换策略要比较“共同质量下的总成本”？

![真实 global step 的切换时间轴](figures/schedule.svg)

基准是 **立即同步 FF→SS**；逐层方案多支付 SF/FS 中间态的 FULL-layer 成本，但可能缓冲冲击。跟“继续 FF 等待之后才同步”的基准比较，节省方向又可能相反；必须先明确 comparator。

`Cost_sync(Q)=n_SS(sync,Q)·c_SS`

`Cost_stage(Q)=n_mid·c_mid+n_SS(after stage,Q)·c_SS`

这只是定义**达到共同目标质量 Q**的评价方式。C07 实际只有短程 train trajectories、有限 held-out endpoint，**没有**完整的 `time-to-final-convergence` 证据；也没有扫描全部 `t` 的 timing oracle 或实现 online controller。

历史读数需要同 horizon/同 dtype：SF→SS@**20100** vs sync 的 held-out gap **−0.00043318**、Main pairs **1.09333×**；FS→SS@**20200** vs sync 的 gap **−0.00016937**、Main pairs **1.46667×**。不要拿两个不同 horizon 的微小 gap 直接排名；训练内 FP32 和 standalone BF16 可翻转小差异。于是同步只能作为**当前两层模型的工程默认**。[[源文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)]

## D. Gate PASS 是一个有范围的判定

Gate 2026-10-29 历史报告 **77 tests passed**、C07 7×4 population 收口；这证明原定 tiny/Reference、两层训练语义与最小适应问题达标，而**不是** P3 Kernel speed、深层/长上下文、额外 seeds、完整 held-out recovery。原先早期 SIGILL 与之后 28/28 完成是时间不同的记录。[[Gate Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) · [最终 population](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389)]

## 自主恢复（不看表先解释）

1. 两层都含 MSA，为什么 `FF/SF/FS/SS` 依旧不是四个模型？哪个训练状态属于 checkpoint，哪个属于 segment orchestration？
2. 若 layer1 support 不变，但 centered logits 变化，是否与“无 support 级联”冲突？这两种观测层级有何差别？
3. 为什么 FS 第二次 jump 较小也不能认为“FS-first 最划算”？给出至少三个必须对齐的对照维度。
4. 有 7×4 population 为什么还不能画出 held-out recovery curve？缺什么新的测量？

**W06 Review 不替代原本的五章深读和 Gate 查账**。长程行为、旧 Codex 原始 runs 与用户跨周独立掌握仍为 unknown；此 Review 仅为来源忠实的复习候选，待用户验收。
