# W05 · REVIEW_CANDIDATES｜阶段 1（只保留增量）

> 现有的 [MSA Router 调查阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 已经完整解释“Router 不完美，任务究竟受了什么伤害”。**不再另写第二份 Router 教材。** 本页只是面向未来 P3 GPU 数值 parity 与训练分析的**一张迁移卡**，仍属候选。

## 迁移卡 · 指标变化怎样才能传到最终预测？

```text
Sparse support / missed mass
        ↓  （V 向量方向 + softmax renormalization）
Attention output Δ
        ↓  （Residual 相对稀释，不是绝对消失）
Block / final norm / centered logits Δ
        ├── target NLL:   Δlogsumexp − Δtarget_logit
        └── top-1:        target 与 highest competitor 的排序
```

**必须能分别解释的三件事**：

- **传播**：Mass Loss 均值 4.24%，但 logits 误差与它并非同一种量。即使 post-residual 相对误差较小，绝对差值仍然存在，最终 centered logits 的变化不能略去。
- **投影**：target NLL 不读取整体 logits RMS，而读取整个 vocab 归一化后的 `-log p(target)`。在当次 83,616 token 的 fixed-layer1 paired replay 中，signed NTP gap 的中位数接近零，上游幅度与它的 Spearman 很弱；**不能推导泛化到其它模型**。
- **离散决策**：top1 可以由对变错，同时 target probability 变大（odd C 30 条）；也可以由错变对，同时 target probability 下降（odd D 28 条）。BF16 exact ties 是部分案例的判定边界，不是这种数学现象的唯一成因。

### 一个适合 P3 的自然复习问题

> 两个 attention Kernel 产生不同的 logits，某些低 margin token 的 top-1 改变，但目标 token 的 NLL 更好。应该如何将“数值偏差 / 功能损失 / 离散排名”分开报告，而不把这三者混成一个 correctness 判断？

这只是**未来使用时的复习提示**，不是已经完成的新测试或你已经能独立答出的证据。

## 原始内容在哪里？

- [Router 阅读版 · 问题二](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103)：日常完整复习入口。
- [Playbook · 主案 IV §15–17](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L452)：全部原始数学解读、cohort 与反例。
- [C06 Findings · token CSV / cohort / replay](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L417)：日期、数据出处和阶段确认。
- [本批主张索引](CLAIMS.md)：15 条源文一致性与实验口径。

## 第二张迁移卡 · Mass 最优、策略最优与任务最优不是一回事

**先分三层目标**：

- 选块器：`same-budget mass-Oracle` 只让**保留的 FULL attention mass** 最大化。它与 Router 同样只用两个 block slot、且 local 必选；不是“可以多看几个块”。
- 执行效果：一个 block 的 mass 高，不代表 `V` 方向与 target token NLL 相符。现有 Oracle/Router Coverage 是 `0.962351/0.957631`，但 16 个特殊 mismatch replay 里 Oracle 可能让 NLL 更差。
- Support-policy：`forced-local` 在 query 跨 block 边界时防止 recency hole，但占一个 slot；冻结单层模型中 unforced NTP `1.653112`，forced `1.656358`。**特定 checkpoint、top_k=2、block16 的经验判断，不是取消 local 的一般法则。**

两个容易忘的反例：`N_eff` 均值2.x不代表任何 block 都只分布在2个token；Peak/Total 对 local 的总体高排名，不代表 offset0 也高（Peak/Total分别66.475%/57.262%）。

**复习答案回查**：[Playbook §18–22](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L721)；[Router 阅读版 · 问题三](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L146)。详细表不在这里复写。

## 第三张迁移卡 · 如何证明“模型学会适应执行近似”，而不是混淆两条训练曲线？

```text
共同 step20k 完整状态
   ├─ FULL train 100 steps ── checkpoint A ── FULL / SPARSE paired replay
   └─ SPARSE train 100 steps ─ checkpoint B ── FULL / SPARSE paired replay
                                           ↑ 同一权重、同一 held-out
```

- **同权重 gap**：A 的 SPARSE−FULL NTP gap `+0.013903`；B 为 `+0.004663`，降低66.46%。这才是被支持的短程 adaptation 证据。两个 branch 训练时的实际模式 loss gap 混合了不同权重和 execution。
- **endpoint drift != temporal churn**：要知道 support 有无频繁来回切换，必须固定 row 身份、跨 checkpoint 追踪相邻 transitions 与严格 A→B→A。重新从20k开始的5-step轨迹表明 SPARSE endpoint drift 较大，累计 ABA 反而较小。
- **只得到弱结论**：没有观察到阻塞 C06 的单层、100步、单seed病态；未推导出长期 SPARSE 更好、多层安全或 GPU 加速。原 C06-D 使用同一 A4000 串行做短程控制实验，不是当前重新执行。

**复习答案回查**：[Playbook §23](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L861)；[Router 阅读版 · 问题四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L177)。

## W05 去重和用户验收边界

三张候选卡统一保留最小迁移机制：**目标不同、权重不同、时间不同**。已有 Router 阅读版已经完整覆盖 C06 的主叙事，因此 W90 不应把本页整体粘贴成又一份主题总结；优先合入可迁移机制或在 Review 中添加链接。

目前能凭历史源码/文本证明这些分析曾完成，却不能凭 `learner review` 字样保证用户今天还能无提示回答。因此标 `learner_retention=UNCONFIRMED`；是否值得继续保留三张卡由用户在手机验收稿中判断。

