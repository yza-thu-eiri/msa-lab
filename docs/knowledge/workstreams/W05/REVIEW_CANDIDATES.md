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

**暂缓项**：尚未阅读该领域完整 GPT 原始对话；不能据历史 Findings 的 learner review 句子判定现在的掌握程度。后续 Oracle/forced-local/C06-D 应继续归 W05，不把本阶段短卡悄悄扩展为完整结论。
