# W04 · 最终 Review：Router 学习性与 KL 平台的判别

> **先说清楚实验在研究什么**：Index 负责给注意力可能读取的位置打分；Main 真正计算注意力。我们曾给 Index 一项额外训练误差，要求它模仿 Main 的注意力概率（Routing-KL）。但实验中 Index 参数仍在改变，这项误差却长时间停在约 0.205。本稿的目标是追问**为什么不继续改善、什么实验才能排除一种解释**，而不是直接断言“模型没学会”。
>
> **遵守 W04 dispatch 的窄范围**：C06-A/B/B2.5；先问现象与竞争解释，再看能改变判断的实验。既有 [Router 阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 仍是全局主教材；这里仅沉淀两项独有的研究判断。原始运行证据未重新计算，个人延迟掌握未知。

## 1. 观察到什么？不要过早给平台命名

联合训练（R0）的 LM 验证损失与 Routing-KL 逐步分离。竞争解释至少有四类：**梯度或 optimizer 接线错误、moving teacher、数据与评价目标不同、当前共享参数化函数的拟合约束**。首先排除实现故障，最后才讨论容量。

## 2. 竞争解释怎样逐一收窄？

| 初始解释 | 判别操作 | 实际观察 | 能否排除 |
|---|---|---|---|
| Index 根本不更新 | 验证 Q/K gradient、optimizer groups 与参数位移 | Index 有梯度且真实位移 | 排除“完全未更新”，不代表目标已改善 |
| Main teacher 一直动 | 冻结 Main、只训 Index（R1/R2） | Teacher 固定，KL 仍无法在全数据上继续充分下降 | moving teacher 不是**唯一**根因 |
| 提高 LR 就会解决 | R3 fixed32+10×，R4 正式 matched fixed32+1× | 两者都停在约 0.205；1×略稳、略低 | R3 同时改过数据流和 LR，不能单独归因；正式 matched 才能隔离 LR |
| Router 完全不具备拟合能力 | R6 的 fixed8 小目标；R4 的固定池前5k | 小目标 KL 可约 0.1135；R4 同池前5k 约 0.245289→0.204803 | 排除“完全不能学”；**不能**拿 8 条 KL 直接与 full32 排名 |
| 是 Adam 更新尺度/seed/精度卡住 | R5 0.1× decay；R7 换 seed；R8 full-pool32 轮转8；FP32 固权 replay | 微调路径没有实质解除 full32 的平台 | 只能削弱通常优化解释；FP32 replay ≠ 全 FP32 训练；R5 非安全停止 |

相关源文：[C06 Findings：固定池函数审计](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)；[收口判定](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)；[原实验账本](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085)。

## 3. 关键的机制学习：参数更新不等于函数改善

将学习进度拆成四层：

```text
optimizer 更新参数
   ↓
有效算子变化（例如 M_h = Wq_hᵀ Wk）
   ↓
实际 logits / probability 变化（centering、JS）
   ↓
每 row KL 增减与 full-pool mean KL
```

R4 固定同一 32×128 数据池、teacher 精确不变，初期 KL **0.245289→0.204803**，说明学习真实发生。后期有效算子仍有位移，但 centered logits 相邻变化很小；改好与改坏的 row 近乎各半，平均 KL 不再明显前进。因此**参数层持续走动，却不能证明函数层持续沿目标改善**。这比“loss 不降所以梯度坏了”更值得迁移到其它优化任务。[[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)]

## 4. 第二个机制：反事实必须守住同一个 measured objective

- `R3 vs R4`：先固定 source checkpoint、相同 **fixed32 pool**、模型/冻结策略、评价 dtype、训练窗口，再只让 LR 不同；否则混合了 LR 与数据流。
- `R6 fixed8 vs R4 full32`：两条曲线损失的被测样本集合不同；“0.1135 比 0.205 小”并不是模型的同目标进步证据。
- `R8 rotating 4×8`：虽然最终覆盖同一个32样本池，但每次 optimizer step 的样本分布不同。**轮转 train KL** 不是 **full-pool KL**；必须重算相同 full32 目标，再区分 `optimizer steps` 与 `pool passes`。
- `R5`：非安全停止，只有定期 checkpoint 的历史证据，不能说它保存了正常 final。

历史 full-pool 最后窗口均值：R8 **0.2047953264**、R4 formal **0.2047993**，差异极小，不足以宣称 rotating microbatch 打破平台。它支持**当前模型/teacher-target 组合存在非零拟合下限**这一工作假说，但不能证明 `didx=16` 是唯一原因，也不能直接推广到下游 token 任务。[[原文](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)]

## 5. 保留的结论边界

**可说**：Index 有局部拟合能力；当前 full32 frozen-Main 目标在尝试若干常见优化路径后仍有稳定平台；函数审计呈现 error redistribution。**不可说**：参数没有更新、BF16 一定造成平台、仅 didx16 导致平台、已有完整 GPU 重跑、Router 的 KL 就是最终 token task 质量。

**不纳入 W04**：C06-C 的 token/Oracle/forced-local，以及 C07 多层切换，这些有独立所有权。更深入的证据仍归 [Router 全章阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 与 [W04 CLAIMS](CLAIMS.md)。

## 自主恢复（先答，再回原文）

1. 固定 teacher、optimizer 真在更新、KL 仍平台：你至少还需分辨哪两层变化？怎样测？
2. R6 在 8 样本上 KL 更低，为何不能说比 R4 的 32 样本更好？最小公平复验是什么？
3. 如果换 LR/seed/microbatch 后都接近平台，能否断言某个特定共享 K 结构是唯一瓶颈？还缺什么判别？

**W04 QA 仅认证“学习材料与源文吻合”**。未恢复的原 runs 和 Codex 会话仍留给统一的 W09 本地只读任务，用户验收待定。
