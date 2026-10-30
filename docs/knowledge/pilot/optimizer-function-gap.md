# Router：参数优化、函数拟合与联合目标平台

**核心命题（source-reported experimental diagnosis）**：`optimizer.step()` 真实改变 Index 参数，并不意味着它正在降低当前全部 row 的 Routing-KL；参数空间、有效 score 函数和概率分布上的学习速率可能不同。

## 因果判别，不是调参故事

1. **接线**：Index Q/K 梯度、参数位移正常，Main 可冻结，排除“根本没训练”；冻结 teacher 后 KL 仍平台，排除 moving teacher 是唯一解释。
2. **局部学习**：固定 32×128 batch 出现 train/held-out 分离，但 train KL 停在约 0.205；8×128 子集可降至约 0.1135，说明少量局部目标存在更易拟合的路径。
3. **函数层**：有效双线性矩阵 `M_h=Wq_hᵀWk` 明显改变；早期更新改善很多，后期 row-KL 改善和恶化近半，聚合净改善几乎没有。这不是权重恒定，也不是每个 row 都完全静止。
4. **竞争解释**：matched LR、0.1× decay、固定权重 FP32 replay 和原 32 条上的 rotating-mb8 均未突破共同平台。不能由此唯一断言 `didx=16` 是容量下限：共享 K、低秩和 teacher 多 Q-head 平均分布都可能限制联合函数族。

**重要反例**：student entropy 下降、top-1 mass 增加不等于 KL 降低；分布更尖却错对 key，KL 仍会恶化。

**层位置是一个真实混杂维度**：C06 首次固定池平台只在 layer1 被观察到；配对的 layer0 FULL-only 训练却有明显不同的 KL 动态和 Q-head teacher disagreement。详见 [层位置与 GQA Teacher 混合](layer-position-teacher-mixture.md)，不能把 layer1 的平台写成所有层共有的参数化定律。

**关系**：是否需要继续优化 Router 应由真正 [Routing 的功能证据](routing-evidence.md) 决定；不能把内部 KL 目标直接等同于 [NTP 结果](routing-evidence.md)；其输入与 selected support 合同见 [Support](support.md)。

**来源**：[Router 探案主案 I–III](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L109)（`source-reported experiment`）；[同池 batch/precision/optimizer 判别](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L339)（`source-reported experiment`）；[七案索引](../../course_context/P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)（复习导航，不是原始实验）。
