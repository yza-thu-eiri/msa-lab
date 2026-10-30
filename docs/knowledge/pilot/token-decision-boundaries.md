# Token NLL、Top-1 与 BF16：三种不同的判定

**核心命题（math + source-reported token audit）**：一个 token 的 NLL 变好，并不保证其 top-1 correctness 保持正确；NLL 变差也不意味着 top-1 一定变错。有限精度下的 exact tie 会改变 argmax 的离散结果，但不等于全部差异都是数值 bug。

## 恢复数学因果模型

- `NLL(y)=logsumexp(logits)-logits[y]`：对应 target 的**完整 vocabulary 归一化概率**。Sparse−Full 的 `ΔNLL=Δlogsumexp−Δtarget_logit`。
- `top-1 correct` 取决于 target 与**最高非 target** logit 的排名；即使 target 概率上升，某个竞争者上升得更多，也可能由正确变错误。
- centered-logit RMS、attention mass loss、output KL 观察的是不同对象。分布整体扰动小，也可能让本来概率很低的目标字符 NLL 发生明显变化。

## C06 的四个预定义 cohort（历史来源报告）

在 layer1 step-50k、83,616 个 sparse-active token 的同权重 FULL/SPARSE 记录中，先冻结总体阈值，再定义 A（大内部/小 NTP）、B（小内部/大 NTP）、C（correct→wrong）、D（wrong→correct）；组间允许少量重叠。

| Cohort | 数量 | 关键观察 | 如何解释 |
|---|---:|---|---|
| A | 2,021 | FULL target probability 中位 99.29%；大 logits relative RMS、NTP 差很小 | target 与归一化项可一起变化，NLL 中抵消 |
| B | 112 | FULL target probability 中位 1.79%；整体 output KL 很小，但绝对 NTP gap 中位 0.1773 | 低概率 target 的对数变化可能较大；全组仍 wrong→wrong |
| C | 1,175 | correct→wrong；其中 30 个 NLL 反而改善 | target 概率虽升，最高竞争者可以上升更多 |
| D | 691 | wrong→correct；其中 28 个 NLL 反而恶化 | target 概率虽降，原最高竞争者可以下降更多 |

58 个特殊翻转已在历史源里全部回放，不是随意挑例。odd C 中只有 5/30 是严格正到负 margin，odd D 中只有 18/28 严格负到正；其余部分触及 BF16 下的 exact zero margin，使 `argmax` 的 token ID tie-breaking 参与决定。**不能把全部 3,951 次 top-1 改变归因于 BF16**，也不能据此推断任意高精度 Kernel 会产生完全相同的离散翻转。

## 对 GPU Kernel parity 的实际意义

如果以后 P3 比较两个 Kernel 的输出，应分别检验：(1) tensor/logit 数值误差；(2) target NLL 或相应分布误差；(3) 严格 margin crossing / exact ties 引起的 top-1 变化。低 margin 的少量 argmax 改变，需要先确认 dtype、累加顺序、margin、数学正确性容差，**不可以单凭 changed top-1 宣告 Kernel 错误**。

**关联**：[Routing 功能证据](routing-evidence.md)、[稀疏成本模型](execution-cost.md)、[切换与训练适应](sparse-transition-dynamics.md)。

**来源**：[Router 查账版 §16–17](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L573)（`source-reported token audit`）；[C06 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L462)（交叉记录）；[原有 Router 阅读版](../../learning/MSA_ROUTER_REVIEW_GUIDE.md)（复习材料，不是新的实测）。
