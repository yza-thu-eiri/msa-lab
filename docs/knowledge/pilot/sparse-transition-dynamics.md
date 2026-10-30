# FULL→SPARSE：静态差异、训练适应和多层传播

**核心命题（source-reported paired experiments）**：同一权重上的 FULL/SPARSE execution gap，不等于经过 sparse 训练后的新函数差距；两层联动是否值得分阶段切换，必须比较**共同目标质量下的累计成本**而不是一次 jump。

## 把三类实验严格分开

**静态 paired replay**：冻结同一 checkpoint，在相同 held-out stream 上强制 FULL/SPARSE，测的是 execution 近似误差；无法识别 optimizer 后续能否适应。

**动态 intervention**：C06 从相同 step20k model、optimizer、scheduler、RNG/data cursor 分叉，100 步后在各自权重上再次作 paired execution。FULL 分支的执行 gap +0.013903，SPARSE 分支 +0.004663，缩小约 66.46%。SPARSE endpoint support drift 更大，但逐五步记录的 transitions/严格 ABA 反而更少；所以 endpoint distance **不是** support 振荡。

**两层四状态**：FF/SF/FS/SS 均是同一 dual-MSA 的不同 mode，而非不同模型。构造 `I=SS-SF-FS+FF` 检查层间非加性；C07 在 7 checkpoint × 4 batch 冻结 held-out 回放中，layer1 support changed-row rate 仅 0.228%–0.488%，centered-logit interaction/FF RMS 为 1.068%–1.454%。存在真实连续误差，却未见该两层模型的大范围 top-k 级联。

## 训练 schedule 的判断尺度

同步 FF→SS 产生的瞬时冲击较大，但短期恢复快；在同一 FP32 口径与比较 horizon 下，SF→SS 的微小 held-out gap 优势 -0.00043318 需多付 1.09333× Main pair work，FS→SS 的 -0.00016937 需多付 1.46667×。**这些极小的 quality delta 不构成已证明的净收益**。之前 BF16 与 FP32 evaluator 混用甚至能改变这类小数的排名。

**深层开放问题**：这组横截面不提供 train/held-out 同频恢复曲线；只涉及当前 tiny two-layer、有限 token、单 seed。更深层、更长上下文、真实 sparse GPU kernel 的稳定性与加速必须另测。当前没有理由为了这组结果抢先实现在线 adaptive controller。

**关系**：单层为何可能先出现 gap 见 [Routing 功能证据](routing-evidence.md)；总体系统收益不能只看 Main pair 数，见 [执行成本](execution-cost.md)。FF/SF/FS/SS 的 mode ownership 接续 [Support/Execution](support.md)。

**来源**：[Router 主案 VI](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L860)（`source-reported paired experiment`）；[Router 主案 VII](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L945)（`source-reported population audit`）；[C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)（`learner design correction + evidence boundary`）。
