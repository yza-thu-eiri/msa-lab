# W06 专题二：如何公平比较 FULL→SPARSE 动态切换策略

> 这份材料整理 **C07 的实验设计推理**，而非再次陈述谁的 loss 小一点。目标是让下一次遇到 schedule/训练加速问题时，可以自己给出同源、同目标、同口径的可审计实验。下列数据都是历史文档记载，并未重新运行。

## 1. 先写决策，再列对照：究竟跟谁比？

两个 layer 都可以 FULL/SPARSE；从共同 dual-FF training anchor 出发，研究三个**候选切换方案**，另设不切换的自然训练 control：

| arm | 路径 | 实验角色 | 为什么重要 |
|---|---|---|---|
| `FF→FF` | 一直保持 FF | **训练趋势对照** | 排除自然 overfit/持续学习导致的 loss 改变，不是第四个切换政策 |
| `FF→SS` | 两层同步切 | 决策基准（immediate sync） | 要回答“现在就都切”需付出的全部恢复代价 |
| `FF→SF→SS` | layer0 先切（上游） | sequential alternative | 测上游先切能否缓冲后续影响 |
| `FF→FS→SS` | layer1 先切（下游） | 另一种 sequential alternative | 两层模型中仅剩的另一种次序 |

**比较参照必须固定**。如果把逐层方案与“等中间窗口结束才同步切”比较，它可能省计算；如果与“现在同步切”比较，它反而多支付中间态 FULL 计算。设中间窗口 `W`、对应层的单步额外成本 `C_F−C_S`：相对 immediate SS，逐层支付约 `W(C_F−C_S)`；相对 delayed FF→SS，它可能节省同样的额外计算。脱离 comparator 说逐层“更省”没有意义。

原始 learner 讨论：[成本比较对象纠正](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L69)、[time-to-final-convergence 修订](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89)、[四条路径冻结](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)。

## 2. 把估计对象分成三级，而不是只看一条 loss 曲线

**A. 瞬时函数冲击**：在某个切换 checkpoint 上，不更新权重，仅改变 mode 做 `zero-update replay`。它回答切换那一刻近似执行的损失跳变。

**B. 短窗口训练适应**：随后训练固定步数，记录 paired train loss、各层 KL/gradient 和少量 held-out endpoint。它回答在**这段训练窗口**内损失是否缩小。C07 100-step 的数据属于这一层。

**C. 真正的 final-state convergence**：在**同一个预先冻结的目标质量 Q**、持续性条件和评价精度下，从共同 anchor 训练到进入稳定 SS 平台；比较 total tokens/steps、wall time、累计 compute，以及监控/切换开销。这才是源文定义的主要最终决策量，但 **C07 没有完整实现这类长期同 cadence 的收敛时间验证**。

因此，C07 能报告同 horizon 的 quality/cost **方向性**对照，却不能通过有限 endpoint 证明“某方案对 final SS convergence 全局最省”。

来源：[最终效率指标与判定](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89)、[正式 Evidence Contract](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/task_plan.md#L56)、[100-step SS 观察边界](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L277)。

## 3. 分段累积工作量：写出共同起点到目标 Q 的总成本

以首次切换作为时间0，设 `N_X` 是该 schedule 在 mode `X` 停留的步数，`C_X` 是该 mode 的**同定义**单步成本：

```text
synchronous:   C_sync(Q) = N_SS(sync,Q) * C_SS
layer0-first:  C_SF(Q)   = N_SF * C_SF + N_SS(after SF,Q) * C_SS
layer1-first:  C_FS(Q)   = N_FS * C_FS + N_SS(after FS,Q) * C_SS

matched-FF budget:  C_FF(N_total) = N_total * C_FF
execution savings: C_FF(N_total) - C_actual
```

这里公式的 `C_SF`/ `C_FS` 同时表示 schedule 总成本和每步 mode cost，实际报告最好明确用 `Cost_schedule` 和 `cost_per_step` 两种字段，防止命名歧义；符号形式沿用原始 C07 推导。

**三个不可混用的成本层级**：

1. **Main logical pairs**：只计算 QK/AV 的相关理论工作，FF/FS/SF/SS 为 **1 / 0.674419 / 0.674419 / 0.348837**。不包括 Router/FFN，不能称整个训练成本。
2. **Whole-model forward FLOP proxy**：纳入 projections/FFN/LM head 及合同中的 logical Router，但仍不包含全部 softmax/top-k/launch/memory/backward。N=128 时 SS/FF≈**0.9812**，尽管 Main-only 节省 **65.12%**；N=512/2048 的 **0.7552/0.4304** 是 geometry extrapolation，不是当前模型跑到这个长度的实测。
3. **Operational wall-time**：真实平台和实现相关，还要计入监控 evaluation、保存/恢复和 intervention。当前 transparent sparse Reference 的 Python/gather overhead 使单步耗时**不具有未来高效 GPU Kernel 的速度代表性**。

来源：[累计成本与监控开销](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L105)、[Main pair 口径](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L266)、[Crossover/代理指标范围](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L277)。

## 4. Hindsight 的合法性与真正最优 Oracle 是两回事

原设计曾提出从大量 `SF/FS` checkpoint 分叉训练到同一目标 Q，然后求 `min_t Cost(t,Q)` 的 **offline optimal timing envelope**。这可以合法使用未来 loss 信息，**但不可以声称是部署时 online controller 已经得到的收益**。

learner 随后主动缩小实验：先完整看两条 pilot 轨迹，再每个顺序**只选一个**大致稳定的 checkpoint 继续 SS。C07 的粗规则在 task_plan 中最终具体化为：相对 FF 的 paired loss gap 至少比首次冲击**减半**、此后直到 pilot 末端**持续不越界**，绝对容差下限 **0.002**；没有持续点则保守退回 pilot 终点并标 fallback。这是后期根据 pilot 冻结的规则，**不是早期设计阶段预先知道的常数**。

实际选择记录为：
- `SF→SS`：`step20010` 作为 hindsight-stable switch；
- `FS→SS`：`step20100` 只有 endpoint 满足，属于 **fallback** 而非持久稳定点。

只对每种顺序各做一次 continuation 的结果是 **hindsight-assisted coarse estimate**，不是 `min_t` 全局最优，也没有得到在线 detector 的 timing regret。原文因此没有激活 online policy 的工程开发。

来源：[最优 Oracle 被降范围](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L125)、[stability threshold 推迟](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L153)、[最终 task-plan 规则](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/task_plan.md#L32)。

## 5. 以实际结果练习“只比较同质量口径”

| 方案 | 比较时点 / 口径 | 历史报告 | 是否足以决定最优 |
|---|---|---|---|
| `FF→SS` | 100-step paired train 与 held-out endpoint | 20 点 train gap 首 **0.019704**、末 **0.003325**；held-out FF **1.644766** vs SS **1.644956**（gap **+0.000190**） | 只说明短程恢复，不是 final convergence |
| `SF→SS` | step20100、同 FP32 held-out | 相对 sync SS gap **−0.00043318**；Main pairs **1.09333×**；whole forward proxy **1.00631×** | 质量微小，额外成本真实；未证净收益 |
| `FS→SS` | step20200、同 FP32 held-out | 相对 sync SS gap **−0.00016937**；Main pairs **1.46667×**；whole forward proxy **1.03155×** | **不同 horizon**，不能拿它与 SF 的 20100 gap 直接排名 |

对 FS 的第二次 switch，历史单批 zero-step jump **0.002788**，小于 SF 的 **0.008180**；但 FS 中间态 100 步 mean gap **0.008459**，高于 SF 的 **0.001733**。因此局部第二跳更小，并不自动支付得起前面多等待的时间与计算。

来源：[SF/FS pilot 及 zero-step](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L330)、[full schedule/precision review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)。

## 6. 数值评价版本，也是实验设计的一部分

历史 20200 checkpoint 的 `periodic` 与 `final` model tensors **exact**，但 training-loop token-stream eval **FP32**，独立 standalone eval 使用 **BF16 autocast**；该差异可达约 `5.96×10^-4`，甚至超过路径间声明的 `1e-4` 量级小优势。

因此，一次合理的 schedule comparison 需要同时锁定：
- 初始 **model/optimizer/scheduler/RNG/data cursor** 和 common anchor；
- 每个 path 的 `main_modes` / intervention manifest / global step / 数据身份；
- 同一 eval stream、**同一 dtype/autocast**、同一 loss aggregation 和共同 horizon/quality；
- 工程工作量、额外监控开销，以及是否是 **hindsight**（看未来）或 **online**（仅历史）；
- 独立从原始 JSON/CSV 重算与仅从 Findings 摘录的证据等级。

来源：[FP32/BF16 根因与范围](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)、[segment/checkpoint 合同](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)。

## 7. 该实验明确没有回答的三个问题

1. **没有**完整 `time-to-final-SS-convergence` 的同 cadence held-out 恢复曲线；每5步的 train paired probe 不能代替 held-out time series。
2. **没有**全 `t` 网格离线最优停止搜索，也没有在线策略。因此 synchronous **只能作为当前小模型默认选项**，不能提升成所有规模的定理。
3. **没有**测出生产 GPU Kernel 的实际吞吐提升；计算 proxy 说明长度/结构上的潜在经济性，但与真实 attention kernel 的带宽、launch、反向、并行度仍相隔一层。

来源：[按证据级别限定 recovery](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)、[Phase2 Gate 的未证范围](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/findings.md#L39)。

## 8. 两道需要自己推导的复习题

**题 A**：某次 `FS→SS` 的瞬时 loss jump 为零，是否能推出它比同步切换更省？请先写出 `Cost_FS(Q)` 与 `Cost_sync(Q)`，再指出有哪些变量还未知。

**题 B**：某人把 20200 的 BF16 standalone loss 与 20100 的 FP32 training-loop loss 排名，并宣布“逐层更好”。至少指出三个独立的可比性错误，并设计最少额外评价数据来修复。
