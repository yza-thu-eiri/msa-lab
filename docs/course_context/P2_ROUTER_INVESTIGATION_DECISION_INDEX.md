# P2 Router 调查：七个决策问题与证据分界（Archive 导航）

> 首次整理：2026-10-30；**基于原始调查留档逐案核对**，非重新运行实验。原始材料：[Router 探案查账版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md) 和 [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md)。保留原文，不压缩覆盖。此文件是**跨来源证据导航和复习桥梁**，不成为新的 Gate 判断权威。

## 最重要的因果链

```text
Index 有参数更新 → 固定 teacher 后仍有 KL 平台
→ 局部样本能拟合、全部 rows 联合目标仍受限
→ KL / coverage 并不能替代 logits 与 NTP 后果
→ mass-Oracle 并不是 NTP Oracle
→ 静态 sparse gap 可能被短程训练吸收
→ 两层传播与 schedule 必须比较同一质量口径下的累计成本
```

## 七案决策卡

### I. 先排接线，而不是立即改 Router 结构

**触发与竞争解释**：联合训练 Main 的 held-out LM loss 在 step 16,500 附近最小，但 Routing-KL 此后升至约 0.3546；可能是 Index 没更新、teacher 在移动、优化不良、表达受限。

**判别实验与读数**：B2 的 FULL-only 联合训练中，Index Q/K 梯度与参数位移均非零；B2.5 从 B2 step-20k 权重另启 frozen-Main / Index-only 实验，10-step smoke 观察到 Main tensor 不变而 Index Q/K 移动。此后正式 1× changing-batch 试验的 held-out KL 仍约 0.244，没有持续净下降。

**结论（不是泛化定律）**：“没梯度/没更新”被排除；moving teacher 可以加剧困难，但不是平台的唯一解释。**梯度存在只是接线证据，不是学会 teacher 的证据。**

**证据边界**：冻结 teacher 和 Index 投影后的训练范围；不能用单次下降推出 generalization。

回查：[主案 I §§1–3](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L109)。

### II. 区分局部拟合能力与全局多 row 平台

**触发与竞争解释**：固定 batch 可否过拟合？若不能，问题是否出在参数不动、双线性分解抵消、每个 row 的优化都停止？

**判别实验与读数**：固定 `32×128` batch +10× LR 产生 train/held-out 分离，但 train KL 稳在约 0.205；matched 1× 也在约 0.2048。有效算子 `M_h=Wq_hᵀWk` 随训练大幅变化，5k 后不同 row 的改善/恶化约各一半，均值变化远小于绝对变化。

**结论（不是泛化定律）**：Index 并非完全学不会，参数与有效矩阵也未停止变化；主要是当前训练目标的多 row 误差重分配，不能断言每个 row 无变化。

**证据边界**：10× probe 同时改了 LR 和采样方式，不能当单因素结论；`didx=16` 容量下限、共享 K、目标函数结构仍纠缠。

回查：[主案 II §§4–9](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L169)。

### III. 逐一排除常规优化/精度解释

**触发与竞争解释**：固定池 KL 地板是否只是 LR 太大、BF16、随机初始化、batch 结构造成？

**判别实验与读数**：后期 0.1× LR：末窗 0.2047993→0.2047722，约 0.013% 的微弱变化，且未呈持续下降；固定权重 FP32 Index 重放没有揭示大幅隐藏改善；缩到 8 条固定样本 KL 可至约 0.1135；保留全 32 条但循环 mb8 的 full-pool 末窗均值 0.2047953，约等于 formal batch32 0.2047993。

**结论（不是泛化定律）**：“只需调 LR / 前向精度 / 微批处理就能解决 full-pool 平台”缺乏支持；局部拟合与共同满足很多 row 的难度明显不同。

**证据边界**：没有完整 FP32 重新训练或将 didx、K sharing、teacher target 单独改变的因果实验；一次 LR-decay run 非确认的安全停止，不能为它补造最终 checkpoint。

回查：[主案 III §§10–14](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L339)。

### IV. 从代理指标走到功能后果

**触发与竞争解释**：Routing-KL 不完美是否等于 sparse NTP 失败？

**判别实验与读数**：固定 layer1 step50k，同一 held-out 的 83,616 sparse-active positions：attention mass loss 均值 4.24%、中位 1.29%；误差经过 block 传播到 centered logits；token mean NTP gap 为 +0.01506，中位约 0；3,951 次 top-1 改变，对应 correct→wrong 1,175、wrong→correct 691。

**结论（不是泛化定律）**：中间扰动真实存在，但大小与 token NLL 的秩相关很弱；NLL 等于 logsumexp 差减 target-logit 差，许多变化在 target 方向抵消。净 accuracy 隐藏了双向迁移。

**证据边界**：单 checkpoint、单层、BF16 与选定 held-out population；不能称内部误差全无害，也不能推出深层表现。

回查：[主案 IV §15](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L460)。

### V. 选错 block、预算和 forced-local 各负责什么？

**触发与竞争解释**：Router 的自然 mismatch 是不是主要缺陷？Local 强制入选是不是已验证的 guardrail？

**判别实验与读数**：同预算 `top_k=2`：Router/保留概率质量 Oracle coverage 为 0.9576/0.9624，非 local 精确一致率 94.45%；16 个 odd support mismatch 做 Oracle replay，mass 更多并未保证 NTP 更好。Local top2 在 offset0 显著低；forced-local 实际影响约 5.598% active tokens。离线 forced/unforced 的 NTP 为 1.656358/1.653112（FULL 1.641291）。

**结论（不是泛化定律）**：结构护栏的 recency-hole 动机成立，但在该 frozen checkpoint 均值上，额外牺牲一个 nonlocal slot 的机会成本更大；mass-Oracle 不是 task NLL Oracle。

**证据边界**：不把 forced-local 的离线反事实外推到 SPARSE-trained 权重或长序列；legal fault 退为可选 stress probe 不是永远没价值。

回查：[主案 V §§18–22](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L721)。

### VI. 静态 gap 与真实训练适应不可混写

**触发与竞争解释**：FULL→SPARSE 的瞬间扰动会随着训练持续放大、支撑集震荡吗？

**判别实验与读数**：从 step20k 的**同一** model/optimizer/RNG/data cursor 分叉，分别训练 100 步。对各 endpoint 同权重强制 FULL 与 SPARSE 测：execution gap 由 0.013903（FULL 权重）缩至 0.004663（SPARSE-trained 权重），约缩小 66.46%；SPARSE endpoint churn 较大，但沿途 transitions 和严格 ABA 比 FULL 更少。

**结论（不是泛化定律）**：短程训练可以吸收一部分执行近似，未见当前范围内持续恶化或 support 震荡病态。Endpoint drift、时间轨迹 ABA、BF16 support disagreement 是不同量。

**证据边界**：只有 100 步、单 seed、单层和当前 policy；这是“未见阻塞故障”，不是 SPARSE 终局全面胜出。

回查：[主案 VI §23](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L860)。

### VII. 两层传播和 schedule 的真正取舍

**触发与竞争解释**：上游切换会不会使下游 top-k 支撑集成片级联？同步切还是分层切？

**判别实验与读数**：同权重 FF/SF/FS/SS：population 7 checkpoints × 4 held-out batches；layer1 support changed-row rate 0.228%–0.488%，四状态 centered-logit interaction/FF RMS 1.068%–1.454%。共同 quality/horizon 下，SF→SS 与 FS→SS 分别需同步 SS 的 Main-pair 工作量 1.09333× / 1.46667×，quality gap 仅 -0.00043318 / -0.00016937（同精度）。

**结论（不是泛化定律）**：当前 tiny 双层模型未见广泛下游 support 级联；同步短程恢复快，分层等待换来的微小质量差不足抵额外计算；**不引入在线 controller**。

**证据边界**：GPU 实验是 BF16 冻结横截面，不是同 cadence held-out recovery time series；FP32/BF16 eval 混用曾导致微小排名反转。深层是否级联仍开放。

回查：[主案 VII §24](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L945)。
## 三个不能合并的概念

1. **训练接线 vs 函数拟合**：参数动、梯度存在只能排除 disconnected optimizer；能否同时拟合多 row teacher distribution 是另一问题。
2. **中间失真 vs NTP/accuracy**：Prob mass、hidden/logit 误差、target NLL、top-1 是不同映射；BF16 的低-margin tie 是离散决策风险，但不能把所有 KL 平台归到 BF16。
3. **静态扰动 vs 动态适应 vs 规模外推**：同一 checkpoint 的 paired replay、两个不同训练终点的 endpoint、数层/多 token population 统计均非相同证据。P2 只证明当前 tiny/two-layer 范围；P3/P4 的 kernel、长上下文和深层训练仍要独立测。

## 当时明确出现的 learner 设计纠正

- C07 要求两层都是双路径 MSA，FF/SF/FS/SS 是同一个模型的不同 execution **states**，并非四种结构。参见 [C07 讨论留档](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53)。
- 收益应按 **time/compute to final SS convergence** 判断，不是仅按切换一层的 per-step 节省。参见 [C07 成本口径纠正](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89)。
- 必须区分 offline hindsight Oracle 与 online 仅依赖历史的部署策略，不能把借用未来信息的上界当真实在线收益。参见 [C07 Oracle/Online 分界](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L125)。
- 真实“恢复”若要证明泛化，未来实验需要可对齐的 train 和 held-out cadence；本次 population 复核只是横截面而非 recovery time series。参见 [C07 后期纠正](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)。

**学习状态边界**：这是有来源记录的**历史学员决策和疑问**，不证明今日无提示掌握；应在 P3/P4 的真实自然消费者处检查，而不是重新给 P2 安排一轮完整课程。
