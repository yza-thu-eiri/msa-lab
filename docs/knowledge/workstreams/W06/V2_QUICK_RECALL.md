# 四道冷启动题：双层 MSA → 工程决策

**用法**：先在不看下一节的情况下回答四题；答不完整再读 [五章主稿](INTEGRATED_STUDY_GUIDE.md)。这里是**复习题候选**，尚未做真实延迟记忆测试。

**题目里会提到的对象（不是答案）**：模型有前后两层注意力，前层叫 layer0、后层叫 layer1；每层可以完整读取过去位置（F），也可以只读取选中位置（S）。FF、SF、FS、SS 按**前层、后层**的顺序表示两层采用哪种计算。`checkpoint` 是训练中断时保存的记录；其中除了模型权重还有下一次更新参数要用的优化器历史（如 Adam）。`support` 是注意力真正能读取的位置集合；`logits` 是最终预测各候选词时的分数。问训练成本时，需要比较整个过程而不是只看切换瞬间。下面仍由你独立判断哪些历史状态可合用、发生什么层间影响、哪种成本比较公平。

## 先独立回答（约 5 分钟）

**1. 状态/执行**：两个 C06 checkpoint 都是 step20000，为什么不能拼接 Main Adam？谁作唯一训练 authority，另一份只能迁移什么？FF→SF 与 FF→FS 各改的是哪一层的什么状态？

**2. 传播/交互**：同权重四态回放时，layer1 support 完全不变，但输入、logits 变化，是否矛盾？写出 `I=L_SS−L_SF−L_FS+L_FF`；它为何不直接等于误差放大？

**3. 策略/成本**：FS→SS 第二次切换 jump 比 SF→SS 小，能说 FS 更划算吗？给出同步和逐层到共同质量 Q 的总成本式，说明 comparator、horizon、dtype 与成本口径。

**4. 证据/Gate**：28/28 frozen population audit 和每5步 paired-train trajectory 能否证明 held-out 长期恢复速度？缺什么？当前同步切换默认的适用范围与重开条件是什么？

## 答完再核对（每题只检查关键前提）

| 题 | 必须恢复的判断 | 不可偷换 |
|---|---|---|
| 1 | layer1 管 Main/Adam/RNG/data；layer0 仅移植 Index **weights**。四态是同一 dual-MSA 的 per-layer execution modes | 相同 step≠同 optimizer trajectory |
| 2 | FF→SF 上游，FF→FS 下游局部，SF→SS 扰动输入上的局部；连续传播可不翻 top-k，I 衡量非加性 | support 稳定≠无传播；I≠必然放大 |
| 3 | `C_sync=N_SS×c_SS`；`C_FS=N_FS×c_FS+N_after×c_SS`。中间态和监控开销全计，按同 checkpoint/目标 Q、同 horizon/dtype 比 | 小 jump≠总成本低；Main pairs≠GPU wall-time |
| 4 | population 是冻结横截面，train 是短轨迹；缺同 cadence held-out 恢复和最终稳定 Q。同步仅为 tiny 两层默认 | 非 online 最优、非深层结论、非生产 Kernel |

**一眼验证反例**：FS 第二跳 **0.002788** 小于 SF **0.008180**，但 FS 中间态 mean gap **0.008459** 大于 SF **0.001733**。这是为什么只看 spike 会误判。

**原始边界**：来源报告 28/28 audit 最终完成（早期 SIGILL 是中途状态）；FP32/BF16 eval 不可混排；没有重跑本地 GPU/原始日志。来源：[C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215) · [最终 population](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389) · [Gate](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1)。
