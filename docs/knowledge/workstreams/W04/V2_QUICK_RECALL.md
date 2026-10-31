# KL 卡在平台上：下一次应该测什么？

**训练诊断用的短恢复卡**。当 Router Routing-KL 停在约 0.205、但参数和梯度还在动时，我们想恢复的是**选实验的能力**，不是记住 R0–R8 的终点。第一次复习请先回答 A 区，之后再看 B 区核对。这里的历史读数均来自 C06 文档，未重新运行原始 GPU 实验。

## A. 先独立判断（建议遮住 B 区，约 5–8 分钟）

**情境**：一条 joint run 的 held-out Routing-KL 越来越差；你检查到 Index Q/K 梯度非零、参数确实移动。冻结 Main、改为 Index-only 后，KL 不再跟随 teacher 漂移，但长期仍停在非零值。

1. **列出三种仍可能的竞争解释**。对每种写出最窄的测试：固定什么，只改什么，观察哪个变量？不要直接回答“增加 Index dimension”。
2. **R3 固定 32×128、10× LR 的 train KL 降到约 0.205，held-out 约 0.288；R4 formal 的 1× 同池也停在约 0.205。** 哪个对照真正隔离了 LR？能排除哪种“LR 是唯一原因”的解释，又不能排除什么？
3. **R6 8 条样本能到约 0.1135；R8 用完整 32 条池、四组 8 条轮转更新，full-pool KL 仍约 0.2048。** 这两条数据谁能与 R4 的 full-pool 目标直接比较？为什么轮转子组 train KL 不能冒充完整池读数？
4. **参数持续移动，但总 KL 几乎不变。** 你需要按哪四层观察对象依次检查，才可能区分“参数空间漂移”“函数仍在变化”“不同 row 在互相抵消”？

## B. 完成上面的判断后再核对：诊断树

```text
观察：held-out KL 不降 / full-pool KL ≈ plateau
  │
  ├─ Index 有梯度、在 optimizer 内、权重有位移吗？
  │    否 → 排查梯度/参数组/训练接线（先别谈容量）
  │    是
  │     ↓
  ├─ 冻结 Main/teacher 后 KL 是否继续出现平台？
  │    否 → moving teacher/数据流追踪成为主要嫌疑
  │    是 → moving teacher 不能单独解释
  │     ↓
  ├─ 重复固定池能否出现 train / held-out 分离？
  │    否 → 局部可拟合能力与优化方法仍未分清
  │    是 → 有局部学习能力，不是“Router 完全学不会”
  │     ↓
  ├─ 同源、同32条池、同评价域，只改 LR 能突破吗？
  │    是 → 进一步辨识 LR 是否真是主因
  │    否 → 常规 LR 解释不足（但不是容量定理）
  │     ↓
  └─ 权重/有效算子/输出分布/逐 row KL 哪些真在变化？
       参数在走 + 函数输出微变 + row 好坏抵消
       → 当前是联合目标折中，考虑目标结构/表达族的
         新判别；先问下游功能后果是否值得重开
```

这是**未来遇到类似现象的排查顺序**，不是历史实验按严格二选一实现过的在线决策树。

### 判断 A1：竞争解释如何缩小

| 解释 | 最小判别方法 | 历史观察支持什么 |
|---|---|---|
| **G：接线问题**——没梯度/不更新 | 检查 Index Q/K gradient、optimizer ownership、parameter delta | R0/B2 的梯度与位移非零；不能把 KL 上升说成训练没执行 |
| **T：moving teacher**——Main 追不上 | 冻结 Main，Index-only，同源 eval 读 held-out KL | R2 仍在约 0.244 附近停滞；移动 teacher 不是唯一解释 |
| **O：普通优化路径不适合**——LR、batch、BF16、初始化 | 同源固定 32×128 pool、match 训练步骤与评价口径；1× vs 10×，另做固定权重 FP32 replay | LR 降低只改善波动/末窗，未消除全池平台；FP32 replay 不是 FP32 重训练 |
| **E：共享表达/目标折中**——Index/teacher 函数族限制 | 固定 teacher、逐 row KL 与 score/probability 对比；未来如有任务价值再单因素改变 Index 宽度/shared K/teacher 定义 | 现有证据增强嫌疑，但未唯一证明 `didx=16` 是硬下限 |

来源： [C06 Findings joint/frozen](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L115)、[C06 Findings fixed function audit](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)、[Playbook 判别假设](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L154)。

### 判断 A2–A3：比较对象必须相同

- **R3 vs R2**：不仅 LR 变了，数据流也从 changing batch 变为固定重复池，**不是 LR 的单因素对照**。**R3 vs R4 formal** 才以同一 32×128 池、相同 source/teacher、不同 LR 为核心比较；正式 R4 与提前启动的 R4-pre 也不能拼成一条 run。
- **R6 vs R4**：8 条数据的目标与 32 条池不是同一个 objective。R6 更低只能支持“小池更容易拟合”，不能直接推断 full-pool 地板降低。
- **R8 vs R4**：R8 仍覆盖完整 32 条池，故可以看相同 full-pool KL；但每次 Adam 只用一个 8 条子组，训练日志中的当前子组 KL 不能充当 full-pool 评价。还要明确 optimizer steps 与 pool passes 不是同一个预算。
- **R5**：0.1× decay 带来约 **0.013%** 的小改善，历史结束不是正常安全停止；也不能拿固定权重 FP32 replay 当完整 FP32 train。

来源：[C06 fixed-batch comparison](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L189)、[C06 rotating-microbatch](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L250)、[Playbook optimization path](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L339)。

### 判断 A4：四个不同的观测层

```text
权重 Q/K 的变化
   → 有效双线性映射 M_h = (Wq_h)^T Wk 的变化
   → score / centered logits / student probability 的变化
   → 每 row KL 的正负变化、最后才是 mean KL
```

固定池函数审计中，最初 5k 是明显改善区间；后续即使有效算子 `M_h` 继续变化，输出的相邻 JS 很小，row 改善与恶化接近 50/50，mean KL 仍停在约 0.205。这里应总结为**目标上的折中**，不是“权重不动”或“每个 row 都不动”；也不能据此在未控制 didx/shared K/teacher 结构时宣布唯一容量原因。来源：[C06 function audit](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L232)、[Playbook 参数/函数层](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L224)。

## 给未来研究的收口判断

如果完整评价域仍平台，**先检查任务消费者**是否真的需要更好的 Routing-KL；仅“数字不为零”不构成继续大量 GPU 试验的理由。后续关于 Coverage/NTP/forced-local 的验证属于另一任务，详见[已有 Router 阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66)，此卡不复制那些结论。

**仍未确认**：原机 R0–R8 的原始 `metrics.jsonl`、配置、历史 R3 实际 seed 状态，和用户跨周无提示掌握。当前 engine 的 `train_cfg.seed+1` 能解释配置/生成器 seed 的两种口径，**不是本轮重新读取 R3 run config 的证据**。详见本包 [SOURCES](SOURCES.md) 与 [LOCAL_EVIDENCE_FOLLOWUP](LOCAL_EVIDENCE_FOLLOWUP.md)。
