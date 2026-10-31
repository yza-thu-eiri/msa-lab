# KL 平台再出现：下一步测什么？

**用途**：这是一张实验诊断卡，不是第二篇 Router 综述。**先用 5 分钟完成 A 区，再看 B 区。** 原始案例取自 C06-A/B/B2.5；指标为历史文档报告，本轮未重跑。

## A. 先给出判别实验

**情境（先说明是什么在比较）**：Index 负责挑选位置，Main 负责用选中的位置计算注意力。另有一项训练误差 Routing-KL，衡量 Index 给当前这些位置的概率与 Main 的概率差距，越低代表**在这个比较范围内**越接近。现在 Index 的参数确实在不断更新，但在同一组 32 条数据上计算的 KL 仍长时间约为 **0.205**。

1. 不查看下面 B 区，**独立提出至少 3 种可能原因**。每种原因给一个“只改变一项关键条件”的对照实验；说明你希望观察哪个结果，以及该结果会削弱哪种解释。不要先看历史 R0–R8 的答案。
2. R3 固定重复 32×128、LR 10×，train KL≈0.205、held-out≈0.288；R4 formal 在**同一完整池**用 1× 仍平台。哪个比较才隔离 LR？能排除什么，不能排除什么？
3. R6 的 **8 条**目标 KL≈0.1135、R8 **32 条池轮转 microbatch8** full-pool KL≈0.204795。哪些数可以与 formal 32 条的≈0.2047993并列？为什么当前子组的 train KL 不够？
4. 当参数、有效双线性算子与总 KL 不同步时，你会沿哪几个观测层逐级查？说出“所有 row 都没变”可能错在哪里。

## B. 作答后核对：小型判别树

```text
KL 平台 / held-out 变差
 ├─ 无梯度或 optimizer owner 错？ → 先修训练接线
 └─ Q/K 梯度和更新正常
     ├─ 冻结 Main 后不再平台？ → moving teacher 有解释力
     └─ 冻结后仍平台 → moving teacher 不是唯一原因
         ├─ 固定小池不能局部拟合？ → 优化/能力尚未分开
         └─ 固定池出现 train/held-out 分离
             ├─ matched 1×/10× 同池目标不同？ → 查 LR 效果
             └─ 同池都≈0.205 → LR 不足以解释地板
                 └─ 查有效算子 → logits/prob → 每行 KL
                    → 聚合 mean：是函数停滞还是 row 抵消？
```

| 误判 | 对应反例与判别 |
|---|---|
| “Index 没学” | R0 梯度/位移非零；R2 冻 Main 后仍难下降；R3 可在固定池形成 train/held-out 分离，因此不是全无拟合能力 |
| “R3 证明高 LR 更好” | R2→R3 **同时改数据流和 LR**，不可归 LR；R3↔R4 formal 才是 same source/fixed32 的 matched LR 对照。1× 末窗略优、更平滑，未消平台 |
| “8 条更低说明 32 条也解决了” | R6/32 条并非同一 objective；R8 保留32条评价域，仍近0.205。还需区分 optimizer steps 与 pool passes |
| “有参数更新就有实质函数改善” | 看 `Q/K weights → M_h=Wq_hᵀWk → centered logits/student probabilities → row KL → mean KL`。历史后期有效算子仍变，但 logits/JS 仅微变，row 得失近 50/50 |
| “平台证明 didx=16 必然不够” | 共享 K、teacher GQA probability-mixture、Index 维度等尚未单因素拆开；先确定下游任务是否值得继续投入 |

**恢复出的行动规则**：当 full-pool 指标不再改善时，**先找到能改变判断的下一项对照**，而不是继续延长训练或背 R0–R8 的终点表。

**证据边界**：FP32 固定权重 replay≠FP32 training；R5 0.1× decay 非安全停止；历史 R3 配置 seed 与 generator seed 的关系可由当前代码解释，但**原 run config 未取得**；不声称已证个人跨周掌握。

查源：[C06 Findings §B2/B2.5](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L115) · [Playbook §实验判别](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L154) · [已有 Router 阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66)。
