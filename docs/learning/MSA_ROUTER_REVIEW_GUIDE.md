# MSA Router 调查阅读版

> 这是一份给“几周后回来的自己”和熟悉 attention、但不了解本仓库内部命名的技术同行看的
> 快速复盘。正文只保留会改变判断的证据；实验配置、run、完整控制变量和逐 token 案例统一留在
> [《MSA Router 探案笔记（查账版）》](ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。

## 先看结论

这轮调查最初由一个异常触发：语言模型已经基本收敛，负责选取稀疏 attention block 的 Router，
其训练目标 Routing-KL 却长期停在约 `0.205`。排查最终形成五个判断：

1. **Router 确实在学习，但没有把完整数据池上的 teacher 分布拟合到接近零。** 梯度、optimizer
   接线和参数更新都正常；冻结 teacher、改变学习率、batch、初始化或用 FP32 重放，也没有消除平台。
   现有证据支持“当前目标与低维参数化组合存在拟合边界”，但不能把原因唯一归给 16 维 Index。
2. **Routing-KL 平台不等于下游任务失败。** Router 平均保留约 `95.8%` 的 FULL attention mass；
   FULL 与 SPARSE 的 token accuracy 只差 `0.579` 个百分点。不过，`4.73%` 的 token 会改变 top-1，
   说明误差确实传到最终预测，只是平均影响小、尾部影响大。
3. **forced-local 有明确动机，却没有在当前 checkpoint 上带来净收益。** block 边界处，当前 local
   block 只有很少的可见 token，因而容易被低估；强制保留它能堵住 recency hole，但也会占掉一个
   稀缺 slot。当前反事实中，不强制 local 的 Coverage 和 NTP loss 都更好。
4. **单层从 FULL 切到 SPARSE 后，模型会快速吸收近似误差。** 同权重的 FULL/SPARSE execution gap
   在 100 步内缩小 `66.46%`，没有观察到持续恶化或 support 来回震荡被放大。
5. **当前两层模型没有显示逐层切换的价值。** 同步切换瞬时冲击更大，但恢复很快；两条逐层路径
   多支付了计算，却只换来 `1e-4` 量级的最终质量差。更深模型仍可能不同，不能从两层直接外推。

一句话概括：**Router 不完美，但已经足以支撑当前 sparse 路径；真正需要继续观察的，不再是
“KL 为什么不归零”，而是更深网络中离散 support 是否发生级联，以及稀疏 kernel 能否兑现计算收益。**

## 先把系统说清楚

### 一条数据流

```text
低维 Index Q/K
-> 为历史 block 打分
-> 选出 top-k blocks（support）
-> Main attention 只在这些 block 上计算
-> attention output 经 residual stream 进入后续层
-> LM head 产生下一个 token 的分布
```

这里有两条相关但不同的 attention 路径：

- **Main attention** 是真正产生模型表示的 attention。FULL 模式查看全部 causal history；SPARSE
  模式只查看 Router 选中的 blocks。
- **Index / Router** 是一个更便宜的低维选块器。它不直接生成最终 attention output，只决定 Main
  在 SPARSE 模式下计算哪些位置。

从系统角度看，Router 的价值不是“让数学上的 KL 变成零”，而是用很少的打分计算，找到足够好的
候选位置，让昂贵的 Main attention 少做 QK 与 AV 运算。未来 kernel 要规则化执行的对象正是这些
被选中的 blocks；直接 top-k 同样是规则化选择，forced-local 不是 kernel 规则化的必要条件。

### 本文会用到的术语

| 术语 | 在本文中具体指什么 |
|---|---|
| block | 连续的一组 token；当前实验每组 16 个 token |
| support | 某个 query 最终允许 Main attention 查看哪些 blocks 的集合 |
| FULL / SPARSE | Main 查看全部 causal positions / 只查看 support 中的位置 |
| Routing-KL | Router block 分布与 FULL Main 导出的 teacher block 分布之间的 KL |
| Coverage | support 保留下来的 FULL attention probability mass 比例 |
| forced-local | 无论 Router 排名如何，都强制把 query 所在的当前 block 放入 support |
| NTP loss | next-token prediction loss，也就是正确 token 的负对数概率 |
| execution gap | 同一份权重分别跑 FULL 与 SPARSE 时的 NTP loss 差 |

## 问题一：Router 到底有没有学会？

### 为什么一开始怀疑实现错误

联合训练时，held-out LM loss 已经趋稳，Routing-KL 却继续升高。这种分离最先指向三类问题：

- Index 没有梯度，或者没有进入 optimizer；
- Main 一直变化，Router 只是在追一个 moving teacher；
- Router 能更新，但当前目标对它来说无法被充分拟合。

![联合训练中 LM 与 Routing-KL 分离](assets/router_training_diagnostic/01_joint_training_divergence.png)

### 三个判别实验改变了什么判断

| 判别实验 | 观察 | 排除 / 保留 |
|---|---|---|
| 冻结 Main，只训练 Index | Main tensor exact 不变，Index Q/K 明确移动；KL 仍平台 | 排除“没有更新”；moving teacher 不是唯一解释 |
| 缩到固定小 batch | train KL 可下降，并与 held-out 分离 | 排除“Router 完全没有学习能力” |
| 回到完整 32 条目标并改变 LR、batch、初始化、数值重放 | full-pool KL 仍稳定在约 `0.205` | 简单优化故障不再是首要嫌疑 |

更细的函数审计还显示：平台之后 Index 参数和算子仍在变化，但一些 rows 变好、另一些 rows 变差，
总体均值几乎不动。这更像“共享的低维函数在不同样本间折中”，而不是训练停住。

![平台后的函数变化审计](assets/router_training_diagnostic/05_fixed_batch_function_audit.png)

### 正确结论与边界

当前可以说：**Router 有局部拟合能力，也在持续更新，但完整数据池上的目标进入了稳定折中。**

还不能说：`didx=16` 就是唯一容量瓶颈。因为同一个低维 K 被多个 query、多个 Q head 和不同输入
共享，teacher 本身也是多头 attention 的聚合。若未来任务真的需要更好的选择质量，才值得用扩大
Index 维度、改变 teacher 聚合或增加参数自由度来拆分归因；目前下游后果不足以让它成为 gate。

数值精度也要分问题讨论：固定权重的 FP32 Index replay 没有揭示被 BF16 隐藏的大幅 KL 改善，
所以 BF16 不是当前 KL 平台的主要解释；但在 top-k 或 vocabulary argmax 的低 margin 边界上，
BF16 舍入仍可能把很小的连续差异变成离散选择变化。

## 问题二：不完美的 Router 实际伤害了什么？

Routing-KL 只衡量“分布像不像”，不直接回答“最后 token 是否更差”。真正的因果链是：

```text
Router score
-> support 是否漏掉重要 block
-> attention / residual / logits 改变
-> 正确 token 的概率和 top-1 是否改变
```

在 `83,616` 个 sparse-active prediction positions 上，完整 paired replay 得到：

| 读数 | 结果 | 含义 |
|---|---:|---|
| 平均 Mass Loss | `4.24%` | SPARSE 平均漏掉少量 FULL attention mass |
| Router Coverage | `95.7631%` | 大部分 teacher attention mass 仍被保留 |
| FULL / SPARSE accuracy | `54.988% / 54.409%` | 净下降 `0.579` percentage point |
| top-1 changed | `3,951 / 83,616 = 4.73%` | 扰动确实进入最终离散预测 |

![从 attention 误差到 token loss 的传播链](assets/router_training_diagnostic/06_layer1_token_effect_chain.png)

最重要的现象不是“差异消失”，而是**中间误差幅度与任务后果弱耦合**：Mass Loss、attention
delta、logit delta 与 token NTP gap 的 Spearman 都只有约 `0.05–0.07`。原因在于 NTP loss 只关心
正确 token 相对整个 vocabulary 的位置。很大的 hidden/logit 改变可能同时移动 target 和归一化项，
从而近似抵消；很小的改变也可能让低-margin target 跨过第一竞争者。

top-1 的迁移进一步说明为什么不能只看净 accuracy：

| FULL → SPARSE | token 数 |
|---|---:|
| correct → wrong | 1,175 |
| wrong → correct | 691 |
| 只在错误答案之间改变 | 2,085 |

因此，`4.73%` 的预测变化最终只形成 `484` 个净正确数减少。Sparse 既制造错误，也修复一部分原错误，
还会在两个错误答案之间换选项。这个结构比单一平均 loss 更能说明 robustness。

同预算的 mass-Oracle 只把 Coverage 从 `0.9576` 提到 `0.9624`，Router 选择的 non-local block 与
Oracle 有 `94.45%` 一致。更高 attention mass 甚至不保证正确 token 的 NLL 更好，因为 attention
probability 没有包含 value direction 和 LM-head 的任务敏感性。现阶段主要损失不是一个明显的
“Router 选错灾难”，而是有限 sparse budget、选择误差与下游方向共同作用。

## 问题三：forced-local 为什么合理，却没有赢？

### 它试图保护的是真问题

query 刚跨进一个新 block 时，当前 local block 只有一个 causal-visible token；到 block 末尾才有
16 个 token 可以竞争 attention mass。这导致 local block 在边界处存在**机会数偏差**：

| query 在当前 block 内的位置 | local 进入 top-2：Peak 排名 | local 进入 top-2：Total 排名 |
|---:|---:|---:|
| 0（刚跨界） | `66.475%` | `57.262%` |
| 15（block 末尾） | `99.369%` | `99.464%` |

所以 forced-local 不是毫无来由：它在 block 边界强制保留最近上下文，防止出现 recency hole。
把 local window 扩成两个 blocks 只能减弱跳变，不能消除“新 block 从一个可见 token 开始”的周期，
同时还会固定消耗更多预算。

### 它为什么在当前设置下净亏

当前 `top_k=2`。强制 local 意味着另一个 slot 才能自由选择历史 block；若 local 本来不在 top-2，
护栏就会挤掉一个 Router 认为更重要的 non-local block。固定模型和 Index score，只改变合法 support：

| 全部 sparse-active tokens | forced-local | unforced top-2 |
|---|---:|---:|
| Coverage | `0.957631` | `0.961279` |
| NTP loss | `1.656358` | `1.653112` |

unforced 的平均 NTP loss 低 `0.003246`。结论不是“recency 不重要”，而是：**在这个单层、block16、
top-k=2、FULL-trained checkpoint 上，forced-local 避免边界 hole 的收益，小于它占用一个 slot 的
机会成本。** 它仍可能在更长上下文、更小预算或 SPARSE 训练后的模型上改变取舍，但当前不应把它
描述成已经验证有效的安全护栏。

## 问题四：真实切换会不会震荡，逐层切换值不值？

### 单层：切换后存在代价，但模型能吸收

从同一个 step-20k 完整训练状态分叉，FULL control 与 SPARSE branch 只改变 execution mode，均训练
100 步。终点再把每份权重分别用 FULL 和 SPARSE 重放：

| 终点权重来自 | FULL execution NTP | SPARSE execution NTP | execution gap |
|---|---:|---:|---:|
| FULL control | `1.645637` | `1.659541` | `+0.013903` |
| SPARSE branch | `1.640796` | `1.645459` | `+0.004663` |

execution gap 缩小 `66.46%`，说明权重在适应 sparse 近似。每 5 步采样 support 后，SPARSE branch
虽然离起点漂得稍远，但相邻 transition 和严格 `A→B→A` 回切反而少于 FULL control。因此这里没有
观察到用户担心的“sparse feedback 让 Router support 不断来回震荡”。

这个结论只覆盖单层、100 步、单 seed；它证明没有阻塞课程的强病态，不证明长期 SPARSE 更优。

### 两层：同步切换暂时是更好的默认策略

两层都拥有 FULL/SPARSE 路径，用两个字母表示 layer0/layer1 的 execution：

- `FF`：两层 FULL；`SS`：两层 SPARSE；
- `SF`：先切上游 layer0；`FS`：先切下游 layer1。

比较的四条训练路径是 `FF→FF`、同步 `FF→SS`、逐层 `FF→SF→SS`、逐层 `FF→FS→SS`。逐层路径
允许使用未来曲线选择一个大致稳定的切换点，因此测的是一种宽松的 offline upper estimate，而不是
受在线判断误差拖累的策略。

| 逐层 schedule | 相对同 horizon 同步 SS 的 FP32 held-out gap | Main attention 工作量 |
|---|---:|---:|
| `SF→SS` | `-0.000433` | `1.09333×` |
| `FS→SS` | `-0.000169` | `1.46667×` |

负 gap 表示逐层路径最终略低，但差异只有 `1e-4` 量级；与之相比，额外 Main QK/AV pairs 分别约
9.3% 和 46.7%。所以当前判断是：**同步切换冲击更大，但恢复足够快；逐层等待没有换来值得支付
额外计算的质量收益。**

这个计算结论还要和序列长度一起读。当前 tiny model 在 `N=128` 时，把 projection、FFN、LM head
和 Router 都算入 forward proxy 后，SS/FF 仍为 `0.9812`，只省约 `1.88%`；到 `N=512/2048` 才降到
`0.7552/0.4304`。透明 Python SPARSE Reference 实际 wall time 更慢，不代表未来融合 kernel；这里
只能比较算法工作量，不能声称已经获得 GPU 加速。

## 我们现在知道什么，还不知道什么

| 层级 | 已有判断 | 证据边界 |
|---|---|---|
| Router 拟合 | 学得动，但 full-pool KL 进入稳定平台 | 未拆清低维容量、共享参数与 teacher 结构各自贡献 |
| 单层功能 | 平均 Coverage 高、task gap 小；尾部与 top-1 flip 真实 | 主要来自两层 tiny model 的最后一层 |
| forced-local | boundary 动机真实，当前平均净收益为负 | 只覆盖 block16/top-k=2 与 frozen checkpoint |
| 单层切换 | 100 步内明显适应，无放大 ABA | 单 seed、短程，不代表长期最优 |
| 两层传播与 schedule | support 跨界率低、非加性交互小；同步优于逐层的 compute-to-quality 取舍 | 7 checkpoints×4 batches 的描述性证据，不能外推到更深模型 |
| 硬件收益 | 长序列下理论工作量优势扩大 | 尚无成熟 sparse kernel 性能证据 |

population 审计已在7个冻结 checkpoint×4个 held-out batches上完成。上游切换引起的 layer1
support changed-row rate 只有 `0.23%–0.49%`，四状态 logit interaction/FF RMS 为
`1.07%–1.45%`；FF→SS 虽改变 `3.68%–5.18%` 的 top-1，但同步 SS 训练权重的 SS-vs-FF accuracy
gap 在 step20,100/20,200 只有 `+0.065/-0.065` percentage point。两层范围内未见 support 级联或
持续联合退化，C07 可以关闭。

这项 held-out 审计是冻结 checkpoint 的横截面，不是 held-out recovery curve。当前实验的 train
trajectory 每5步记录，完整 held-out 只在少数 endpoint 运行；未来深层切换应让固定 train probe 与
轻量 held-out probe 按同一 cadence 对齐，避免只看到训练适应而看不到适应是否同步泛化。

更深网络中的逐层切换标准、Index 维度扩展、完整 FP32 logits 和 kernel 性能，都保留为触发式
研究入口，不在当前阶段同时展开。边界的目的不是忽略问题，而是避免每发现一个可测指标，就把它
升级成新的主线。

## 30 秒记忆卡

```text
KL 平台：是真平台，不是接线 bug；但它不是任务失败。
功能后果：Coverage 95.8%，accuracy -0.579 pp，4.73% top-1 改变。
forced-local：保护 boundary recency，却占一个 slot；当前 unforced 更好。
单层切换：execution gap 100 步缩小 66.46%，没有放大 support ABA。
两层切换：同步冲击大但恢复快；逐层多花计算，没换来实质质量。
C07：population 传播与四状态 token correctness 已完成；进入 P2 gate。
```

## 去哪里查原始证据

完整的实验顺序、竞争假设、控制变量、run 与 artifact 索引见
[《MSA Router 探案笔记（查账版）》](ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。查账时建议先在其
“假设总账”定位结论状态，再进入对应主案；不要从附录按时间顺序重新读一遍所有实验。
