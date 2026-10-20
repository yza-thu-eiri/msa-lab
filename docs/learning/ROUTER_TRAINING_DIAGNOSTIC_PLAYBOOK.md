# Router 为什么追不上 Main：一次从异常曲线到局部过拟合的调查

> C06-B2/B2.5 调试记录，2026-10-16。本文按证据出现的顺序复原推理；系统背景、指标定义与复现入口放在文末。

## 案情摘要

最初的异常像是两个模块使用了不同的时钟：语言模型在约 20k step 前已经收敛，Router 对
Main attention 的跟踪误差却一直上升。调查依次排除了“Index 根本没更新”和“全是移动
teacher 导致”两种解释，并证明 Router 能在固定小样本上产生局部过拟合。

目前最准确的诊断是：**Index 具有局部拟合能力，但在现有参数化与优化设置下很快进入平台；
增大的参数与有效算子变化没有继续换来总体 KL 改善。** matched LR 排除了“只是 10× 太大”
这一主解释；checkpoint 审计显示 5k 后真实 logits 只小幅变化，且不同 rows 的改善和恶化几乎
抵消。平台后 0.1× LR 仅带来微小改善；FP32 重放没有显露被 bf16 掩盖的大幅函数改善。
下一轮先减少固定序列数量和检查随机初始化敏感性，结构改动放在常规排查之后。

## 1. 案发现场：Main 收敛了，Router 却越来越差

我们把 TinyLM 的 layer 1 替换为 MSA，在 FULL Main 模式下联合训练语言模型目标和
Routing-KL。预期 Router 至少应逐渐接近 Main attention；实际曲线却分道扬镳：

![联合训练中 LM 与 Routing-KL 分离](assets/router_training_diagnostic/01_joint_training_divergence.png)

held-out LM loss 在 step 16,500 达到单点最低值 1.629519，之后缓慢反弹；同一时间段，
held-out Routing-KL 从接近 0 持续升到 0.354593。停止于 step 138,900 时，train KL 也已
达到 0.343362。train/validation KL 同向恶化，不像通常的“训练集继续改善、验证集变差”。

这给出了四个初始嫌疑：

1. Index 梯度或 optimizer 接线有误，Router 实际没有学习；
2. Main 和输入表示不断变化，Index 追逐的是移动目标；
3. Index 的学习率或优化条件不合适；
4. 低维且共享参数的 Index 没有足够的表示能力。

## 2. 第一嫌疑：Router 其实没有被更新

先查最便宜、也最致命的可能。B2 中 Q/K Index 都有非零梯度，距训练起点的参数距离持续
增加；随后用 B2 step-20k 权重做了 10-step smoke test：冻结 Main/LM，只把 Index 参数
放进 optimizer，实际 Index LR 为 `1e-3`。

结果很直接：Main 逐 Tensor 完全不变，Q/K Index 距 probe 起点分别变为
0.2271 / 0.1449。optimizer ownership、梯度和参数更新三条证据一致。

**第一嫌疑排除：Router 不是没更新。** 但“参数在动”只证明训练接线有效，不证明更新方向
能降低 Routing-KL。于是调查转向移动 teacher。

## 3. 第二嫌疑：Main 变化太快，Index 永远追不上

如果问题只来自目标移动，那么把 teacher 冻住以后，Routing-KL 应出现持续下降。我们从同一
B2 step-20k checkpoint 重新开始，冻结全部 Main/LM 参数，重置 optimizer 与数据流，每步
只用 Routing-KL 更新 Index；训练窗口仍然每步重新采样。

![冻结 Main 后 1x LR 仍然平台](assets/router_training_diagnostic/02_frozen_main_1x_plateau.png)

验证 LM 全程固定在 1.653876，说明 teacher 确实没有再随训练改变。但 Router 仍然没有形成
下降趋势：held-out KL 最低仅到 0.243689（step 60,800）；前 100 个验证点均值为
0.244315，最后 100 个为 0.244231。到 step 84,500，held-out KL 仍为 0.244415。

**第二嫌疑只成立一部分：移动 teacher 可能让联合训练更难，却不是平台的充分解释。**
当 teacher 已经静止，当前的 1× 优化仍无法取得有意义的净进展。

## 4. 第三嫌疑：Router 到底是学不会，还是只在全数据上学不动？

接下来把问题缩小：不要求跨样本泛化，只问 Router 能否继续拟合一份有限样本。新 probe
每一步重复完全相同的 `32×128` token batch，同时把 Index LR 从 `1e-3` 提到 `1e-2`；
Main 继续冻结。

这一步同时改变了数据流和 LR，因此它不是 LR 单因素实验。它回答的是一个更窄的问题：
**在重复样本和更激进更新共同作用下，模型能否形成 train/held-out 分离？**

![固定 batch 10x LR 出现局部过拟合](assets/router_training_diagnostic/03_fixed_batch_10x_overfit.png)

答案是能，而且分离发生得很快：

| 关键节点 | fixed-batch train KL | held-out KL |
|---|---:|---:|
| 首次共同记录，step 100 | 0.206498 | 0.281442 |
| train 最低，step 16,200 | **0.204814** | 0.288190 |
| held-out 最高，step 6,200 | 0.205287 | **0.289082** |
| 运行末尾 | 0.205184（step 245,540） | 0.288360（step 245,500） |

这条证据改变了案件性质：Router 并非完全没有拟合能力；它可以更好地服务这一份固定 batch，
代价是对 held-out 样本的跟踪更差。但 train KL 很快停在约 0.205，并未接近 0，所以“小样本
可以彻底背下”也没有发生。

到这里可以区分两件事：

- train/held-out 分离证明了**局部过拟合能力**；
- train KL 的非零平台仍可能来自 LR 过大、双线性参数化难优化或模型容量不足。

它不能证明 Router 足以容纳大量样本，也不能单独证明 `10× LR` 比 `1× LR` 更好，因为两次
run 使用了不同的数据流。

## 5. 新线索：分布变尖了，但没有对准

在 fixed-batch 10× probe 中，Index 的 held-out entropy 下降、top-1 mass 上升，说明
student 分布确实更集中：

| held-out 分布 | Teacher | Frozen 1× 末尾 | Fixed-batch 10× 末尾 |
|---|---:|---:|---:|
| Entropy | 1.640952 | 1.884530 | **1.826736** |
| Top-1 mass | 0.456723 | 0.421120 | **0.436474** |
| Student→teacher Routing-KL | — | 0.244415 | **0.288360** |

这里看似矛盾，其实测量的是两个不同维度。Entropy 和 top-1 mass 只描述概率有多集中；
Routing-KL 还关心概率集中在**哪些 key** 上。写成

\[
D_{KL}(P_{main}\|P_{index}) = \sum_j P_{main,j}
\log \frac{P_{main,j}}{P_{index,j}},
\]

只要 student 把更大的概率放到了错误位置，即使 entropy 更接近 teacher，KL 仍会增大。
因此“更尖锐”是优化确实改变了输出分布的证据，不是“Router 更正确”的证据。下一轮若要
判断是否对准，应补 top-k identity/coverage，而不是继续只看 sharpness。

## 6. 参数还在走，为什么 loss 已经不动？

fixed-batch run 在 step 16,200 后几乎没有 KL 收益，但 Q/K 参数仍持续远离 probe 起点：

![KL 平台后的参数距离与梯度](assets/router_training_diagnostic/04_parameter_motion_after_plateau.png)

最后记录的 Q/K 距起点分别为 30.6546 / 19.3298。checkpoint 审计进一步显示，两侧权重范数
都增长了约四倍：

| Frobenius norm | B2 step-20k source | Frozen 1× final | Fixed-batch 10× final |
|---|---:|---:|---:|
| Q Index | 7.5885 | 7.9605 | 30.5038 |
| K Index | 4.8333 | 5.3750 | 19.3708 |
| Q/K ratio | 1.570 | 1.481 | 1.575 |

这不是“一边变大、另一边变小”的简单尺度漂移。更合适的理解是：Index score 由 Q/K 的
双线性乘积决定，参数空间中存在大量不同分解，可以产生相近的 score。没有 weight decay
时，optimizer 仍可能沿对聚合 KL 不敏感的方向移动；较大的 LR 也可能在平台附近跨过更细的
下降方向。图中的非零梯度和参数位移支持“仍在更新”，却不告诉我们更新是否改善逐行 routing。

Q/K 梯度也不能只按 raw norm 直接比较。实际 Index Q 的 shape 是
`[B, N, Hkv, didx]`，K 是 `[B, N, 1, didx]`；对应投影权重为 `(32,128)` 与
`(16,128)`。共享 K 会聚合跨 query/KV group 的梯度，参数数量也不同。要判断 Q 更震荡、
K 梯度变小是否具有机制意义，下一次应比较 parameter RMS、update/parameter ratio、投影后
Q/K 以及 score/logit 的变化，而不是只比较两个 L2 norm。

## 7. 目前的案情判断

| 假设 | 证据后的状态 |
|---|---|
| Index 没有更新 | **排除**：梯度、optimizer ownership 和参数位移均正常 |
| 全是移动 teacher 导致 | **排除为唯一解释**：冻结 Main 后仍平台 |
| Router 完全没有拟合能力 | **排除**：固定 batch 上 train/held-out 明显分离 |
| `10× LR` 单独带来改善 | **不支持**：matched `1×` 平台略低且更平滑 |
| `10× LR` 过大，平台附近震荡 | **部分支持**：它增加波动并轻微抬高平台，但不是地板主因 |
| 16-d Index 容量形成约 0.205 的硬下限 | **嫌疑增强但未唯一归因**：shared K 与目标结构尚未拆开 |
| Q/K 简单反比例尺度漂移 | **当前证据不支持**：两侧范数同比增长 |
| Q/K 更新后有效算子 `M_h` 几乎不变 | **排除**：`M_h` 大幅变化，但 fixed-batch logits 变化很小 |
| 聚合 KL 平台等于每个 row 都不再变化 | **排除**：row 仍小幅变化，改善与恶化接近 50/50 |
| 高 Routing-KL 已导致 sparse LM 失败 | **尚未进入本案**：还没有 paired FULL/SPARSE 证据 |

matched `1×/10×` 已完成：较小 LR 只带来小幅、持续的改善，未突破约 0.205 的拟合区间。
随后进行的 checkpoint 函数层审计见第 9 节；下一轮若要继续训练，应直接区分 shared K、
Index dim 与 teacher/student 目标结构，而不是再次单独延长相同 LR run。

## 8. 下一轮开案：只改变 LR，平台会不会移动？

现有证据已经回答了三个问题：Index 确实更新；冻结 Main 不能消除平台；重复小样本能够制造
train/held-out 分离。它还没有回答最关键的归因问题：fixed-batch train KL 停在约 0.205，
究竟是 `10× LR` 太粗，还是当前参数化在这份样本上的拟合边界？

经确认的下一实验与 R3 使用相同的 B2 step-20k source、seed、`32×128` fixed batch、bf16、AdamW
初始化、clip、weight decay 和日志节奏，只把 Index LR multiplier 从 `10×` 改为 `1×`。
旧 R3 final checkpoint 中的数据 generator state 与由 seed 2026 重建、完成首次采样后的 state
逐 byte 相同；重建 batch 的 input/label SHA-256 分别为
`9ff67fd5ea917c125f43dfb94015b785fb83818680059230ac5221e5d059043a` 和
`482aa4af2983c81694b082d528b17fe77bac68fdbd0c9762d3d472e3239dffb6`。

正式启动前共同确认了三种读法：

- `1×` 明显低于 0.205：支持 `10×` 在谷底附近更新过粗；
- `1×` 与 `10×` 停在相近平台：LR 不是主要解释，Q/K 参数化或容量嫌疑增强；
- `1×` 前期更慢且尚未到平台：继续观察，不用不同训练时长过早下结论。

本轮先不同时加入 weight decay、扩 Index dim 或改变共享 K，否则会再次失去单变量归因。
此前误启动的预跑保留在 `fixed_batch_index_lr_1x/` 供溯源；若方案获确认，正式 run 使用新的
`fixed_batch_index_lr_1x_formal/`，从 source 重新初始化，不续训也不向预跑 event 追加数据。

## 9. 函数层审计：真正停住的是哪一层？

R4 经 learner 确认后安全停止于 step 218,111。它的长期 fixed-batch train KL 约为 0.2048，
validation KL 约为 0.288；这里的 held-out 与 validation 指同一个固定 validation split。
准确说法是：Router 早期形成 fixed-training-batch 改善与 validation 恶化的分离，随后两侧
分别进入平台；后期不是 validation 继续上升，而是已经形成的 generalization gap 保持稳定。

为了判断参数变化有没有传到函数，使用同一 fixed batch 重放 source、5k、20k、50k、100k
和 final checkpoint。逐 row 指一个 `[batch, query position, KV group]`，比较该 row 合法
key 轴上的 teacher 与 student 概率分布；query position 0 只有一个合法 key，分位数和 identity
统计将它排除。

![fixed batch checkpoint 函数层审计](assets/router_training_diagnostic/05_fixed_batch_function_audit.png)

| Checkpoint | 重算平均 KL | M 相对 source 变化，group 0/1 | Centered-logit RMS | Teacher top-1 match |
|---|---:|---:|---:|---:|
| source | 0.245289 | 0 / 0 | 5.4493 | 69.78% |
| 5k | 0.204803 | 0.684 / 0.897 | 5.5415 | 74.46% |
| 20k | 0.204696 | 1.744 / 2.052 | 5.5427 | 74.13% |
| 50k | 0.204619 | 2.965 / 3.686 | 5.5378 | 74.36% |
| 100k | 0.204678 | 3.249 / 4.418 | 5.5545 | 74.29% |
| final | 0.204618 | 3.804 / 5.126 | 5.5498 | 74.24% |

结果首先推翻了一个过于简单的解释：`Wq/Wk` 变化没有互相抵消成近似不变的
`M_h = Wq_hᵀWk`；`M_h` 相对 source 的变化反而非常大。但大部分算子变化没有落到这份数据
真正使用的方向上。source→5k 的 centered-logit 变化达到原 logits RMS 的 11.1%，贡献了几乎
全部 KL 改善；5k 以后各长区间只有约 0.6%–0.7%，student probability 的相邻 checkpoint
JS 约为 `4e-5`，top-1 identity 只改变约 1%。

逐 row 结果进一步解释了聚合 KL 平台：

| 区间 | 改善 rows | 恶化 rows | row-KL 平均变化 | row-KL 平均绝对变化 |
|---|---:|---:|---:|---:|
| source→5k | 64.35% | 35.65% | -0.040806 | 0.073664 |
| 5k→20k | 53.09% | 46.91% | -0.000108 | 0.003058 |
| 20k→50k | 50.15% | 49.85% | -0.000077 | 0.002940 |
| 50k→100k | 49.99% | 50.01% | +0.000059 | 0.003057 |
| 100k→final | 49.89% | 50.11% | -0.000060 | 0.003235 |

5k 以后每个 row 并非完全不变；典型 row-KL 仍在小幅移动。但改善与恶化几乎各占一半，
净变化比平均绝对变化小约 50 倍。当前最强诊断因此是：**参数和有效算子继续变化，真实
fixed-batch Router 函数只发生很小变化，而这些变化主要重新分配不同 rows 的误差，没有降低
总体目标。** 这支持 data-active 子空间之外的算子增长和 row 间竞争，不足以单独证明
`index_dim=16`、shared K 或 teacher/student 目标结构中的哪一个构成最终限制。

---

## 10. 平台后再降 LR：改善有多大？

从 R4 final step 218,111 保留权重、Adam moments 与 step，把 LR 从 `1e-3` 降为 `1e-4`。
原 fixed batch 不变。新 run `fixed_batch_index_lr_0p1x_decay` 的日志截至 291,740，
新增约 73.6k steps。检查时进程已退出、没有 final checkpoint，最后定期 checkpoint 为
290,000；退出原因未确认，不能记作安全停止。

比较双方末尾 20k steps 的未平滑日志，各 1,000 个 train / 200 个 validation 点：

| 指标 | 1× | 平台后 0.1× |
|---|---:|---:|
| train KL 均值 | 0.2047993 | 0.2047722 |
| train KL 标准差 | 0.00004173 | 0.00003752 |
| validation KL 均值 | 0.2879930 | 0.2879925 |
| Index gradient norm 均值 | 0.02046 | 0.01791 |
| student entropy | 1.840593 | 1.840451 |
| student top-1 mass | 0.431279 | 0.431328 |

视觉上曾怀疑波动加剧，但同尺度数值显示标准差约小 10%；末尾 5k 对照方向相同。
train KL 均值仅下降约 0.013%。降 LR 后连续完整 10k 窗口均值依次为
`0.2047683, 0.2047667, 0.2047583, 0.2047719, 0.2047749, 0.2047691, 0.2047727`，
没有持续下降。Main gradient/LR 为零，teacher 与 LM 指标不变；Q/K 仍移动。
这削弱了“只需降低 LR 就能突破平台”，没有证明容量不足或排除所有优化问题。

## 11. 精度对照：已有权重是否藏着更好的函数？

固定 Router 输入、teacher 和权重，仅切换 Index projection 精度；关闭 TF32。
脚本 `scripts/audit_router_precision.py`，原始结果在 R4 的
`fixed_batch_precision_audit.json`。这不是 FP32 训练实验。

| checkpoint | bf16 KL | FP32 KL | 自上一 checkpoint 的 logit 相对变化，bf16 / FP32 |
|---|---:|---:|---:|
| source | 0.245289 | 0.245284 | — |
| 5k | 0.204803 | 0.204774 | 11.096% / 11.092% |
| 20k | 0.204696 | 0.204673 | 0.593% / 0.417% |
| 50k | 0.204619 | 0.204614 | 0.578% / 0.391% |
| 100k | 0.204678 | 0.204605 | 0.721% / 0.317% |
| final | 0.204618 | 0.204598 | 0.592% / 0.249% |

更高精度重放没有显露大幅 KL 改善，checkpoint 间 logit 变化反而更小。
这削弱的是 bf16 forward 掩盖有效变化的猜测；不能回答全程 FP32 训练会走到哪里。

## 12. 下一轮：减少样本约束与更换初始化

learner 确认先从 32×128 缩至 8×128（原 batch 前 8 条），不直接跳到 1 条。
仍用 B2 step-20k Index 起点、新 Adam、LR 1e-3；先在同 8 条上重放旧 formal final，
不能把不同样本上的 KL 差直接当改善。独立初始化实验使用完整原 32×128 batch，
固定 B2 Main，只重新初始化 Index；直接 generator seed 3101/3102，初始化分布与仓库
Kaiming uniform 一致。seed A/B 互为随机初始化对照，旧 B2 Index 基线已预训练，另列参照。

首批启动 batch8 与 seed3101，seed3102 准备但不启动。均开放式人工观察停止，
TensorBoard 6007 沿用既有指标；先展示数据，再共同解释，不以挑出好 seed 为目标。
各 run 的 `preflight.json` 保存 batch hash、source hash、初始 KL 与同样本参照；
`launch_config.json` 保存配置。准备脚本为 `scripts/prepare_router_batch_seed.py`。

## 13. 保留全部样本，只改变每次更新看到的数据量

batch8-only 证明减少共同拟合对象后，同一 8 条的 KL 可从旧模型的 0.201804 降到约 0.1135；
它没有回答全部 32 条能否共同改善。下一实验保持原 formal `32×128` fixed pool，按连续
A/B/C/D 四组 `8×128` 循环，每组 forward/backward 后立即 Adam 更新。四组梯度不累积，
所以这是真正的小 batch 优化路径，不是显存拆分。

起点仍为 B2 step-20k 模型权重，新 Adam、Index LR 1e-3、Main 冻结。每 100 optimizer steps
在同一参数状态下重算完整 32 条 Routing-KL；TensorBoard 主 tag 为
`02_router_tracking/full_fixed_pool_kl_main_to_index`。普通 train-batch KL 因 `log_every=20`
与四组周期对齐，只记录 D 组，不能代表完整池。

公平比较同时报告两个横轴：optimizer step，以及完整池 pass（4 次 microbatch update 为一轮）。
同 step 下新实验处理的 token 仅为 batch32 的四分之一；同 pool pass 下新实验做四次参数更新。
完整池 KL 明显低于原约 0.2048 平台才算总体改善；单个子组下降不算。

正式 run：`fixed_pool32_microbatch8_index_lr_1x`。启动核对中，原 batch hash 完全一致；
full-pool KL 为 step 100 `0.216165`、step 1000 `0.205851`、step 3000 `0.205090`。
经 learner 确认后，该 run 在 step 378,000 安全停止并写出 `checkpoint_final.pt`。最终末尾
20k steps 的 200 个 full-pool 观测均值为 `0.2047953`，标准差 `0.0000340`；最后一点为
`0.2047776`，validation KL 为 `0.2880089`。formal batch32 `1×` 的末尾 20k 均值为
`0.2047993`，两种更新方式没有可辨认的总体差异。相同 checkpoint 离线拆组重算：formal final 的 A/B/C/D 为
`0.201804 / 0.208645 / 0.207568 / 0.200844`；rotating-mb8 240k 为
`0.202471 / 0.208640 / 0.207169 / 0.200883`，平均分别 `0.204715 / 0.204791`。
小 batch 更新只重新分配了各组误差，没有改善完整池目标。

## 14. B2.5 收案：平台更像函数族边界，但先检查功能后果

到这里，常规优化路径已经依次检查了移动 teacher、梯度/optimizer ownership、`10×/1×/0.1×`
学习率、bf16 重放精度、随机 Index 初始化、固定 8 条局部拟合，以及完整 32 条上的 batch32 与
rotating-microbatch8 更新。它们共同支持：Router 有局部学习能力，但当前 Index 函数族在同时
满足更多 row-level teacher 分布时进入稳定平台；继续延长同类训练不会产生新的区分信息。

这仍不能把根因唯一写成 `index_dim=16`。当前 student score 同时受到低秩 `didx=16`、跨 KV
group 共享 `Kidx`，以及 teacher 为多个 Main Q-head 概率平均的约束。后者一般不等价于某一个
低秩双线性 score 的 softmax。因此本案冻结的结论是“当前参数化/目标函数族的联合表达边界嫌疑
增强”，而不是“已证明 16 维容量不足”。

下一步不再直接优化 KL，而进入 C06-C 检查它的真实消费者：用同一 checkpoint 与同一 held-out
输入比较 Router Coverage、相同预算的 Oracle Coverage，以及 paired FULL/SPARSE LM loss。
如果 Coverage 接近 Oracle 且 SPARSE loss gap 很小，约 `0.205` 的 KL 平台可能不构成功能问题；
如果 Coverage 或 SPARSE 明显受损，再用 `didx 16 -> 32` 作为单变量实验区分容量嫌疑。

## 15. 功能后果：误差没有消失，但多数没有打中 NTP 方向

第 14 节留下的问题是：Router 的 KL 平台究竟只是“分布没追准”，还是已经让 sparse Main
破坏语言建模？为避免训练动态混入归因，本轮固定 layer 1 的 step-50k checkpoint，在同一
held-out scan 上成对运行 FULL 与 ROUTER-SPARSE。所有 `83,616` 个 sparse-active prediction
positions 均逐 token 保存，不做 optimizer step。

调查顺序固定为：

```text
删掉多少 FULL attention mass
-> attention output 改变多少
-> 差异是否穿过 residual / FFN / final norm
-> centered vocabulary logits 是否仍然改变
-> 正确 token 的 NLL 与 top-1 最终怎样变化
```

![layer1 稀疏扰动从 attention 到 NTP 的传播](assets/router_training_diagnostic/06_layer1_token_effect_chain.png)

### 15.1 Attention 出口已经产生真实扰动

Attention Mass Loss 的中位数、均值、P90、P99 分别为 `1.29% / 4.24% / 12.19% / 35.33%`。
均值显著高于中位数，说明多数 token 丢失的概率质量较少，但存在很重的右尾。对应的
attention-output relative RMS 为：

| metric | P50 | mean | P90 | P99 |
|---|---:|---:|---:|---:|
| Attention Mass Loss | 1.29% | 4.24% | 12.19% | 35.33% |
| attention-output relative RMS | 2.78% | 9.02% | 26.19% | 70.39% |

两者不能按相同比例解释：attention output 是 `sum_j p_j V_j`，丢失相同概率质量时，被删
`V_j` 的方向与 sparse renormalization 都会改变向量误差。现有证据已经排除“sparse support
只改变 block identity、没有改变 attention 函数输出”这一说法。

### 15.2 Residual 稀释了相对比例，没有删除绝对差异

attention output 与 block output 的平均绝对 delta RMS 分别为 `0.313 / 0.528`；差异没有在
block 内归零。与此同时，两处 relative RMS 的中位数从 `2.78%` 降到 `0.68%`。这里不能把
relative ratio 下降直接叫作 cancellation：block output 包含更大的 residual 主干，分母改变了，
所以同一个扰动在完整表示中的占比会变小。

final norm 后的 relative RMS 中位数仍为 `0.57%`，投影到 centered vocabulary logits 后又是
`1.03%`；P90/P99 为 `6.94% / 20.80%`。`centered` 去掉了不影响 softmax 的公共 logit 平移，
因此剩余差异确实能够改变输出分布。上游量之间的 rank correlation 也连续保持：Mass Loss
到 attention delta、block delta、centered-logit delta 的 Spearman 分别为
`0.920 / 0.873 / 0.780`。证据支持“扰动沿计算图传到 logits”，不支持“后续确定性计算把它
完全修复”。

### 15.3 Logits 改变不等于正确 token 的竞争关系改变

对每个 target `y`，paired NTP gap 可以精确拆为：

```text
token_ntp_gap
= NLL_sparse(y) - NLL_full(y)
= (logsumexp_sparse - logsumexp_full)
  - (target_logit_sparse - target_logit_full)
```

数值恒等式的最大残差为 `3.81e-6`。虽然 centered logits 明确变化，token NTP gap 的中位数
只有 `7.09e-6`；P10/P90 为 `-0.0612 / +0.0843`，P01/P99 扩展到
`-0.552 / +0.920`。这不是“每个 token 都轻微变差”，而是主体集中在零附近、两侧都有长尾，
且受损侧在常见尾部上更重，最终 mean gap 为 `+0.01506`。

更直接的证据是排序关系：Mass Loss、attention delta、block delta、centered-logit delta、
output KL 与 token NTP gap 的 Spearman 仅为 `0.054 / 0.059 / 0.056 / 0.057 / 0.069`。
因此不能用“中间态误差更大”直接给 token 的 NTP 伤害排序。NTP 只读取正确 token 相对整个
vocabulary 竞争者的方向；很大的 hidden/logit 扰动可以主要落在错误 token 之间，或同时移动
target 与归一化项，从而在 NLL 中近似抵消。

### 15.4 Top-1 改变揭示净指标背后的双向迁移

`83,616` 个 active tokens 中有 `3,951` 个（`4.73%`）改变 top-1，但正确性迁移为：

| FULL -> SPARSE | token count |
|---|---:|
| correct -> correct | 44,804 |
| correct -> wrong | 1,175 |
| wrong -> correct | 691 |
| wrong -> wrong | 36,946 |

FULL/SPARSE accuracy 为 `54.988% / 54.409%`，净差 `0.579` percentage point。Top-1 改变数
远大于净正确数减少 `484`，因为 sparse 同时制造伤害、修复一部分原错误，并在错误答案之间
更换选择。只报告净 accuracy 会隐藏这三种不同机制。

### 15.5 当前判断与证据边界

本轮最强结论是：**layer1-50k 的 sparse 误差没有在后续网络中消失；它进入了 centered logits，
但中间误差幅度与 target NLL 的关系很弱。多数扰动没有显著改变正确 token 的相对竞争位置，
少数尾部 token 承担了主要功能后果。**

它尚未证明：这些尾部由 Router 选错还是 sparse budget 本身造成；同样现象是否出现在 layer 0、
其他 checkpoint、更多层共同 sparse 或继续训练以后；也不能用当前弱相关性推出内部误差在更大
模型中一定无害。Oracle/Fault 与训练切换仍暂缓。

下一轮继续使用当前离线数据和固定 checkpoint，不启动训练。把 token 分成四个可复核 cohort：

1. centered-logit delta 位于 top 10%，但 `|NTP gap|` 位于 bottom 50%；
2. centered-logit delta 位于 bottom 50%，但 `|NTP gap|` 位于 top 10%；
3. `FULL correct -> SPARSE wrong`；
4. `FULL wrong -> SPARSE correct`。

先比较四组的 Mass Loss、各节点 delta、`target_logit_delta` 与 `logsumexp_delta`，再抽取具体
文本位置和主要竞争 token，回答尾部伤害来自 target logit 下跌、竞争者抬升，还是两者共同
作用。cohort 阈值在看个案前固定，避免按故事挑样本。

## 16. 四类 token：同样的“变化”为什么得到不同任务后果？

在读取分组结果前，先用全体 `83,616` 个 active tokens 固定阈值：centered-logit delta RMS
的 P50/P90 为 `0.06644 / 0.44270`，`|NTP gap|` 的 P50/P90 为 `0.01557 / 0.15616`。
A/B 由这四个阈值定义；C/D 直接由正确性迁移定义。四组允许重叠，但实际 A 与 C/D 只分别
重叠 `2/3` 个，B 与 C/D 没有重叠。

![layer1 四类 token cohort 对照](assets/router_training_diagnostic/07_layer1_token_cohorts.png)

| cohort | count | Mass Loss P50 | attention rel-RMS P50 | logits rel-RMS P50 | output KL P50 | FULL target prob P50 | `|NTP gap|` P50 | top-1 changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A：大内部 / 小任务 | 2,021 | 10.53% | 24.70% | 8.61% | 0.00101 | 99.29% | 0.00179 | 1.29% |
| B：小内部 / 大任务 | 112 | 0.58% | 1.60% | 0.70% | 0.00138 | 1.79% | 0.17730 | 2.68% |
| C：correct -> wrong | 1,175 | 9.23% | 27.43% | 7.37% | 0.19292 | 47.29% | 0.62184 | 100% |
| D：wrong -> correct | 691 | 8.31% | 19.60% | 5.23% | 0.03726 | 26.12% | 0.21029 | 100% |

### 16.1 A 组：大扰动主要表现为 target 与归一化项同步平移

A 组虽然 logits relative RMS 中位数达 `8.61%`，但 FULL 下正确 token 概率中位数已经是
`99.29%`；`2,021` 个 token 中只有 `26` 个改变 top-1。NTP 分解的组均值为：

```text
- target_logit_delta = +0.09445
logsumexp_delta       = -0.09446
NTP gap               = -0.000019
```

两个 NLL 项在 `93.42%` 的 A 组 rows 上符号相反。也就是说，大幅 centered-logit 变化并没有
自动转化成 target 相对概率变化：target logit 与 softmax 归一化项大体同步移动，最后在
`logsumexp - target_logit` 中抵消。A 组 output KL 中位数也只有 `0.00101`，进一步表明大 RMS
可以落在 softmax 不敏感或低概率 vocabulary 坐标上。

### 16.2 B 组：NLL 会放大低概率 target 的相对变化

B 组的 Mass Loss、attention/logit relative RMS 都很小，output KL 中位数同样只有 `0.00138`，
但 FULL target probability 中位数只有 `1.79%`，并且 `112` 个 token 全部属于
`FULL wrong -> SPARSE wrong`。它们没有从正确变错误；真实 token 在两侧本来都不是 top-1。

这解释了“小内部 / 大 NTP”的数学来源。NLL 读取 `-log p_y`：当 `p_y` 很小时，一个不大的
绝对概率变化可以对应明显的概率比，从而产生较大的 log-prob 变化；与此同时，这个低概率
坐标对整个 output KL 和 RMS 的贡献仍然很小。B 组正负 gap 为 `55 / 57`，所以 mean gap
`-0.0095` 是两群抵消后的值，不能代表个体影响；其 `|gap|` 中位数才是 `0.1773`。

### 16.3 C/D 组：正确性翻转平均由 target-logit 项主导

按 `NTP gap = logsumexp_delta - target_logit_delta` 分解组均值：

| cohort | `-target_logit_delta` | `logsumexp_delta` | reconstructed NTP gap | target term 绝对值更大 |
|---|---:|---:|---:|---:|
| C：correct -> wrong | +0.7300 | +0.0991 | +0.8291 | 73.79% |
| D：wrong -> correct | -0.4941 | -0.0051 | -0.4992 | 66.28% |

平均上，C 的主要变化是 sparse 降低 target logit，D 的主要变化是 sparse 提高 target logit；
归一化项进一步修正最终 NLL。这里不能把 `logsumexp_delta` 直接命名为“竞争者贡献”，因为
logsumexp 本身也包含 target。要分离具体竞争者，必须保存 vocabulary top candidates 与 margin。

Top-1 correctness 与 NLL 符号也并非严格绑定：C 中有 `30/1,175` 个 token 在变错的同时 NLL
反而下降；D 中有 `28/691` 个 token 在变对的同时 NLL 反而上升。原因是 Top-1 只检查 target
是否越过最高竞争者，而 NLL 读取 target 在整个 softmax distribution 中的概率。

### 16.4 下一项判别证据

cohort 汇总已经区分了三种机制：同步抵消、低概率 target 的 log-loss 敏感性、以及正确性翻转
中的 target 项主导。它仍没有回答 C/D 中究竟是哪几个竞争 token 越过 target，也没有解释
它们对应的文本语境和被遗漏 blocks。

下一步不改变 cohort，也不训练。分别从 A/B/C/D 按冻结规则抽取代表性与尾部样本，在同一
checkpoint 上回放并保存：解码后的上下文、FULL/SPARSE vocabulary top-k、target 与最高竞争者
logit/probability、target margin，以及两个 Hkv group 的 selected blocks/mass loss。完成这一步后，
才决定是否需要 Oracle/Fault 归因。

## 17. 异常翻转：概率变好却答错，概率变差却答对

第 16 节发现两组表面矛盾的 token：C 中有 30 个 `FULL correct -> SPARSE wrong`，但 target
NLL 反而改善；D 中有 28 个 `FULL wrong -> SPARSE correct`，但 target NLL 反而恶化。本轮不
挑案例，完整回放这 58 个 token；另取普通 C/D 各 8 个最接近本组 signed-gap 中位数的样本作
对照。每个样本保存上下文、FULL/SPARSE top-5、target、最高非 target、margin、entropy 和剩余
vocabulary probability mass。

![异常翻转中的概率质量流动](assets/router_training_diagnostic/08_layer1_odd_flip_probability_flow.png)

| group | target probability | highest non-target | remaining vocabulary | entropy | target margin |
|---|---:|---:|---:|---:|---:|
| odd C：NLL 改善却变错 | 0.1897 -> 0.1978 | 0.1726 -> 0.2069 | 0.6377 -> 0.5953 | 2.524 -> 2.437 | +0.084 -> -0.048 |
| control C：NLL 恶化并变错 | 0.4976 -> 0.2679 | 0.3110 -> 0.4970 | 0.1914 -> 0.2350 | 1.277 -> 1.306 | +0.445 -> -0.586 |
| odd D：NLL 恶化却变对 | 0.2877 -> 0.2595 | 0.3361 -> 0.1955 | 0.3762 -> 0.5450 | 1.907 -> 2.211 | -0.142 -> +0.280 |
| control D：NLL 改善并变对 | 0.2515 -> 0.3077 | 0.3236 -> 0.2624 | 0.4249 -> 0.4299 | 1.867 -> 1.884 | -0.258 -> +0.129 |

### 17.1 Odd C：target 得益，但竞争者得益更多

30/30 个 odd C 的 target probability 都上升，mean `+0.0081`；最高非 target probability 平均
上升 `+0.0343`。与此同时，其余 vocabulary mass 平均减少 `0.0424`，entropy 平均减少
`0.0870`。Sparse 把分布变尖，概率质量同时流向 target 与一个更强的竞争者；target 的 NLL
因此改善，但 competitor 增长更快，target margin 仍从非负变成非正。

普通 C 的机制不同：target 平均从 `0.4976` 大幅降到 `0.2679`，竞争者从 `0.3110` 升到
`0.4970`。所以 odd C 不是 bookkeeping 矛盾，而是“target 绝对概率”和“target 相对第一名次序”
同时向不同方向变化。

### 17.2 Odd D：target 受损，但原竞争者受损更多

28/28 个 odd D 的 target probability 都下降，mean `-0.0282`；最高非 target probability
平均下降得更多，为 `-0.1405`。剩余 vocabulary mass 反而增加 `+0.1688`，entropy 增加
`+0.3041`。Sparse 把原本集中的概率扩散到更多字符；target 自己的 NLL 恶化，但原最高竞争者
下降得更快，因此 target 仍升到 top-1。

普通 D 则是直观路径：target 从 `0.2515` 升到 `0.3077`，最高竞争者从 `0.3236` 降到
`0.2624`。odd D 再次证明 top-1 只读取第一条 margin，NLL 读取 target 的绝对归一化概率。

### 17.3 bf16 tie 是翻转的一部分，不是独立的模型语义

58 个异常翻转并非全是严格 signed-margin 穿越。odd C 只有 `5/30` 是严格正到负；8 个 FULL
margin 和 17 个 SPARSE margin 精确为零。odd D 有 `18/28` 严格负到正；7 个 FULL margin 和
3 个 SPARSE margin 为零。case 中的 margin 大量落在 `0.03125/0.0625/0.125` 等刻度，符合
当前 bf16 logit 的量化粒度。exact tie 时，`argmax` 的 token-id tie-breaking 仍会改变 correctness。

因此，这几十个样本不应被解释成一个新的平均功能退化量；它们是低 margin 决策在有限精度下
对概率质量重分配敏感的边界案例。若未来用 FP32 logits 或改变 kernel，具体哪几个 token 翻转
可能变化，但“top-1 rank 与 target NLL 可以反向”这一数学关系不会变化。

### 17.4 文本与位置检查

odd C 的 target/竞争者字符较分散。odd D 中 FULL top-1 为单词空格的有 `18/28`，Sparse 经常
转而选择真实续写字符。扩展到全部 D，FULL 错预测空格为 `222/691`，确实是最大的单一类别；
但全部 C 中也有 `612/1,175` 个真实 target 本来就是空格，Sparse 将其改错。证据因此更像
Sparse 改变了空格/换行/标点等字符边界的校准，而不是单向修复“空格高估”。target 仍跨多个
字母、标点和大小写字符，query 也分布在多个 sparse-active blocks；当前没有证据指向单一字符、
单一文本模板或单一 query-position bug。

这一深度已经足以关闭“奇怪翻转是不是统计矛盾或实现错误”的问题：全量 58 个异常样本均可由
target、最高竞争者和剩余 vocabulary 之间的概率质量流动解释。继续逐 token 考古不会再区分
Router selection 与 sparse budget；下一项有判别力的实验应回到 Oracle/Fault attribution。

## 18. Mass-Oracle：Router 多久选中同一个非 local block？

先不重放完整 Oracle-Sparse held-out 路径，只在 layer1 step-50k 的同一 `83,616` 个
sparse-active token 上计算选择层上界。Oracle 使用 FULL Main attention probability，按 GQA
KV group 和 key block 聚合 mass；在与 Router 相同的 `top_k=2`、current-local 必选预算下，
选择 mass 最大的另一个 block。因为双方都有一个必选 local block，报告的主读数是去掉 local
之后的 **non-local exact match**；总 slot overlap 天然至少为 50%，只作为辅助读数。

| population | tokens | non-local match / group | 两组都 exact | Router coverage | Oracle coverage | mean coverage regret |
|---|---:|---:|---:|---:|---:|---:|
| all sparse-active | 83,616 | 94.45% | 89.64% | 0.9576 | 0.9624 | 0.00472 |
| all top-1 changed | 3,951 | 84.11% | 70.99% | 0.8715 | 0.8959 | 0.02442 |
| C: FULL correct -> SPARSE wrong | 1,175 | 85.06% | 71.66% | 0.8814 | 0.9006 | 0.01920 |
| D: FULL wrong -> SPARSE correct | 691 | 83.14% | 68.74% | 0.8839 | 0.9092 | 0.02533 |
| odd C | 30 | 93.33% | 86.67% | 0.8964 | 0.9056 | 0.00921 |
| odd D | 28 | 76.79% | 57.14% | 0.8675 | 0.8887 | 0.02121 |

全体上 Router 选中 mass-Oracle 非 local block 的比例很高；但 top-1 翻转和 D 类中 mismatch
明显富集。58 个异常翻转里，42 个 token 的两个 KV group support 与 Oracle 完全相同。对当前
单 MSA layer，换成 Oracle 后这些 query 的 Sparse output 必然不变，因此无需重放；剩余仅 16
个 token（odd C 4、odd D 12）进入定向 Oracle-Sparse replay。

| replay subset | count | Oracle top-1 = FULL | Oracle top-1 = Router | Router NTP gap mean | Oracle NTP gap mean |
|---|---:|---:|---:|---:|---:|
| 16 support mismatches | 16 | 7 | 7 | +0.0766 | +0.1079 |
| odd C mismatches | 4 | 2 | 1 | -0.0733 | +0.5002 |
| odd D mismatches | 12 | 5 | 6 | +0.1266 | -0.0229 |

这组数据不允许把 mass-Oracle 当成 NTP-loss Oracle：odd D 的平均 NTP gap 得到改善，但 odd C
中 mass 最大化反而把平均 gap 推高，其中一个 token 的 Oracle gap 为 `+2.1379`。这与冻结合同
一致——attention probability mass 没有携带 value direction 和 LM-head task sensitivity。
因此本节先保存选择上界和 16 个逐 token 结果，不用一个平均数宣布 Router 或 sparse budget
胜负；下一步解释应直接检查这 16 行中被替换 block 的 mass、value contribution 与目标 logit
方向。

## 附录 A：读懂本案所需的系统背景

MSA 在这一阶段包含两套 attention score：

- **Main** 是 teacher，使用完整 attention 分布；
- **Index** 是低维 Router/student，目标是近似 Main，以便未来选择稀疏 key；
- **Routing-KL** 衡量两套概率分布的差异，是 Router tracking loss；
- 本案一直运行 FULL Main，因此 Index 的选择尚不影响 LM 输出。LM loss 与 Routing-KL 可以
  分别观察，正因如此我们才能看到两个模块的时间尺度分离。

模型是两层 TinyLM，只替换 layer 1。Main 使用 `Hq=4, Hkv=2`；Index dim 为 16。
实际 Index Q/K 布局与 Main 不同：Q 按 KV group 输出，K 在 group 间共享。所有 frozen-main
probe 都从 B2 step-20k 模型权重出发，但重置 optimizer、global step 与数据流，所以它们是
共同起点的新实验，不是原 run 的 exact resume。

本案的所有真实训练和 B2.5 拟合排查都只覆盖零下标 `msa_layer_id=1`，即第二个
Transformer block。layer 0 与 layer 1 只做过构造、相同 Dense anchor/Index 初始化和初始 FULL
logits parity；在 layer-position matched control 完成前，本文的平台结论不能外推成与层位置
无关的 MSA 架构性质。

## 附录 B：实验账本与指标口径

| 编号 | 实验 | Main | 数据流 | Index LR | 终点 |
|---|---|---|---|---:|---:|
| R0 | B2 联合训练 | 更新 | changing batch | `1e-3` | 138,900 |
| R1 | frozen-main smoke | 冻结 | changing batch | `1e-3` | 10 |
| R2 | frozen-main 1× | 冻结 | changing batch | `1e-3` | 84,509 |
| R3 | fixed-batch 10× | 冻结 | exact repeated batch | `1e-2` | 245,550 |
| R4-pre | 提前启动、已停止的 1× 预跑；不自动纳入正式对照 | 冻结 | 与 R3 相同的 repeated batch | `1e-3` | 20,273 |
| R4 | fixed-batch 1× formal matched control | 冻结 | 与 R3 相同的 repeated batch | `1e-3` | 218,111 |
| R5 | formal 平台后 0.1× decay | 冻结 | 与 R4 相同的 repeated batch | `1e-4` | 291,740（非安全停止） |
| R6 | fixed-batch8 1× | 冻结 | 原 fixed pool 的前 8 条 | `1e-3` | 79,084 |
| R7 | fixed-batch32 random Index seed3101 | 冻结 | 与 R4 相同的 repeated batch | `1e-3` | 81,600 |
| R8 | fixed-pool32 rotating-microbatch8 1× | 冻结 | 四组 8 条循环、逐组更新 | `1e-3` | 378,000 |

正文曲线全部来自各 run 的 `metrics.jsonl`，图表由
[`scripts/plot_router_training_diagnostic.py`](../../scripts/plot_router_training_diagnostic.py)
重建。图中 train KL 是当前训练 batch 上的 `extras.routing_kl`，held-out KL 是固定验证集上的
`extras.eval_routing_kl`；validation LM 使用 `extras.eval_loss`。TensorBoard 用于在线观察，
JSONL 是本文精确数字的来源。

## 附录 C：证据与复现入口

| 编号 | Run 目录 | config SHA-256 |
|---|---|---|
| R0 | [B2 联合训练](../../runs/c06_b2_msa_layer1_full_until_stopped/) | `c493608fc05d4aba743a17828ce747a8939962ab77792d6aa8860b73f27db804` |
| R1 | [Frozen-Main smoke](../../runs/c06_b25_frozen_main_lr_sweep/smoke_1x/) | `8fc79b06119fc7709625094e46ae13340aeae1f3bea21decc74fe9e02912b9d5` |
| R2 | [Frozen-Main 1×](../../runs/c06_b25_frozen_main_lr_sweep/index_lr_1x/) | `15c6da84b6378bb553d999a715b49f0d111a56d68825c155fe10680f658040bd` |
| R3 | [Fixed-batch 10×](../../runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_10x/) | `bf5e2f7d729e32412c29167a8283489df40dbd5d82fd0db1f28d23e7f2662864` |
| R4-pre | [提前停止的 1× 预跑](../../runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x/) | `7224dd573dc077e67257e1e759b91c9a4ee2e681aed28dc87840b03165e3f143` |
| R4 | [Fixed-batch 1× formal](../../runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/) | `f7453f6c7e82683873f10eb833bbf5ac58ad8bb2907a1974da6ba83d0b004a77` |
| R8 | [Fixed-pool32 rotating-microbatch8](../../runs/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/) | `4dd44c7323a9549e3945413446585a0137a16fa873c39ccc184e68c76618b445` |

每个目录包含 `config.json`、`run_manifest.json`、`metrics.jsonl`、TensorBoard event 与
checkpoint。共同起点是 R0 的 `checkpoint_step_20000.pt`。实现入口包括
[MSA projection](../../src/msa_lab/model/msa_attention.py)、
[Routing-KL](../../src/msa_lab/reference/routing_kl.py)、
[训练引擎](../../src/msa_lab/training/engine.py)和
[指标映射](../../src/msa_lab/training/metrics.py)。执行过程保存在
[C06 progress](../course_context/courses/phase2/C06/progress.md)与
[C06 findings](../course_context/courses/phase2/C06/findings.md)。

R4 的离线函数审计原始结果为
[fixed_batch_function_audit.json](../../runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/fixed_batch_function_audit.json)，
SHA-256 为 `c04b1940a444d22e53d44980ce5462491b45515a1f10fd8d79747e460a1c9e9a`；
重建脚本为
[`scripts/audit_router_checkpoint_function.py`](../../scripts/audit_router_checkpoint_function.py)。

第 15 节的逐 token 原始表与汇总分别为
[layer1_step50000_token_effects.csv](../../runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.csv)
和
[layer1_step50000_token_effects_summary.json](../../runs/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json)；
计算脚本为
[`scripts/audit_layer1_token_effects.py`](../../scripts/audit_layer1_token_effects.py)，正文图由
[`scripts/plot_layer1_token_effects.py`](../../scripts/plot_layer1_token_effects.py)从这两份冻结产物生成。

第 16 节的四组结果为
[cohort summary JSON](../../runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_summary.json)、
[compact table CSV](../../runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_table.csv)与
[membership CSV](../../runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_membership.csv)；
阈值、成员划分、汇总和图表统一由
[`scripts/analyze_layer1_token_cohorts.py`](../../scripts/analyze_layer1_token_cohorts.py)生成。

第 17 节的全量异常翻转与固定 controls 保存在
[odd-flip JSON](../../runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.json)、
[flat CSV](../../runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.csv)和
[可读 casebook](../../runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_casebook.md)。
模型回放与图分别由
[`scripts/audit_layer1_odd_flips.py`](../../scripts/audit_layer1_odd_flips.py)和
[`scripts/plot_layer1_odd_flips.py`](../../scripts/plot_layer1_odd_flips.py)生成。

第 18 节的全量选择层审计为
[oracle selection JSON](../../runs/c06_c_historical_paired_audit/layer1_step50000_oracle_selection.json)与
[逐 token CSV](../../runs/c06_c_historical_paired_audit/layer1_step50000_oracle_selection_by_token.csv)，
由
[`scripts/audit_layer1_oracle_selection.py`](../../scripts/audit_layer1_oracle_selection.py)生成。
16 个 support mismatch 的定向重放为
[oracle replay JSON](../../runs/c06_c_historical_paired_audit/layer1_step50000_oracle_mismatch_replay.json)与
[compact CSV](../../runs/c06_c_historical_paired_audit/layer1_step50000_oracle_mismatch_replay.csv)，
由
[`scripts/replay_layer1_oracle_mismatches.py`](../../scripts/replay_layer1_oracle_mismatches.py)生成。

这些 run 的 manifest 记录相同 base commit `b8164e5b25fd4f407e934bfb2068c6a141eeb887`，但运行时
存在未提交修改且没有保存完整 patch。因此 run/config/metrics 可以核对本次结论，历史源码却
不能仅靠该 commit 完整还原；后续实验应把 dirty patch 或源码快照纳入 artifact。

## 附录 D：这类调试记录如何继续写

本案采用的最小结构是：**异常 → 竞争假设 → 最小区分实验 → 关键数据 → 判断更新 → 下一项
判别实验**。一个 run 只是证据，不必单独成文；只有当某个分支形成独立问题、方法和结论时
再拆专题。背景、指标字典、全量配置和溯源信息统一后置，让正文只承担推理。

记录方式参考了 [Google SRE 复盘](https://sre.google/workbook/postmortem-culture/)
对事实、影响与行动的区分，以及 [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)
对 run/config/metrics/artifacts 的组织；监控视角参考
[Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) 与
[ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)。
