# 层位置、GQA Head 分歧与 Router Teacher 的拟合难度

**核心命题（source-reported controlled comparison + hypothesis）**：即便共享 Index 维数、初始化、数据和 Main 的 FULL 语义，两层的 Routing-KL 学习轨迹也可能差异巨大。Teacher 的**整体 entropy / sharpness 不是充分解释**；GQA group 内不同 Q heads 的分歧及其概率混合，是需要单独测量的函数目标复杂度。

## 历史对照的真正控制条件

C06 初期只训练了零下标 layer1，于是其 frozen-main fixed32 平台约 `0.205` 原本**不能**推广到任意层。后续增设 layer0 FULL-only matched control，两个配置只改变 `msa_layer_id` 和 `run_dir`；初始 Main/LM 相同、Index 初始化逐元素相同、FULL logits 与 Dense parity、首批训练数据 hash 相同。训练中 CUDA 数值路径不保证 bitwise-equal，因此这些是 construction/data fairness，不是整条优化轨迹 exact-equal。

| 观察口径 | Layer0 | Layer1 |
|---|---:|---:|
| step 900 held-out Routing-KL | 0.23825 | 0.05623 |
| step 10,000 held-out Routing-KL | 0.10916 | 0.19967 |
| step 50,000 held-out Routing-KL | **0.06836** | **0.29597** |
| step 50,000 teacher entropy | **1.0341** | **1.6097** |
| step 50,000 teacher top-1 mass | 0.6391 | 0.4603 |
| 同 group 两 Q heads 的平均 JS divergence | **0.2562** | **0.3605** |
| 同 group 两 Q heads 的 top-1 identity agreement | **43.99%** | **22.64%** |

Layer0 初始 KL 较差，之后持续改善；layer1 最初近乎对齐，随 teacher 训练逐渐落后。到 step50k，**更尖锐的 layer0 teacher 反而更容易拟合**。不能以“teacher 越尖越难学”单因素解释层差异。

## 为什么 Head 分歧值得研究

Routing teacher 的合同是 **每个 Q head 先 softmax，随后按 GQA group 对概率取平均**，而不是先平均 logits 再 softmax：

`P_teacher(group) = (1/G) Σ_g softmax(S_g)`

Index student 则须用当前受限的 group-level Qidx / shared-Kidx 函数族产生一份分布。即使两个 Q heads 各自给出清晰尖峰，**它们尖峰的位置不同**，平均后的 teacher 也可能形成一个较难由同一受限参数化表达的混合目标。当前 layer1 的 head-JS 更大、top-1 一致率更低，**支持**这一机制假设。

**不能直接宣称**：这是已经证明的唯一因果机制；已排除 Index rank、shared K、层输入分布、teacher 学习动态或优化器的其他作用；layer1 的 `didx=16` 本身存在普遍容量下限。历史只提供层位置配对与离线 head-disagreement 证据，没有完整多因素消融。

## 对未来系统/课程的迁移

- **P3/P4**：Index Kernel 的数值与性能 parity 不能只看某一层；在合法相同 support 下要区分路由器分布差异和算子实现差异。
- **深层 Router 实验**：固定一组可比较的层位置、checkpoint/精度与 held-out population，记录 per-head teacher disagreement、group teacher entropy、Router KL、Coverage 与 target NTP。只有当真实任务后果构成问题时，才考虑 `didx`、teacher 聚合、共享 K 的单变量消融。
- **不要把学习目标当成任务指标**：layer0 与 layer1 的 paired FULL/SPARSE active NTP gap 在 50k 分别为 +0.006429 与 +0.015063，但这包含层位置的下游消费者差异；不能用两点拟合出结构普遍规律。

## 关联与证据

[Router 参数与函数平台](optimizer-function-gap.md) · [GQA 数学共享与物理数据](gqa-sharing.md) · [Routing 与任务后果](routing-evidence.md) · [跨层切换](sparse-transition-dynamics.md)

**来源（全部 source-reported，本轮未复验 raw runs）**：

- [C06 Findings · Layer-position evidence gap](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L293)：对照条件、学习曲线、teacher entropy 和 GQA head disagreement。
- [C06 Progress · matched layer0 control](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/progress.md#L515)：最初相同来源、配置变化及 step50k 读数。
- [C06 Findings · paired FULL/Router-SPARSE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L357)：同样 held-out stream 的 layer0/1 两个 checkpoint 的差异。
