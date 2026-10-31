# P2-C04/C05：Routing-KL、训练模式切换与精确恢复

**W03 技术复习手稿 · v2（用户待验收）**

**先说清楚在做什么。** 训练时有两部分：一部分（Index）负责挑选哪些位置值得看；另一部分（Main）读取这些位置并计算注意力。正常语言预测的误差，不会自动通过“挑出的整数块编号”告诉 Index 如何挑得更好。因此本项目额外使用一项训练误差（Routing-KL），让 Index 在已经选中的位置内模仿 Main 的注意力分配。另一个问题是训练中断后如何接着跑：不仅要恢复模型的数值，还要恢复**下一次怎样更新参数、使用哪批数据和哪组随机数**。以下再进入准确的梯度公式与恢复流程。

本稿只回答三个可迁移的工程问题：**Routing-KL 的梯度究竟应该更新谁？为什么 FULL→SPARSE 的切换不需要额外保存模式状态？如何保证 checkpoint 恢复后继续的是同一条训练轨迹？**

讨论范围是 C04/C05 当时的 Reference 与单层训练测试；历史测试证据不等于今天重新执行，也不代表生产级分布式恢复已经验证。

## 1. Routing-KL：既要教会 Index，又不能让教师跟着答案移动

### 1.1 在比较什么？

Main attention 负责计算真正参与语言建模的注意力结果；Index 是稀疏选块的辅助路径。Routing-KL 的目的不是让 Index 直接预测下一个 token，而是**让 Index 在当前可见的 token 上拟合 Main attention 的概率分布**。

设当前 query 在因果约束和块选择之后实际可用的 token 位置集合为 \(S\)，即 effective token support。比较必须在**同一个 \(S\)** 上进行。

对于分组查询注意力（GQA），一个 KV head 对应 \(G\) 个 Query head。Main teacher 先对每个 Query head 的 selected-token logits 独立 softmax，再在这 \(G\) 个概率分布之间求均值：

\[
P_{\mathrm T}=\frac{1}{G}\sum_{g=1}^{G}\operatorname{softmax}(z_g^{\mathrm{Main}}|_S),
\qquad
P_{\mathrm I}=\operatorname{softmax}(z^{\mathrm{Index}}|_S).
\]

不能把 teacher 改成 \(\operatorname{softmax}(\frac1G\sum_g z_g)\)：**平均概率**与**平均 logits 后再 softmax**在一般情况下不相等。Index 的 student 是 token-level 的 Index Q/K 分数，不是选块过程使用的 Midx/BlockMax 排序分数。

### 1.2 KL 的梯度为什么只应该更新 Index？

单行损失使用 forward KL：

\[
D_{\mathrm{KL}}(P_{\mathrm T}\Vert P_{\mathrm I})
=\sum_{j\in S}P_{\mathrm T,j}\log\frac{P_{\mathrm T,j}}{P_{\mathrm I,j}},
\qquad
\frac{\partial D_{\mathrm{KL}}}{\partial z_j^{\mathrm{Index}}}
=P_{\mathrm I,j}-P_{\mathrm T,j}.
\]

这个梯度有明确方向：在某个位置上，Index 分配的概率高于 teacher，就降低相应 logit；低于 teacher，就提高它。这里的前提是 **teacher 固定**。

为此有两道不同位置的梯度屏障：

```text
同一份 attention 输入 x_attn
       │
       ├── Main Q/K → teacher probabilities → detach ──┐
       │                                                │
       └── x_attn.detach → Index Q/K → student probs ── KL
                               ↑                        │
                               └──── KL 梯度更新 Index ─┘
```

- `P_teacher.detach()`：不让 Routing-KL 反向更新 Main Q/K，否则 teacher 可能跟着 student 一起改变。
- `x_attn.detach()`：不让 Index 路径的 Routing-KL 梯度继续传入共享 backbone；但 **Index Q/K projection 本身仍可更新**。
- Main 与共享 backbone 仍可由语言建模损失更新。阻断的是 **Routing-KL 的梯度归属**，不是冻结整个模型。

这两次 detach 的控制对象不同，不能互相替代。

### 1.3 两个容易误判的边界

**固定 support 不等于没有 Index 学习。** 如果外部指定 `fixed_block_ids`，只是跳过动态选块；计算 KL 时仍需要 Index Q/K 为这些已选 token 产生 student logits，因此仍可训练 Index。**谁选出 support**和**谁在 support 内接受概率监督**是两项不同职责。

**selected-support KL 有监督盲区。** 它只告诉 Index：已选中的 token 之间如何分配相对概率。一个重要 block 如果根本没有入选，便不在当前 KL 的概率比较域里；这个损失无法直接告诉 Index“你漏了那个 block”。因此不能仅凭 Routing-KL 降低就证明全局选块正确。

最后的 scalar loss 是：先沿每行的有效 selected tokens 求和，形成每个 `[batch,query,Hkv]` 行的 KL；再对非空有效行平均。**不是再除一次 selected-token 数量**。空行不进入均值；全空时产生与自动求导兼容的零标量。

**工程边界**：C04 的实现用于验证正确性，并非高性能 GPU Kernel。它使用稠密的 token support、gather 中间张量和重复 QK/softmax，不能据此评价稀疏注意力的最终吞吐性能。

## 2. FULL→SPARSE：切换的是执行路径，不是模型参数身份

### 2.1 训练中的时间由谁定义？

`TrainerState.global_step` 表示**已经完成的 optimizer 更新次数**。下一次 forward 的执行模式由训练步数和配置共同决定：

\[
\operatorname{mode}(s)=
\begin{cases}
\mathrm{FULL}, & s<\mathrm{warmup\_steps},\\
\mathrm{SPARSE}, & s\ge\mathrm{warmup\_steps}.
\end{cases}
\]

例如 `warmup_steps=2`，四次 forward 使用的顺序是 `FULL → FULL → SPARSE → SPARSE`。因为 `global_step` 在 optimizer.step 完成后才递增，**等于阈值时就是第一次 SPARSE**；`warmup_steps=0` 时从第一步直接 SPARSE。

**用普通时间线检查一次（构造例子）**：`s` 是**已经完成**的参数更新次数，所以接下来是**第 `s+1` 次 forward**，不是第 `s` 次。当阈值改为 `warmup_steps=5`，在 `s=4` 的安全位置保存并恢复：

| 恢复后即将执行的计算 | 已完成次数 `s` | 执行模式 | 该次更新完成后 |
|---|---:|---|---:|
| 第 5 次 forward | 4 | FULL（`4<5`） | `s=5` |
| 第 6 次 forward | 5 | SPARSE（`5≥5`） | `s=6` |

把“**目前已经完成几次更新**”和“**下一次是第几次计算**”分开，就不会把第一次 SPARSE 错提前一步。

这个设计的重点是**单一状态权威**。模式本身是从 `global_step + warmup_steps` 推导的结果，不应再保存一个可与步数相矛盾的独立 `mode`。但 `warmup_steps` 会改变训练轨迹，所以必须参与 resume 配置兼容性检查。

### 2.2 FULL 和 SPARSE 实际改变了什么？

两种模式共用同一个 `CausalMSAAttention` module、同一套 Main Q/K/V/O 参数和输出投影。改变的是 **Main attention 的计算路径与参与 KL 的 support**。

| 执行问题 | FULL | SPARSE |
|---|---|---|
| Main 看哪些位置 | 全部因果可见 token | 选中块展开后的合法 token |
| Main 算法 | dense causal attention | gathered sparse attention |
| Routing-KL 的 teacher/student 比较域 | 全因果 support | 当前 selected support |
| 有 KL 时是否计算 Index Q/K | 是 | 是 |
| 正常情况下是否运行动态 Top-k 选块 | 不需要 | 需要；也可使用外部固定块 |
| 是否共享 Main 参数与输出投影 | 是 | 是 |

容易混淆的两个细节：

- FULL 模式可以计算 Index Q/K 来做全因果 support 上的 KL，但**正常训练不需要运行 BlockMax/Top-k**。如果为了诊断额外计算了选块 metadata，它也不控制 FULL Main 的输出。
- `FULL + fixed_block_ids` 是被拒绝的组合，不能悄悄忽略 sparse 选块参数。SPARSE 的 fixed-block 回放才允许跳过动态选择。

历史 C05 用**单层、短训练的测试装置**验证：切换前后是同一个 module、同一批 Parameter 对象。它证明了切换控制和接线，不证明当时整个生产训练引擎已完成多层 MSA 训练，也不证明 Router 质量提升。

## 3. Checkpoint：恢复模型和恢复训练不是一回事

### 3.1 为什么只加载权重不算 exact resume？

`initialize_model_from_checkpoint` 只拿到模型参数，相当于**从已有权重开始一个新实验**。优化器的动量/Adam 统计、学习率位置、随机数状态和数据读取进度仍可能重新开始。

`exact resume` 的目标更严格：在某个 optimizer 更新已经完成的安全保存点中断，重新加载后，下一步的执行模式、数据、随机操作和更新轨迹应当与**没有中断时**一致。

保存时至少有一个一致的逻辑切面：

| 状态 | 在 checkpoint 中代表什么 |
|---|---|
| 模型权重、optimizer、scheduler、scaler | 已完成第 \(s\) 次更新后的状态 |
| `TrainerState.global_step=s` | 已完成 \(s\) 个 optimizer step |
| 全局随机数状态、数据生成器游标 | 下一次随机操作和下一批数据的起点 |
| 与训练轨迹有关的配置 | 包括 `warmup_steps`，保证恢复后模式决策不变 |

不需要保存独立的 runtime mode；下一次 forward 的模式由恢复后的步数与配置重新计算。

### 3.2 为什么 RNG 的恢复顺序有意义？

重新构造模型和训练对象本身可能消耗随机数。如果先恢复随机数、再初始化模块，模块初始化就会把随机序列提前消耗掉，后续 dropout、采样或其他随机训练操作可能与未中断路径错位。

因此应先构造训练对象，加载模型与 optimizer 等 state，**最后恢复全局 RNG 与数据游标**。这不是单纯“多存几个字段”，而是保证恢复点与下一次操作之间的时间语义一致。

历史 C05-D 将保存点分别放在 FULL 内、刚好切换时、SPARSE 内，对比 uninterrupted 与 split/reload 的 mode 顺序、参数、optimizer、调度器和随机/数据状态；这些测试在当时的**同一单层构造合同、安全保存点**下通过。

这个证据**不覆盖**任意指令位置的崩溃恢复、checkpoint 文件原子写入、断电恢复或分布式多卡状态一致性。

## 4. 留给后续工程实践的三个检查原则

1. **损失与参数归属分开**：Router 监督是否正确，要同时检查监督域、teacher/student 的概率语义以及梯度有没有泄漏到 Main/backbone。Forward 数值正确不等于 backward ownership 正确。
2. **控制状态与执行结果分开**：保存决定模式的最小事实，避免额外持久化一个可能与事实冲突的派生值。FULL/SPARSE 切换不能暗中替换参数对象。
3. **恢复完整状态与初始化新实验分开**：精确恢复应检验 optimizer、RNG、数据游标和下一次 mode，而不是只比某个 checkpoint 的模型权重。

### 三个无提示复习问题

1. 若把 `x_attn.detach()` 去掉，Routing-KL 可能错误地更新哪里？为什么仅保留 `P_teacher.detach()` 还不够？
2. `global_step=warmup_steps` 时为何必须执行 SPARSE？若再保存一个独立 `mode`，会制造什么一致性风险？
3. 从 checkpoint 恢复出的模型权重完全相同，为什么下一步训练仍可能不同？请从 optimizer、RNG、数据游标各举一个原因。

---

**来源与版本**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；主要依据 `P2_C04_ROUTING_KL_DESIGN_TASK.md`、`P2_C05_WARMUP_SWITCH_RESUME_TASK.md`、C04/C05 的 `findings.md / progress.md` 与冻结 Reference/训练状态源码。详细来源位置和例外保留在 W03 `CLAIMS.md`、`SOURCES.md` 中。

**证据状态**：冻结 GitHub 必读资料已核对；历史本地 Codex session、原始运行输出与部分完整对话仍待补充。此稿是**供复习的候选**，不表示你现在已无提示掌握，也不自动进入最终知识库。
