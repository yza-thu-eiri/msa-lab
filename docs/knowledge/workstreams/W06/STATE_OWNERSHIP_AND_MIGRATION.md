# W06 专题一：双层 MSA 的状态所有权与迁移

> **用途**：为 P3/P4 的 checkpoint/resume、分布式训练、模型演进提供一张能重新推导的 owner 地图。这里讨论的是 C07 **原始文档记录的设计与实测**，并未重新运行 CUDA，也不修改课程源码。原有 [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L25) 保留全部过程；本文不是第二份章节总结。

## 1. 先把两种“状态”拆开

**结构状态**：双层都是 `CausalMSAAttention`，每层有 Main Q/K/V/O，以及各自 Index q_idx/k_idx；即使某层设为 FULL，Index 并没有变成另一个结构。FF/SF/FS/SS 仅是**相同模型权重**下两个 Main execution modes 的组合。以 layer0/layer1 的顺序读字母：SF = layer0 SPARSE / layer1 FULL，FS 反之。mode 不是 Parameter，不需要随 model state_dict 持久化。

**训练状态**：model weights、optimizer 的参数状态（Adam moments）、scheduler/scaler、global step、global RNG、data generator/cursor 与 segment config 都有各自的 owner；同样的 step 数不使这些东西天然兼容。source code 里的 “checkpoint” 也不意味着任何两个 checkpoint 都能拼接成新训练状态。

### 角色矩阵

| 对象 | Owner / authority | 允许的操作 | 不能做的事 |
|---|---|---|---|
| 两层 Main 权重 | 构建后的同一模型；迁移时选**一个**共同训练源 | Dense layer0 Main → MSA FULL 的 Main 参数一一映射，保存原 layer1 Main | 用两个 step20k 的 checkpoint 混接 Main 当作同一 trajectory |
| layer1 Index | layer1 source checkpoint | 保留其权重与 Adam state | 因层名类似就混用 layer0 optimizer moments |
| layer0 新 Index | 新 dual-MSA 结构 | 从旧 layer0 Index *weights* 移植作初始化 | 顺便移植来自另一条 trajectory 的 Adam moments |
| optimizer 参数组与 moments | 新双层 engine；旧对象按 parameter name 对齐 | 对原参数继承 matching state；新增两块 layer0 Index 从 empty optimizer state 开始 | 以位置顺序盲拷贝 state，或假装新旧结构完全相同 |
| scheduler / scaler / global step / RNG / data cursor | 唯一 layer1 authority source | 构造经过审计的 prepared dual-FF checkpoint | 从不同 source 分别拼 global step 与数据游标 |
| `main_modes` | segment 的训练配置与外部 orchestration | 一个 segment 内固定 FF/FS/SF/SS；切换时显式 intervention | 把在线调度器硬塞进模型 weights，或把切换伪装成 same-contract exact resume |
| 每层 routing KL 与梯度诊断 | engine 从各 layer aux 收集 | 各层单独记录，聚合时使用 arithmetic mean | 用 aggregate KL 掩盖 layer0/layer1 各自走势 |

Owner 的原始推理：[旧单层 ownership audit](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L30)、[learner 对双层语义纠正](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53)、[双层训练 contract](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L205)；移植实证：[checkpoint authority & migration](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215)。

## 2. 为什么“两个 step 20000”不等于“同一个 state”？

C06 分别训练的 layer0 / layer1 两条 FULL run，文档记录 trainer step、global RNG、data-generator state、scheduler 与 scaler 都 exact；**但共同 Main weights 和 Main Adam state 不 exact**。这个例子否定了“global step 一样就可以无损 merge”这一常见猜想。

按 C07 的选择，**layer1 source 是唯一训练 authority**。新的双层结构只使用 layer0 checkpoint 的 Index **weights** 作为 initializer。这个权重移植在 layer1-authority Main 上有明确收益：held-out layer0 KL 从随机初始化的 **2.989763** 降至 **0.224693**；layer1 KL 仍为 **0.248996**，FF LM loss 仍为 **1.653876**。但它仅证明“初始函数更接近 teacher”，不证明两条 optimizer trajectory 已经统一。

> 对自己的判断题：若 layer0 与 layer1 各自在 step20k 学得很好，把两个 Adam 的指数动量也拼进去是否更能保留学习？**不成立**；moments 属于各自历史参数轨迹，在新的共同模型上没有保证语义一致。

来源：[迁移前两条训练链的区别](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215)、[held-out KL 与 authority 保持](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L224)、[本地历史实施记录](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L112)。

## 3. 可重建的迁移过程与验收证据

```text
C06 layer1-only @ step20000
 ├─ owns: layer0 Dense Main, layer1 MSA Main/Index
 ├─ owns: matching Adam states, scheduler/scaler, RNG/data cursor, step
 └─ migrate model structure: layer0 Dense → layer0 MSA (same Main)
                  + add layer0 Index weights ← C06 layer0 Index
                  + initialize NEW optimizer states for new Index params
                           ↓
             prepared dual-MSA / FF anchor
                    exact FF logits vs source
                           ↓
                CUDA 1-step resume smoke
                     step20000 → 20001
```

文档记录 prepared dual-FF 的 **FF logits max-abs diff = 0**；原 **30** 个参数的 optimizer state 通过 *parameter name* 对齐保留，新 layer0 Index 的两块参数 state 为空；CUDA 20000→20001 smoke 通过。这三项是不同层面的证据：

1. **FF parity**：当前 Dense GQA 与 MSA FULL 走同一 `DenseSDPABackend`，Main parameter name/shape 一致，新增 Index 不影响 FULL Main 的 logits。它验证结构转换的计算不变性，并不验证未来 SPARSE 表现。
2. **参数状态移植**：旧参数的 state 逐一对齐，新参数故意不继承无效 moments。它验证迁移规则，而不是全量新模型训练已经稳定。
3. **一步训练运行**：扩展后的 optimizer state 可以被当前 engine 加载并推进一步；**smoke 不是四条 schedule 的正式训练数据**。

来源：[Dense/Full backend 一致性](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L182)、[迁移读数与状态验证](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L224)、[40/40、anchor、smoke 的阶段记录](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L118)。

## 4. 要明确区分三种 checkpoint 动作

| 动作 | 哪些状态会变 | 何时才合法 |
|---|---|---|
| **Model-only initialization** | 只引入选定权重；新 optimizer 与 training stream 不等于旧实验 | 从模型权重启动新的研究，不许叫 exact continuation |
| **Exact resume** | 恢复完整 model/optimizer/scheduler/scaler/step/RNG/cursor，**segment contract 不变** | 中断后继续**同一个** FF/FS/SF/SS segment |
| **Mode intervention** | 保留上述数值状态，仅显式改变 segment `main_modes`，并记来源与新旧 mode | 实验设计中的 `SF→SS` 或 `FS→SS`，不是 ordinary resume |

C07 的最小设计是 **segment 内固定 per-layer modes，segment 间由外部 orchestration 切换**。当时没有证据需要把 stability-triggered controller 实现在模型里。历史 progress 记载过构造四份 stage100 config 和 intervention checkpoint（只改 `main_modes`）。

来源：[四条路径与 segment owner](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)、[hindsight 规则收敛](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L138)、[intervention、正式 stage100 启动](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L123)。

## 5. KL mean 与观测层级，不能靠一项总值代表全部

双层 aggregate `routing_kl = (KL_0 + KL_1)/2` 是当前固定层数的约定；相对 `KL_sum`，系数 2 可以用 routing `lambda` 完全重参数化。**不同层使用不同 `lambda_l`** 才是新建模自由度，C07 第一版没有引入。

同样，aggregate loss 负责优化目标，**逐层 KL、Q/K gradient、parameter delta、support/logit error** 负责定位哪一层在变。不能用“总 KL 下降”推断两个 Router 均有改善；更不能比较 FULL 与 SPARSE 不同 support 上的 KL 值后断言某个 Router 本体变好。

来源：[两层 KL 选择](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53)、[日志/梯度逐层可观察](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L205)、[不同 support 测量域提醒](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L277)。

## 6. 未来迁移到 P3/P4 时真正要记住什么

- **语义一致性比字段名一致更重要**：state_dict 可加载≠连续优化合法；移植时必须证明 authority、参数映射和数据/优化状态的合同。
- **训练策略应在模型外面**：model 是带可控 execution mode 的计算对象；切换策略是产生 mode 的 decision/orchestration，当前未实现通用 controller。
- **逐层可观测性**：从单层扩到多层，路由 KL/gradient/delta 不能只保留 aggregate；否则失去错误归因能力。
- **当前限制**：这套迁移只在 tiny 两层、当前 DenseSDPA Backend 与 C07 的实例中得到文档实测；未来更换 backend 或进入 FSDP/多机，需要重新定义 parameter/state ownership 与 parity 规则，**本章未验证那些系统**。

**三道不看资料的复习题**：

1. 同 step 的两个 checkpoint 哪些相同仍不足以允许合并 Adam？解释其参数历史含义。
2. 请说出旧 layer0 Index 的 **weights** 可以复用、但 **Adam moments** 不复用的理由和最窄验收证据。
3. `FS→SS` 的过程中，有哪些状态必须保持 exact，哪个字段被有意改变？为什么不能叫 exact resume？
