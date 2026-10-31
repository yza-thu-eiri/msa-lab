# W06 整合学习版：双层 MSA 的结构、因果传播与切换决策

> **定位**：本篇是一份五章机制深读稿，统一 W06 第一阶段的三张卡与第二阶段的两个专题；不取代原始 Findings/Progress/查账版。快速复习请先读 [V2_QUICK_RECALL.md](V2_QUICK_RECALL.md)（新版先答后核对的四道题；旧 `QUICK_RECALL.md` 留作历史查阅）。历史数字均为**源文记录**，本轮没有重新跑 CUDA，也不宣称已实现完整 final convergence。
>
> 图示导航：[Checkpoint 迁移图](figures/ownership.svg) · [逐层切换时间轴](figures/schedule.svg) · [四状态因果图](figures/propagation.svg)。三幅图只在所属正文位置展示一次。

**先知道这篇在研究什么。** 模型连续经过两层注意力计算，每层都可以选“读取所有过去位置”（完整计算，记作 F），或“只读取选中的位置”（稀疏计算，记作 S）。按前层→后层组合，FF、SF、FS、SS 就是同一模型的四种运行方式，**不是四个分别训练的模型**。这里要弄清：改动前层会怎样影响后层；如果要把两层逐步改为稀疏，哪种方式在达到同一预测质量时累计代价更低。下面才进入训练状态、实验对照与数学公式。

## 阅读导航：先分清五种问题

| 问题 | 应看的章节 | 哪种证据能回答 |
|---|---|---|
| 两层如何用同一模型表达 FF/SF/FS/SS？ | 1 结构和状态 | 配置合同、FF parity、optimizer 映射 |
| 上游稀疏如何影响下游？ | 2 因果传播 | 同权重四态 replay、support/logits 分层量 |
| 同步切换是否更划算？ | 3 动态实验 | 相同 anchor/quality/precision + 累积成本 |
| 真实证据强到什么程度？ | 4 证据层级 | 单例、训练短轨迹、population、评价 dtype |
| P2 Gate 实际允许我们进入哪一步？ | 5 Gate 与迁移 | Gate 文件中的范围与未证列表 |

## 1. 双层模型、执行状态与训练状态所有权

![双层 Checkpoint 迁移与唯一 Authority](figures/ownership.svg)

**先区分“是什么模型”和“怎样执行”。** C07 两个 attention block 都是 dual-path `CausalMSAAttention`：每层拥有 Main Q/K/V/O 与 Index Q/K。FULL/SPARSE 决定 Main 本次看全因果 support 还是被 Index 选中的 support；并不决定某层“是否拥有 MSA”。所以以 layer0→layer1 的顺序，FF、SF、FS、SS 是**同一套参数在四种 execution state 下**的读数，不是四个模型。Mode 由 forward/segment 的配置控制，**不是 Parameter**。这是用户在 C07 激活时专门纠正的架构边界。[[源：C07 Findings]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53)

### 一张 owner 表代替多套重复定义

| 对象 | 应当以谁为 authority | 迁移时可做什么 | 禁止的误读 |
|---|---|---|---|
| 共同 Main、原 layer1 Index | C06 layer1 source checkpoint | 原权重与匹配 Adam 状态保留 | 将两条独立 run 的 Main 混接 |
| 新增 layer0 Index | 新 dual-MSA 的 layer0 | 移植 C06 layer0 Index **weights** 作 initializer | 同时移植另一轨迹的 Adam moments |
| optimizer / scheduler / scaler | layer1 source + 新参数映射规则 | 原参数按名称映射，新 Index state 起初为空 | 因 step 都为 20000 就判两份 optimizer 等价 |
| global step / RNG / data cursor | 唯一的 layer1 训练 authority | 在 prepared anchor 中保持 | 从不同 run 拼完整训练状态 |
| FF/FS/SF/SS / switch time | segment config 与外部 orchestration | 显式切换并记录 intervention | 把调度器塞进模型权重，或把 intervention 说成普通 resume |

原来两条 C06 step-20000 的 FULL run，trainer/RNG/data-generator/scheduler/scaler 可对应，但**共同 Main 和 Main Adam 并不 exact**。因此双层 anchor 以 layer1 为唯一训练 authority，layer0 Index 仅借助历史训练权重提高初始函数质量：held-out layer0 KL 从随机的 **2.989763** 变为移植后的 **0.224693**；layer1 KL **0.248996**、FF LM loss **1.653876** 未变。该事实只说明 initializer 有效，**不能说两个训练轨迹已合并**。[[源：迁移调查]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215)

Prepared dual-FF 的 FF logits 对源 checkpoint **max-abs diff=0**；原 **30** 个参数的 optimizer state 按名字保留，新增两块 layer0 Index 没有旧 moments；随后 20000→20001 CUDA 一步 smoke 成功。这三项分别回答 *FULL 计算不变*、*优化状态映射受控*、*新结构可以执行一步*，不等于未来长期稀疏训练已验收。[[源：迁移证据]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L224)

**三个必须分开的动作**：model-only initialization 只借权重；same-contract exact resume 应恢复 model/optimizer/scheduler/scaler/step/RNG/data cursor 并保持 segment mode；mode intervention 保存这些状态，仅有意修改 `main_modes` 以启动新 segment（如 SF→SS）。C07 使用 `fixed_per_layer` + 外部 segment 串接，而非提前开发在线 controller。双层 routing KL 对两层取 arithmetic mean，并逐层记录 KL、grad、delta；固定两层的 sum/mean 差异只是 `lambda` 重参数化。[[源：Segment 与 KL 合同]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)、[[源：训练 owner]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L205)

**机制自检**：同 step 的两份 checkpoint 哪些字段相同仍不足以拼接 Main Adam？为什么把旧 Index weights 移来却不给它继承 moments？对 FS→SS，恢复了哪些状态、刻意改变什么？

## 2. 四状态怎样识别层间因果传播

![同权重四状态与上下游传播](figures/propagation.svg)

同一个 checkpoint、同一批 held-out、同一精度下重放四态，分解链条：

`layer0 mode → layer1 input → layer1 Router/support → layer1 Main output → residual/logits/NTP`

- **FF→SF**：仅 layer0 变 SPARSE，观察传入 layer1 的连续表示如何变化，以及下游 Router/support 是否跨越 top-k 边界。
- **FF→FS**：只把 layer1 本身切 SPARSE，测量在原始 layer1 输入下的 local sparse effect。
- **SF→SS**：先扰动上游输入再切 layer1，测量在**已变化输入**下的 local effect。
- 四态组合损失的非加性交互 `I = L_SS − L_SF − L_FS + L_FF`。I 的符号本身不能直接命名为“误差放大”或“改善”。

要将**连续变化**与**离散 support 跳转**分开。旧 CPU FP32、batch1 probe 报告 layer1 input ΔRMS **0.215908**、block-output relative gain **1.898**、centered-logit gain **0.773**，同时 support-change=0、Jaccard=1。它证明可以有连续信号传递而没有 top-k 翻转，却**不能据单个样本推断 population 绝无级联**。[[源：单例证据]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L253)

最终 CUDA BF16 population 在 7 个冻结 checkpoint×4 个不重叠 batch 上补齐 **28/28** 审计，报告 upstream-switch 的 layer1 support changed-row **0.228%–0.488%**、Jaccard **0.99597–0.99822**，centered-logit interaction/FF RMS **1.068%–1.454%**。在**这套 tiny 双层、冻结权重与已抽样数据**上，未观察到大规模 support 级联，但交互不严格为零；不能推广为“深层不会级联”。[[源：population 终局]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389)

**机制自检**：如果 block-output delta 比输入 delta 大，support 却 100% 不变，矛盾吗？某些 token 的 top-1 正误方向反转，为什么整体 accuracy 仍可能接近？

## 3. 如何公平比较同步与逐层切换

![实际训练 step 与切换节点](figures/schedule.svg)

研究选择：从**同一 prepared dual-FF anchor** 出发，比较 FF→SS（同步）、FF→SF→SS（先切 layer0）、FF→FS→SS（先切 layer1）；FF→FF 是自然训练对照，**不是第四种切换政策**。外部 orchestration 在 segment 交界通过 intervention 只改变 modes，保留完整训练状态与数据游标。[[源：四路径定稿]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166)

### 先确定估计对象，而不是先挑看起来最低的 loss

**即时冲击**：在某个 checkpoint 做 *zero-update replay*，不更新权重，只更改 mode。**短期适应**：对比随后 100 步的 paired train 及有限 held-out endpoint。**最终效率**：从共同起点达到**同一个预先定义的 SS 目标质量 Q**和稳定持续条件，要比较累计训练 tokens/steps、wall-time、compute proxy；当前 C07 **没有完成**完整的 long-run time-to-final-convergence 证据。[[源：效率纠正]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L89)

若 `n_X` 是 mode X 的训练步数、`c_X` 是定义一致的单步计算成本：

```text
Cost_sync(Q) = n_SS(sync,Q) × c_SS
Cost_SF(Q)   = n_SF × c_SF + n_SS(after SF,Q) × c_SS
Cost_FS(Q)   = n_FS × c_FS + n_SS(after FS,Q) × c_SS
```

**比较基准改变，结论就会反向**。相对于立即同步切 SS，逐层在中间 W 步多付约 `W × (c_F − c_S)`；相对于“继续 FF 等 W 步再同步”，逐层则可能节省同一部分。这里 `c_F − c_S` 指*被切换那一层 Main execution* 的增量，不是将 whole-model cost 平分。[[源：比较对象]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L69)

历史简短比较中：SF→SS 的 hindsight stable point 在 **step20010**；FS→SS 在 **step20100** 仅达到 endpoint 条件，标为 **fallback**。它们来自两条 pilot 各挑一个点的 **hindsight-assisted coarse estimate**，不是全时机网格 `min_t Cost(t,Q)`，也不是仅用过去信息的 online policy。原定最优 oracle 被用户主动降范围；现有证据不支持开发在线 detector。[[源：停止搜索范围]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L125)、[[源：最终规则]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/task_plan.md#L39)

### 数字只在同 horizon、同 dtype、同质量域里比较

| 对照 | 同条件读数 | 合法判断 |
|---|---|---|
| 同步 SS 100步 | paired train gap 从 **0.019704** 到 **0.003325**；held-out FF **1.644766** / SS **1.644956** | 短窗口差距收窄；**不是最终收敛证明** |
| SF→SS vs 同步 step20100 | held-out gap **−0.00043318**；Main pairs **1.09333×**；forward proxy **1.00631×** | 质量收益量级极小，有额外计算开销 |
| FS→SS vs 同步 step20200 | gap **−0.00016937**；Main pairs **1.46667×**；forward proxy **1.03155×** | 比较要用 **20200** 的同步对照，不可与 SF 的 20100 直接排名 |

FS 第二次切换 zero-step jump **0.002788** 小于 SF 的 **0.008180**，但 FS 100步中间态 mean gap **0.008459** 高于 SF 的 **0.001733**。只挑第二次 spike 会忽略长时间支付的中间成本。与此同时，N=128 下 SS 的 Main-only 省约 **65.12%**，whole-model forward proxy 仅约 **1.88%**，而 transparent sparse Reference 的 Python/gather 使 wall-time 另有巨大开销；三种成本口径不可相互替代。[[源：stage100 与代理成本]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L277)、[[源：schedule 结果]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L330)

## 4. 证据层级：什么已经测到，什么只是可能

| 证据层级 | 当前 C07 实际拥有 | 不能升级成 |
|---|---|---|
| 结构与状态合同 | FF parity、迁移参数映射、20000→20001 smoke | 证明多机/FSDP 迁移或生产训练完整可靠 |
| CPU FP32 single probe | 同权重四态的分层张量/Support 变化 | 人群范围稳健性 |
| CUDA BF16 frozen population | 7 checkpoints×4 batches=28/28，描述 support、interaction、top-1 flip | 不同 seed 的置信区间、训练过程的恢复速度 |
| Training short trajectory | 每5步 paired train point 与少量 held-out endpoint | 同 cadence held-out time series 或 final SS 收敛 |
| FLOP/逻辑成本模型 | Main pairs、whole forward proxy 和 N 外推 | 真实 GPU kernel 速度、backward/通信成本 |

这也是为什么早期 **SIGILL**（当时 population 无聚合）与后来 **28/28 完成**不构成最终结果矛盾：是两次不同时间点的状态。对精度亦然：训练内 token-stream eval 是 FP32，独立 standalone 进入 BF16 autocast；曾有约 **5.96×10⁻⁴** 差异，已经大于各路径的微小 loss 排名。即使 checkpoint model tensors exact，也**不能混合评价 dtype 排名**。[[源：评估口径]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)、[[源：最终 population]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L240)

特别要保留：冻结 checkpoint 的 population **横截面** 与训练期间的 **recovery time series** 是两个不同统计对象。C07 的 train 每5步有点、held-out 只有少数 endpoints；因此不应写成“已经证明同步在 held-out 上恢复得最快”。[[源：恢复时序缺口]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)

## 5. Phase 2 Gate：可迁移能力与未来回访条件

Gate P2 原始记录 **PASS**，历史汇总显示 **77 tests passed**；但该 Gate 的边界是 tiny/Reference、两层 mode/gradient/state、短程训练和有限的跨模式对照，**不是** long-context、四层以上、生产稀疏 CUDA Kernel、长期 language quality 或 fully normalized time-to-final-convergence 的证明。[[源：Gate Handoff]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1)、[[源：Scope Matrix]](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/findings.md#L39)

**P3/P4 可以继承的不是 77 这个数字，而是三项可重新验证的合同**：

1. 参数/优化状态迁移必须有单一 authority、明确何者是 initializer、何者 exact-preserved，切换时只修改授权字段。
2. 四状态的局部、累计、非加性测量必须同 checkpoint / 数据 / dtype，单例、population、训练轨迹不能互相偷换。
3. 训练策略以共同质量下的**累计成本**为核心；复杂在线策略只有在已证明值得追逐的 offline gap 出现后才有工程价值。

**重开条件**：四层/更深的 support 连锁、明显恢复时间延长、切换顺序在同条件下出现大到超过观测噪声的收益、或完成更高效 GPU backend 后真实 kernel cost 改变。没有触发时，当前两层模型优先使用同步切换作为**工程默认**，并非数学上的全局最优。

## 附：保真边界与深查入口

- 需要追原实验与所有修正历史：先看 [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L1)、[C07 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L1)、[Gate Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1)，再查原 Router Playbook 主案 VII。
- 需要更细的契约推导：[STATE_OWNERSHIP_AND_MIGRATION.md](STATE_OWNERSHIP_AND_MIGRATION.md) 和 [SCHEDULE_EXPERIMENT_DESIGN.md](SCHEDULE_EXPERIMENT_DESIGN.md) 仍保留；本篇统一阅读顺序，不删来源长文。
- local-only `runs/c07_*` 和原始 Codex 会话的缺口保留在 [LOCAL_CODEX_FOLLOWUP.md](LOCAL_CODEX_FOLLOWUP.md)，不因为这次视觉整合而改写为已独立复现。
- **本篇为 W06 候选，尚未经用户 ACCEPTED 或 W90 归位；不更改活动学习分支。**
