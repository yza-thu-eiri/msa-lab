# P3-C04 S03 · Learner 编码错误、机制缺口与复习卡

> **用途**：在 S04/C05/C06 和后续 Triton Kernel 编写中反复回访。本文件记录真实发生过的误解、代码疏漏、解释造成的混乱，以及可验证的复习动作；不是 S03 算法重新设计书，也不是性能报告。
>
> **复盘范围**：2026-11-12 的 P3-C04 S03 learner-owned Sparse Main Forward 对话、最终源码、C04 `progress.md` / `findings.md` 和已归档的两套 GPU 正确性证据。
>
> **证据锚点**：`learn/phase3`，commit `56a3fadbf304028117401c584e56d23869d916ac`；`n34` / `n256` 固定支持集 O/LSE mismatch 均为 0，运行 exit code 0。原始日志在 `runs/p3_c04_sparse_main_learner/` 的时间戳目录。

## 0. 核心诊断：理解与代码表达之间存在不稳定桥接

这次并不是“不会 Softmax”或“写不出 Triton”。Learner 已经能够解释 GQA、Selected Block、Online Softmax，并最终亲自完成整个 Kernel；更明显的短板是**在新代码情境下，从全局 Tensor/数学公式到 CTA ownership、局部矩阵 Shape、逻辑坐标、Stride、Mask、递推状态的映射还不够自动化**。

把问题分为四级，不把所有错误都算作同样程度的“不会”：

| 层级 | 本次表现 | 严重度/后续动作 |
|---|---|---|
| A. 语义与 Tensor 映射 | Query Token / Query Head / M 轴曾混淆；CTA 的 Q 实际 Shape 曾被回答为 `34×64` | **最高优先级**：必须练到脱离代码也能还原 |
| B. 有效性与数值约束 | Head ownership 与内存合法性混淆；Load 0、Score -inf、Online Softmax NaN 的因果链起初不稳 | **最高优先级**：训练“什么条件排除谁、在哪一步排除” |
| C. 算法状态的提取与实现 | `m/l/acc` 数学可恢复，但 `alpha` 符号、`m_new` 合并、`acc` 广播出现错误 | **高优先级**：短时闭卷写出递推及 Shape |
| D. Triton/API/笔误 | `range` 与 `tl.arange`、Stride 字母、`score`/`scores`、`.to(tl.float16)`、`[:,None]` | **中低优先级**：用局部 Patch 练习，不需要重讲 Attention |

**已有能力**：能持续进行数学推导；能纠正导师提供的错误架构与过度脚手架；在清晰变量合同下可手写核心 Kernel；能根据两套独立 Reference 的实际证据收口。**尚未证明**：隔周闭卷重写、`B>1`/任意 block size 的泛化、真实 C03 producer 集成、硬件效率。

---

## 1. 真实错误与纠正记录

以下“曾出现”指聊天中明确出现过的写法或回答；它们已在后续讲解/最终代码中修正。前提不清导致的答题误解单独标注。

### A. 全局维度 → CTA → 物理 Tile（最高优先级）

**A1. Query Token 与 Query Head 混淆**

- **曾出现**：把 `q_row_offset = query_tile_id * BLOCK_M + tl.arange(...)` 或 `q_ids = BLOCK_M * q_id + q_pos` 直接搬进 C04；认为一行自然就是一个 Query Token。
- **根因**：沿用了 Dense FA2 的 M 轴映射，没有先重建当前 CTA ownership。
- **当前合同**：`Q[B,N,Hq,D]`；一个 CTA 固定 `(b,qtoken,hkv)`；其真实 Q 是 `[G,D]`，`G=Hq/Hkv`；M 轴展开**组内 Query Heads**，物理 Q Tile `[BLOCK_M,BLOCK_D]`。
- **复习触发**：给任意 owner，先画出哪些全局轴固定、哪些轴在 CTA 内展开，再回答计算矩阵 Shape。

**A2. `d_model` 与 `head_dim` 混淆**

- **曾出现**：熟悉整体 `Q[N,D]`，却不确定代码里的 `D` 是 hidden dim 还是 d_model；对 Head 轴为何存在感到困惑。
- **纠正**：`X[B,N,d_model] -> Q_proj[B,N,Hq*D] -> Q[B,N,Hq,D]`；当前 `D=64` 是每个 Head 的特征长度，不必等于 `d_model`。`Hq*D=d_model` 只是常见配置，不是普遍恒等式。
- **复习触发**：不同 Hq/Hkv 下描述一个 Query Token 有多少条 Q 向量、每条多长、共享哪条 KV Head。

**A3. CTA Program ID 的一维展开和反解不熟**

- **曾出现**：`query_id` / `hkv_id` 的整除项混入了 B 维，不能稳定从一维 pid 还原 `(b,q,hkv)`。
- **纠正**：本次 flatten 约定 `pid=(b*N+q)*Hkv+hkv`；取 `hkv=pid%Hkv`，`q=(pid//Hkv)%N`，`b=pid//(N*Hkv)`。Flatten 次序可选，但 decode 必须匹配。
- **复习触发**：`B=2,N=3,Hkv=2,pid=9`，无提示算出 `(b,q,hkv)`。

**A4. Ownership Mask 与全局 Head 边界混淆**

- **曾出现**：写 `hq_valid = hq_ids < num_query_heads`，或者 `m_slots < Hq`。
- **问题**：一个 Head 编号在 Q Tensor 中合法，不代表属于**当前 CTA 的 GQA Group**。例如 Hq4/Hkv2/G2，CTA hkv0 的 Head 2/3 是合法地址，却属于另一个 CTA。
- **纠正**：在当前固定 GQA 条件下，`hq_valid = m_slots < G`。它首先是计算归属判断，也用于当前 Head Load/Store 安全。
- **复习触发**：给出 `hkv_id=0, G=2, BLOCK_M=16`，逐行标出地址合法性与 CTA 归属，解释二者区别。

### B. 索引、Sparse Metadata 与 K/V Gather（高优先级）

**B1. 对变量的层级缺少稳定命名**

- **曾出现**：在 `q_row_offset`、`q_id`、`hq_ids`、`m_pos`、`head_slots` 之间反复切换，不容易从名字判断是否是逻辑坐标、Tile 槽位还是地址。
- **确认的命名原子**：`qtoken`＝序列上的 Query Token；`hq`＝Query Head；`hkv`＝KV Head；`m/n/d_slots`＝物理计算 Tile 槽位；`*_id(s)`＝逻辑编号；`*_offs`＝元素偏移；`*_valid`＝坐标条件；`*_load_mask`、`*_store_mask`＝操作条件；`*_value`/`*_tile`＝实际计算值。命名一致性比长度和美感重要。
- **Stride**：`q_stride_t` 是 Q 原始 Token 轴的**元素跨度**；`n_slots` 是当前 Key Tile 的计算位置，不能混为同一概念。

**B2. 全局地址与二维广播偶发疏漏**

- **曾出现**：Q 地址只写 Head 和 D，漏掉 `b_id` / `qtoken_id`；`d_slots` 错乘 `q_stride_t`；使用局部 `m_slots` 而非映射后的 `hq_ids`。
- **纠正**：全局 `Q[B,N,Hq,D]` 的四个坐标都要乘对应 stride。固定 CTA 坐标贡献标量偏移；Head/D 展开成二维 `[M,D]`，广播对齐。
- **复习触发**：只给 Tensor Shape 与 owner，不给公式，独立写出 Q/K/V/Metadata/O/LSE 五种偏移，逐项标注 Shape。

**B3. Selection Slot、Block ID 与 Key Token ID 一度混在一起**

- **曾出现**：纸面题 `block_ids=[0,2]`、`s_id=1` 时，答成 `blk_id=1`；但那道题的前提交代不够清楚，之后代码已经正确从 metadata 中 `tl.load`，**不应作为持久概念缺陷认定**。
- **确认链路**：`s_id -> block_ids[b,q,hkv,s_id] -> blk_id -> ktoken_ids`。`valid_count` 是当前 `(b,q,hkv)` row 的有效前缀长度；尾部 `-1` 不读取。
- **Sparse 与 Dense 的区别**：不是按循环编号访问连续 K Blocks，而是从 metadata 读取选中的 Block ID，再展开 Token IDs。

**B4. Token 范围与 Head 数量混用；物理/数学 Block 宽度混用**

- **曾出现**：`ktoken_ids < num_query_heads`；`tl.arange(0,block_size)` 使用运行时参数；代码最终使用 `blk_id*BLOCK_N+n_slots`。
- **纠正**：Token 范围与 `sequence_length` 比较；因果条件 `key<=qtoken`；数学 Block 的起始位置由 `blk_id*block_size` 决定。当前 `BLOCK_N=block_size=16` 所以通过，但不能误认为永久相同。
- **复习触发**：提出 `block_size=16,BLOCK_N=32`，解释当前实现为何不能原样运行；无需立刻泛化代码。

**B5. K/V 与 Kᵀ 的关系曾不清晰**

- **曾出现**：想直接按 Kᵀ 形状加载 K，为 K/V 设计两套 Load Mask；不确定 V 是否需要因果约束。
- **纠正**：当前 self-attention 的同一 Key Token j 对应 `K[b,j,hkv,:]` 与 `V[b,j,hkv,:]`，两者在同一 Token、Head、D 轴上具有相同访问有效范围，使用共同 `kv_load_mask`。`Kᵀ` 是参与 QK 时的矩阵视图/计算布局，不是另一套 Token 语义。
- **复习触发**：解释为什么 `QKᵀ` 的 Score 列 j 与 `PV` 的 V 行 j 必须对应。

### C. Mask、有效性与数值安全（最高优先级）

**C1. Load 填充 0 与排除 Softmax 项混淆**

- **曾出现**：尝试 `score_mask = (scores != 0)`，并认为 `tl.load(other=0)` 会使无效 Score 自然消失。
- **根因**：把**地址读取保护**和**概率分母的数学排除**混成一件事。合法 QK 也可能恰好为 0；无效 K 被填 0 后 Score 可能为 0，但 `exp(0)=1`，仍会稀释权重。
- **正确链**：`kv_load_mask` 使无效内存元素安全填 0；`score_mask` 由 `hq_valid[:,None] & ktoken_valid[None,:]` 构成；在 Softmax 前把无效 Score 显式设为 `-inf`，使权重为 0。
- **复习触发**：合法 Score `[2]`、无效 Score `[0]`，计算加与不加 Score Mask 的分母区别。

**C2. “为什么正确 Mask 后还有 NaN？”的理解起初脱节**

- **曾出现**：当时只看到 K/V 通过 `other=0` 填充，质疑 `-inf` 从哪里来。这一质疑是**合理的**：当时 Score Mask 尚未真正完成，导师混淆了实现前后两个状态。
- **真实机制**：Score Mask 生效后，物理 Tile 的 Padding Query Head 行全部是 `-inf`；`m_old=-inf` 与 `m_new=-inf` 相减产生 NaN，`NaN*0` 也会污染 PV/acc。
- **纠正**：保留真实 `m_new`，仅在指数运算中使用 `m_safe`（如果 `m_new=-inf`，临时取 0）；这样空行 `alpha=0, P=0`。**不能在 Score 中伪造一个合法的 0**。
- **额外边界**：历史存在合法 Score、本轮全 Mask 时应有 `alpha=1,P=0`，保留历史 l/acc。

**C3. 最终输出也需要防止除零**

- **曾出现**：直接 `O=acc/l`，物理 Padding Head 行 `0/0 -> NaN`；最初以为最后 Store Mask 即可解决所有数值问题。
- **纠正**：对于 `l=0` 使用仅供除法的 `l_safe=1`，保留真实 l；最终只 store 当前 CTA 的真实 Heads。空行的 LSE `-inf` 不应写入无效 Head 的输出。
- **复习触发**：分别说出 `hq_valid`、`kv_load_mask`、`score_mask`、`m_safe`、`l_safe` 保护的是哪一步。

### D. Online Softmax 与矩阵 Shape（高优先级）

**D1. 把中间 `acc` 当成已经归一化的 O**

- **曾出现**：记成每轮先 `PV/L`、每轮更新 O；模糊 `l` 和 `acc` 的分工。
- **正确心智模型**：`l`＝当前指数权重的累计和（每 Head 一个标量）；`acc`＝该 Head 所有**已处理 Keys**的加权 V 向量和（每 Head D 个元素）。每轮都覆盖完整 D 维，只是逐步增加 Key 维的贡献；循环结束才 `O=acc/l`。

**D2. `m_new` 忘记历史最大值、`alpha` 方向写反**

- **曾出现**：`m_new=tl.max(scores,axis=1)`、`alpha=exp(m_new-m_old)`。
- **纠正**：`m_new=max(m_old, rowmax(current_masked_scores))`；`alpha=exp(m_old-m_safe)`（正常有效行等价于 `exp(m_old-m_new)`，范围不超过 1）。
- **心智锚点**：新最大值用于将旧状态换到新基准；不能丢掉历史最高分，也不能把旧权重放大。

**D3. 混淆两种等价 Online Softmax 组织方式**

- **曾出现**：认为应先完成局部 `PV` 再合并状态；后来回忆起显式 `beta`。
- **纠正**：两种都对。A：以 `m_tile` 先算 Tile 的 `P_tile/PV_tile`，合并时乘 `alpha`（旧）及 `beta`（新）；B：先合并得到 `m_new`，以新基准直接算本轮 P，因此隐式吸收 beta。S03 采用 B。**这种记忆冲突不属于数学错误，而是两个版本未明确标记**。

**D4. `acc` 的广播方向与 PV 输入 dtype**

- **曾出现**：`acc_old = alpha * acc_old + pv_value` 漏掉 `[:,None]`；曾需要询问 FP32→FP16 的 Triton 写法。
- **Shape 必须闭合**：`alpha[M]` 逐 Head 缩放 `acc[M,D]`，故使用 `[M,1]` 广播；`P[M,N] @ V[N,D] -> PV[M,D]`。`tl.dot` 的本次 FP16×FP16 输入需要将 `P` 转到 `tl.float16`，FP32 online `m/l/acc` 不降精度。
- **复习触发**：不写完整算法，只写 Shape ledger 并把 `[:,None]` / `[None,:]` 标对。

**D5. `l_new` 与 `m_new` 的命名语义偶发偏差**

- **曾出现**：把 `tl.sum(p_value,axis=1)` 命名为 `l_new`，但这实际上是本轮 Tile 的权重和；累计 `l` 要再合并旧值。把 `m_new` 描述为“当前 Block 最大 Score”，但实现里它是累计最大值。
- **建议**：更稳妥叫 `block_l` 与 `m_new`，或保留代码变量但写精确注释。不要为了改名大规模重构已通过源码。

### E. Triton 语法、输出合同和实验（中低优先级）

**E1. `tl.arange` vs `range`**

- **曾出现**：想用 `for s_id in tl.arange(0,valid_count_value)` 表达循环。
- **纠正**：`tl.arange(0,BLOCK_N)` 是一个并行计算用的 Tensor 槽位向量（范围通常编译期确定）；`range(0,valid_count_value)` 是运行时循环，每轮一个标量 Selection Slot；`tl.range` 也有循环能力。

**E2. Q/K/V Stride 字母以及 Score 变量拼写**

- **曾出现**：Token ID 误乘 `k_stride_h` 而不是 `k_stride_t`；`score` 与 `scores` 拼写不一致。
- **性质**：局部映射/API/注意力问题，不需要据此重新学习 GQA；按“每项逻辑坐标→对应 Tensor 轴→对应 stride”的清单验证即可。

**E3. O 与 LSE Shape/Stride 不同**

- **曾出现**：LSE 缺少 `lse_stride_b/t/h` 形参；把 `hq_ids[:,None]` 用到一维 LSE 地址中。
- **纠正**：`O[B,N,Hq,D]` 每个 Head 输出 D 维向量；`LSE[B,N,Hq]` 每个 Head 输出一个标量。前者 `[M,D]`，后者 `[M]`。最终 LSE `=m+log(l)`，自然对数。

**E4. “代码静态正确”与“GPU 验收成功”必须分开**

- **本次结果**：RTX A4000/SM86，`n34` (G2) 与 `n256` (G8) 均运行 PASS；Oracle O/LSE mismatch 0，Kernel O/LSE mismatch 0；O 最大绝对误差分别 `3.25202942e-4`、`3.31938267e-4`；LSE 均 `4.76837158e-7`；原始日志及源码快照已提交。
- **并未证明**：`B>1`、任意 `BLOCK_N != block_size`、非 contiguous、真实 C03 producer 集成、TTGIR/PTX/SASS 布局、资源与性能优势。
- **方法纪律**：先核对题目/合同，再写代码；先小 Case 编译与数值比较，再谈性能，不把预期、模拟与真实证据混写。

---

## 2. 导师/脚手架问题（不得计入 Learner 的错题）

1. **题目前提模糊**：在 `block_ids=[0,2]` 的口头题里，没有先确保 Slot ID、Block ID、Key Token ID、Current Block 与全 Selection 的讨论范围一致，却把回答偏差直接判为重大概念错误。今后题面必须先锁定坐标、支持集和问询范围；歧义题作废重出。
2. **命名不断变化**：`q_row_offset -> head_slots -> m_pos -> m_slots`，`stride_qn -> q_stride_t` 等连续切换，增加无必要认知负担。今后开始一个 TODO 前只确定一次命名原子，除逻辑错误外不随意更名。
3. **脚手架泄露算法答案**：早期给出过于详细的公式、步骤和示例，让 learner 没法训练独立推导。今后默认只提供 `变量名 + Shape + 一句语义`；API 卡住时再给局部最小语法。
4. **讲解跳过实现状态**：用户当前仍是 Masked Load 填 0，导师却提前按 `scores=-inf` 的完成状态讨论 NaN，没有解释从 0 到 -inf 必须有 Score Mask 这一层。今后先复述用户**当前真实代码已执行的内容**，再讨论下一步。
5. **过度验收、反复复习**：用户已经准确复述的机制不应因为拼写、临时忘记 API 再次要求重学；区分概念、映射、API 和审题问题。
6. **提前宣称通过/误用证据**：应明确“静态审查”“本地运行者报告”“远端 raw-run 回读”“正式 Chapter Gate”这四个不同状态。S03 两个 fixed-support Case PASS 不等于 C04 Gate PASS。

**后续交互合同**：learner 先提出当前 TODO/代码；导师只检查第一个真正阻塞正确性的问题，解释原因，尽量让 learner 独立补丁；每次只推进一个主要学习动作；不擅自改写 learner-owned Kernel，不为显得全面而一次展开整章。

---

## 3. 最小稳定心智模型（复习时先默写）

```text
全局 Q[B,N,Hq,D]   K/V[B,N,Hkv,D]
             |        G=Hq/Hkv
CTA (b,qtoken,hkv)
             |
             +-- M 轴：G 个 Query Heads -> Q Tile [BLOCK_M,BLOCK_D]
             +-- Selected Slot s -> Block ID -> Key Token IDs (N 轴)
             +-- D 轴：Head 的特征维

Q[M,D] @ Kᵀ[D,N] -> Scores[M,N] -> Score Mask(-inf)
                    |
             每个 Head 独立在线更新 m[M], l[M], acc[M,D]
             P[M,N] @ V[N,D] -> PV[M,D]
                    |
             O[M,D] = acc/l[:,None]
             LSE[M] = m + log(l)
```

**三个原则**：

- **先归属、后地址**：CTA 固定哪些轴？Tile 展开哪些轴？然后才写坐标和 Stride。
- **先有效性、后计算**：Load 可以用 0 安全填充，但 Score 必须按数学支持集排除，Online Softmax 还要防 `-inf-(-inf)`。
- **K 轴增加贡献，D 轴始终完整**：`l` 累积分母权重；`acc` 累积每个 Head 的完整 D 维加权 V。

---

## 4. 后续写 Kernel 的「八步自检」

> **2026-11-20 更新**：日常换 ownership 优先使用 [COACHING_PROTOCOL](../COACHING_PROTOCOL.md) 中的四行语义契约作为简化入口；以下完整八步保留作复杂诊断参考，不再作为每次写代码的必填清单。

每次开始一个新算子，不要急着敲 `tl.arange` 或 `tl.dot`。先用一分钟在纸上列出：

1. **Global**：涉及哪些输入/输出 Tensor？每个 Tensor 的完整 Shape 是什么？
2. **Owner**：当前 CTA 固定哪几个数学坐标？一个输出元素是谁负责写？
3. **Tile**：哪些轴在 CTA 内展开？`BLOCK_M/N/D` 在**这个** Kernel 里各对应什么？
4. **Indices**：`slots → ids → offs`，每个中间变量的 Shape？
5. **Valid**：`*_valid` 是什么逻辑条件？它是 Head ownership、Token causal/tail，还是物理尾部填充？
6. **Operation**：Load/Score/Store 是否各自正确使用 Mask？尤其检查 `other=0` 是否会把非法 score 当成 0。
7. **Recurrence**：跨循环保留的状态是什么？当前 Tile 的局部贡献和历史累计量是否被命名/计算混淆？
8. **Evidence**：当次只是静态 review、编译、固定 case parity，还是动态集成/性能证据？不要混写。

**只在确有错误时增加防御逻辑**。对于已在 Host 验证的 Canonical Metadata，不需在核心 Kernel 反复检查和清洗；保持当前 first-correctness baseline 简洁。

---

## 5. 闭卷复习题（先答，再看下方答案）

**R1 · Ownership / Shape**：Q 为 `[1,34,4,64]`，Hkv=2，CTA 固定 `(0,33,1)`，`BLOCK_M=16`。真实 Q 与物理 Q Tile 各是什么 Shape？M 轴对应哪个原始 Tensor 轴？

**R2 · 地址/广播**：固定同一 CTA，不看旧代码，分别说明 `q_offs` 的四个逻辑坐标、Shape，以及为何 `hq_valid` 不能写成 `hq_ids<Hq`。

**R3 · Metadata**：`block_ids[0,32,1,:]=[0,2]`，`valid_count=2`，`block_size=16`，N=34。两次循环分别读取哪个 Block，展开哪些 Token，最终合法支持集合是什么？

**R4 · Mask 三层**：一个无效 K/V Token 被 masked load 为 0；如果不使用 Score Mask，为什么 Softmax 仍然错误？为什么设置 Score 为 -inf 之后又可能产生 NaN？

**R5 · Online State（闭卷公式）**：写 `m_new`、`alpha`、本轮 `P`、`l_new`、`acc_new`，分别标出 Shape。回答为什么 alpha 不超过 1，为什么必须作用于 `l` 和 `acc`。

**R6 · 两种 Online Softmax**：如果先按当前 Tile 的 `m_tile` 计算局部 PV，合并历史结果时需要哪两个系数？当前 S03 为什么不需要显式 beta？

**R7 · 输出**：为什么 `acc` 是 `[M,D]`、`l` 是 `[M]`？为什么 O Store 使用二维 Head×D 偏移，而 LSE Store 只需一维 Head 偏移？`LSE` 为什么等于 `m+log(l)`？

**R8 · 脱离案例的迁移**：若 `(B,N,Hq,Hkv,G,D)=(2,128,16,4,4,64)`，给出 Grid 数量和一个 CTA 的真实 Q Shape。若 `BLOCK_N != block_size`，当前 Block-to-Token 公式会有什么隐含错误？

### 复习验收标准

- **合格**：R1/R3/R4/R5/R7 全部解释正确；无提示写出任意一个 Q 地址二维广播或 Sparse Block→Token 过程，写对 alpha 与 acc 更新。
- **需要补习**：如果把 M 轴当 Token、把无效 Score 留为 0、把 `s_id` 当 `blk_id`、把 `acc` 当已归一化 O，这属于高优先级机制缺口，做最窄专项练习。
- **不算不合格**：忘记 `.to()`、`tl.maximum()` 或一个 stride 变量名，给予最小 API 提示后继续。
- **进一步证明独立性**：在没有旧代码和导师提示下，15–25 分钟内写出 `CTA -> Q Load` 和 `Slot -> block_id -> ktoken_ids -> K/V Load` 两段骨架，不要求重写全 Kernel。

---

## 6. 建议复习节奏：短时、闭卷、针对机制

> **2026-11-20 历史标注**：下表为 2026-11-12 形成时的历史建议；2026-11-18 起现行课程已取消固定时长与固定间隔队列，实际复习按 [COACHING_PROTOCOL](../COACHING_PROTOCOL.md) 的自然消费者受控变式与透明复核执行，原题与答案锚点保留按需查阅。

| 时点 | 时长 | 任务 | 验收 |
|---|---:|---|---|
| 下一次开始 S04 前 | 10–15 分钟 | R1、R3、R4；不打开旧 Kernel | 三种映射与 Mask 关系独立口述 |
| 约 3 天后 | 15–20 分钟 | R2、R5、R7；手写地址 + 在线三状态公式 | Shape/广播/指数符号无错 |
| 约 7 天后 | 20–25 分钟 | 从空白写两段局部 Kernel，再对比原始实现 | 独立写出 ≥80% 核心索引，剩余 API 错误单独记 |
| 约 3–4 周后 | 15–20 分钟 | R6、R8 + 一条新的 Head/Block 配置 | 能迁移，不依赖固定 n34/n256 |

每次记录：**题号、是否提示、错误层级（语义/Tensor/API）、修正原因、完成耗时**。不为了刷题反复重写整个已通过的 Kernel，也不因一次语法忘记就重新开课。

---

## 7. 答案锚点（复习时最后再看）

- **R1**：真实 `[G,D]=[2,64]`；物理 `[16,64]`；M 在当前 Kernel 对应 Query Head 轴的一段，而非 Token 轴。
- **R2**：`(b,qtoken,hq,d)` 与各自 `q_stride_b/t/h/d` 组成 `[M,D]` 元素偏移；`hq_valid` 是本 CTA 所拥有的 G 个 Head，不只是全局地址合法性。
- **R3**：Slot0→Block0→`0..15`；Slot1→Block2→`32..47`；由于 q32、N34，合法 `0..15` 和 `32`。
- **R4**：`exp(0)=1` 会引入虚假分母；全部 `-inf` 的 Padding 行遇到 `-inf-(-inf)=NaN`；用安全计算基准，不伪造真实 Score。
- **R5**：`m_new=max(m_old,rowmax(S_masked))`；`m_safe=0 if m_new=-inf else m_new`；`alpha=exp(m_old-m_safe)`；`P=exp(S_masked-m_safe[:,None])`；`l_next=alpha*l_old+sum(P,axis=1)`；`acc_next=alpha[:,None]*acc_old+P@V`（本次 dot 输入兼容 FP16）；`m_old<-m_new`。
- **R6**：`alpha=exp(m_old-m_new)` 和 `beta=exp(m_tile-m_new)`；当前方案用合并后的 m_new 直接计算 P，隐式吸收 beta。
- **R7**：`l` 每 Head 一个标量，`acc/O` 每 Head D 维；LSE 无 D 轴；`log(sum exp s)=m+log(sum exp(s-m))`。
- **R8**：CTA Grid=`B*N*Hkv=2*128*4=1024`；真实 Q `[G,D]=[4,64]`；数学 Block 基址是 `blk_id*block_size`，不能无条件使用 `blk_id*BLOCK_N`。

---

## 8. 保存与边界

正式归档路径：`docs/learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md`（作为 C04 Learner Notes 的补充）；C04 `progress.md` / `findings.md` / `task_plan.md` 已建立交叉引用。**不要修改已正确验收的 Kernel 来“配合复习”，也不要把 S03 PASS 升级为 C04 Gate PASS。**

本复盘是学习资料，而不是新增的 correctness 或性能实验；归档本文档不会修改 S03 Kernel、触发本地测试、自动激活 S04 或宣布 C04 Gate PASS。

---

## 2026-11-13 · 间隔复习：R1/R3 实际表现（本轮已收口）

> 这是当次对话的真实学习反馈，不是新的 GPU correctness 证据。记录当时的原始回答和针对性判断；R3 首答有误，learner 随后表示系看错题、理解修正后要求放行；本轮不再加题。R4 随后独立作答通过，见下方实际结果。

### R1 · CTA Ownership / Shape

- 输入 `Q=[1,34,4,64]`、`Hkv=2`、CTA `(b,qtoken,hkv)=(0,33,1)`、`BLOCK_M=16`：learner 独立回答 Head 2/3、真实 Q `[2,64]`，M 轴是 Query Head，均正确。
- 被问“放进计算 Tile 后 Shape”时 learner 表示不理解“计算 Tile”的说法。辅导方补充说明物理 `[16,64]`，其中两行真实 Head、14 行 Padding。**不把题面术语不明确计为 learner 的算法错误**。R1 语义通过，物理 Tile Shape 在给出解释后已说明，独立回忆尚未测。

### R3 · Sparse Metadata / Causal Tail

- 给定 `N=34,qtoken=32,block_size=16,block_ids=[0,2],valid_count=2`。learner 原答：“2次，`s_id=0/2`，`blk_id=0/2`；Block 展开 `0..15`、`32..47`；合法 Token `0..15`、`32..33`。”
- **正确**：循环两次；Block IDs 0、2；Block → Token 展开两段正确。
- **待修正的两处**：`s_id` 应为元数据前缀的 **Slot 0、1**，不能直接套用 Block ID 0、2；Token 33 满足 `k<N` 但违反 `k<=qtoken=32`，最终只保留 `0..15` 和 `32`。
- **缺口归类**：Slot 索引与 Block 内容混淆（metadata 层级）；sequence tail 与 causal 两个条件没有逐一判断（Mask 逻辑）。属于此前错误复盘中 A/B 类的实际复现，不能被“整体代码已 PASS”掩盖。初次回答记录为两处错误，但后续 learner 主动表示是**看错题而非概念不懂**；不将此单次表现直接判定为持续性的机制缺口。
- **本轮收口（learner 明确要求）**：接受解释并将 **R3 放行 / PASS（自我确认理解，非二次独立作答验证）**，取消追加纠错题。保留原始回答与正确答案作回访资料，不因一次看错题强制重复验收。下一步按课程节奏进入 R4 或 S04。

**归档纪律**：这类实时学习反馈在会话中形成后及时写入 Git；不修改已通过的 Kernel，也不擅自更新 S04 的激活状态。


### R4 · Mask 与数值安全（本轮 PASS）

- 提问：若无效 K Token masked load `other=0`，为何不能将得到的 Score=0 直接送入 Softmax？14 行 Padding Heads 的 Score 全是 `-inf` 时为何直接计算 `scores-m_new` 会产生数值问题？
- Learner 独立回答：“Softmax 对 0 也会做计算，`e^0=1` 其实无效位置在稀释注意力，所以应该改成 `-inf`”；“max 算出来就是 `-inf`，scores 也是 `-inf`，`exp(NaN)` 了。”
- **判定：R4 绿 / 无提示正确 / PASS。** 理解 `exp(0)` 进入分母的语义错误，以及 `-inf - (-inf)=NaN` 的来源。未要求重新手写 Kernel；`m_safe` 与 Padding Head 禁止写回是原 S03 的既有机制。
- **本轮复习收口**：R1 语义正确（“物理 Tile”术语解释后恢复），R3 在 learner 确认为看错题后放行（非二次独立作答），R4 无提示正确；不再追加题目。Learner 继续进入 C04 S04。
