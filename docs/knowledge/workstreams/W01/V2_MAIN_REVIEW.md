# W01 · Phase 1 机制复习：把 Attention 的梯度和执行路径重新装回脑中

> **用途**：不是重新学习 GQA、softmax 等基础定义，而是在隔了一段时间以后，不回读整个 P1 教案，就能恢复 **support → grouped forward → 手推 backward → 原始 K/V 梯度写回 → Profiler 诊断** 的能力。保留可立即使用的计算图、shape ledger、代码原语、数值反例及正确性边界。
>
> **证据边界**：固定来源 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。P1-C04 的梯度/位置归属、LSE 双角色以及 C05 Profiler 检索，是既有 Retrospective 记载的当场脆弱点；不是本轮重新做过的无提示测试。下面专门标记的数值例子是**新构造的复习推导**，不是历史 GPU 输出或用户当时的答案。

**10 分钟入口**：如果记得 GQA、causal、softmax，直接读 §2（反向 shape ledger）→ §3（共享 K/V 的梯度归属）→ §4（LSE）→ §6（Profiler）；其余部分按需要查阅。不要求从 §1 线性读到最后。

---

## 第一部分｜核心机制：真正需要复原的推导和代码

### 1. 从 raw block_ids 到可执行的 K/V token 集（P1-C01–C03，快速对齐）

不要把三个对象混在一起：

- `block_ids[b,q,hkv,:]` 是 **选择元数据**。合法 ID 可无序，`-1` 只能尾部填充；无重复、范围合法。这一层还不能直接代表可读 token。
- `support[b,q,hkv,k]` 是 **执行语义**：将选中的 block 展成 token，截断尾块越界位置，再限制 `k <= q`。只有该行有至少一个有效 token 时才可执行。选到未来块在还有其它合法 token 时可视作 semantic no-op；若一整行最终为空则仍是非法输入。
- `selected = where(support_row)[0]` 是 **Gathered Reference 的索引**，形状 `[M]`，按照有效 token 位置升序；`M` 随 query 变化。它改变的是执行表述，不是去重新排序或重新定义 raw block IDs。

**复原小例子（教学算例）**：`N=10, block_size=4, q=5`，选块 `[2,1]`。块 2 对应 token `8,9`（未来，不可读），块 1 对应 `4,5,6,7`，causal 后 `selected=[4,5]`。有效 `M=2`。如果只有块 2，则 `M=0`，应拒绝这一行，而不是计算空 softmax。

同一行的 `masked-dense` 与 `gathered` 用**相同有效 support**：前者仍计算完整的 `N×N` score、对无效 key 填 `-inf`；后者仅对 `[M]` 做 `QKᵀ`。数学 O/LSE 应等价，但计算路径不同。这个对照是后面梯度与性能实验的 correctness Oracle，**不是**某种生产 kernel 加速证明。

**本段只需记住一个恢复切入点**：遇到 support / gather 错误，按 raw metadata → valid block interval → causal token mask → selected indices `[M]` → score/P/O 的链路逐项打印。基础 C01/C02 已经比较熟练，不必重复定义。

### 2. P1-C04 完整反向链：公式必须落到 shape 和收缩轴

固定一个 `[b, query, hkv]`：其下有 `G=Hq/Hkv` 个 Q head，读取共同的 `M` 个原 K/V token，head 顺序按 `h=hkv*G+g`。

| 量 | Shape | 语义 |
|---|---|---|
| `Q` | `[G,D]` | 这个 KV group 的 G 个查询头 |
| `K_sel, V_sel` | `[M,D]` | 此行 gather 得到的共享 Key/Value |
| `S = α Q K_selᵀ` | `[G,M]` | `α=1/sqrt(D)`；D 被收缩 |
| `P=softmax(S,dim=-1)` | `[G,M]` | M 轴归一化；各 head 自己的概率 |
| `O=P V_sel` | `[G,D]` | M 被收缩 |
| `dO` | `[G,D]` | 本行由上游 loss 传入 |
| `dP=dO V_selᵀ` | `[G,M]` | D 被收缩 |
| `dV_sel=Pᵀ dO` | `[M,D]` | **G 被收缩**，已汇总当前 row 的多个 Q heads |
| `dS` | `[G,M]` | softmax backward 后的 score 梯度 |
| `dQ=α dS K_sel` | `[G,D]` | M 被收缩；写回独占的 Q head |
| `dK_sel=α dSᵀ Q` | `[M,D]` | **G 被收缩**；仍是 selected-local token 坐标 |

`dS` 是最容易在记忆中断开的中间节点。对每一个 head `g`：

\[
 dS_{g,m}=P_{g,m}\left[dP_{g,m}-\sum_j P_{g,j}dP_{g,j}\right]+\mathbf{1}_{\mathrm{LSE\;has\;upstream\;gradient}}\; dLSE_g\,P_{g,m}.
\]

等价代码强调 `keepdim=True` 的作用，而不是背一整块雅可比矩阵：

```python
# 单组：P [G,M], dO [G,D], V_sel [M,D], Q [G,D], K_sel [M,D]
dP = dO @ V_sel.T                                  # [G,M]
dV_sel = P.T @ dO                                  # [M,D], 跨 G 累加
center = (P * dP).sum(dim=-1, keepdim=True)        # [G,1], 保留 head 轴
dS = P * (dP - center)                             # [G,M]
if grad_lse_row is not None:                       # [G]
    dS = dS + P * grad_lse_row[:, None]            # [G,M]
dQ = (dS @ K_sel) / math.sqrt(D)                    # [G,D]
dK_sel = (dS.T @ Q) / math.sqrt(D)                  # [M,D], 跨 G 累加
```

**对照一次收缩轴**：`dO @ V_sel.T` 里收缩的是 D，得到每个 head 对各 selected token 概率的敏感度；`P.T @ dO` 里收缩的是 G，因为**同一个 V 被 G 个 head 消费，所有贡献必须加到同一 V**。如果不先讲清楚“谁消费谁”，单背转置方向很容易隔周忘掉。

**常见错误**：把 `dP` 直接当 `dS`，漏掉 softmax 跨 key 的耦合；用 `sum(dim=0)` 错误收缩 G 而不是 M；遗漏缩放 `α`；把当前 `[G,D]` 错认成模型整体 `[B,N,Hq,D]`；错把 `grad_lse` 当成必然存在的训练梯度。

### 3. 一个两头共享 K/V 的数值推导：为什么 dK/dV 要先在 G 上聚合？

这组小算例刻意选择便于手算的数值，**不是历史测试输出**：`D=1, G=2, M=2, α=1`；同一个 KV group 的两个 Q head 为 `Q=[1,2]ᵀ`，选中 K 两行都是 0，`V=[10,20]ᵀ`，上游 `dO=[1,2]ᵀ`。于是每个 head 的 score 都是 `[0,0]`，两行概率均为 `[0.5,0.5]`。

1. `dP=dO Vᵀ`：head 0 得 `[10,20]`，head 1 得 `[20,40]`。
2. 每行 `sum(P*dP)`：分别为 15、30。故 `dS` 两行为 `[-2.5,2.5]` 与 `[-5,5]`。
3. `dV_sel=Pᵀ dO`：两个被选中的 Value 位置都拿到 `0.5*1+0.5*2=1.5`。如果错误地只用一个 head，各位置都会少一部分梯度。
4. `dK_sel=dSᵀ Q`：第一个位置为 `(-2.5)*1+(-5)*2=-12.5`；第二个为 `2.5*1+5*2=12.5`。这体现了 score 反向的**跨 G 聚合**。
5. 此算例 `dQ=dS K_sel=0`，不是 Q 永远没有梯度，而是因为这里两个 Key 值特意都设为 0。换成不同的 K 值即可得到非零 dQ。

**下一层：从 `selected` 坐标回到原始 Token**。

假设 query `q0` 选中原 token `[1,3]`，另一 query `q1` 选中 `[1,2]`，两者各自完成上面类似的 `[M,D]` 梯度计算。`q0`、`q1` 的 `dQ` 分别写回自己的原 Q 坐标，**没有冲突**；但它们的 `dK_sel[0]` 都指向原 token 1，原始 `dK[b,1,hkv,:]` 必须收到**两次相加**。`dV` 同理。

```python
selected = torch.where(support_row)[0]      # [M]；[0] 是 where 返回的一维坐标 tuple 的第一项
K_sel = k[b, selected, hkv, :]              # [M,D]；M 是新的 gather 索引轴
V_sel = v[b, selected, hkv, :]              # [M,D]

# 上述本行计算之后：
grad_q[b, query, hkv*G:(hkv+1)*G, :] = dQ       # 当前 query/head 坐标唯一所有者
grad_k[b, selected, hkv, :] += dK_sel          # 按原 token id 逐行累加
grad_v[b, selected, hkv, :] += dV_sel
```

这段高级索引 `+=` 的前提来自 P1-C01/C03：**一行内的 selected token indices 唯一**；不同 query 仍会命中同一原 K/V。若将来允许同一 indexed assignment 内重复索引，不能假定此语法可靠地实现全部重复累加，应采用有明确累加语义的 `scatter_add_` / `index_add_` 等机制。这是更一般的工程警告，**不是**在声称 P1 合同已有重复 slot。

**初始化也来自所有权**：`dK/dV` 必须以零开始，否则既不能累加，也无法保证从未被任何有效 support 访问的 K/V 位置保持 exact zero；对于确保最终全覆盖的 O/LSE 缓冲才可能使用 `new_empty`。`=` 与 `+=` 区别是正确性合同，不是 PyTorch 风格偏好。

**恢复题**：如果不看代码，只拿到 `grad_k_selected[M,D]`，先解释其 token 编号属于 gathered 的局部坐标还是原始 K 的全局坐标。它为什么还不能直接作为最终 `dK` 返回？

### 4. LSE 为什么有两种反向语义？用单元素 support 消除歧义

令某个 head 只有 **一个有效 key**，score `S=[2]`，则 `softmax(S)=[1]`，`O=V_selected`，`LSE=logsumexp(S)=2`。

- **只有 O 进入 loss**：只要 support 与 V 不变，S 从 2 改成 3，P 仍是 1，O 不变。所以 softmax output 路径的 `dS=0`；该路径给 Q/K 的梯度为 0，但 V 可以接收梯度。
- **LSE 也作为可微输出进入 loss**：若上游传入 `grad_lse=g`，则 `dLSE/dS=softmax(S)=1`，所以总 `dS=g`。因此 Q/K 梯度**可能非零**（取决于 Q、K 和 g）。如果只是把 LSE 保存给 backward 内部重建概率，并没有额外 loss 接收 LSE，不能自动给 `grad_lse` 加上一项。

**真正该记住的是接口合同**：`grad_lse=None` 与 `grad_lse=[G]` 是两条不同的上游图路径；保存的 forward state 不是上游梯度。P1-C04 明确允许可选 `grad_lse`，因为要验证两种情况；不能把这改写为所有 Attention 训练默认都会监督 LSE。

### 5. 把所有形状还原回整个模型：四种坐标空间

| 层级 | 位置坐标 | 重要形状/动作 |
|---|---|---|
| 模型原始布局 | `[b,q,hq]`、`[b,k,hkv]` | Q `[B,N,Hq,D]`；K/V `[B,N,Hkv,D]` |
| GQA 分组 | `hq = hkv*G+g` | Q 分组 `[B,N,Hkv,G,D]`，别把 G 当 KV head 数 |
| 当前 Query/KV group | `[b,q,hkv]` | Q `[G,D]`，有效支持集由该 group 的 `block_ids` 决定 |
| 当前 Gather 执行 | `selected[M]` | K/V `[M,D]`，scores/P `[G,M]` |
| 写回原 token | `selected[m] → k` | `dQ` 对应当前 query/head 直接写回；`dK/dV` 在原 token 上累加 |

**最常见的状态丢失**：代码中出现 `grad_k_selected`，看起来有 `[M,D]`，却忘记了模型需要的是 `[B,N,Hkv,D]`；或者 `reshape(B,N,Hkv,G,D)` 虽能运行，却忘了它依赖 **原始 Q head 连续按组排列**。改变布局并不是修改几行 transpose 那么简单：每个轴的语义必须先定。

**三步诊断**：在第一处 shape 不确定的地方写出每个轴的物理来源；确定 `@` 收缩轴；再问计算结果最终写回哪个**原始**逻辑位置。这个过程比把 26 个 PyTorch API 全部记熟更有长期价值。

### 6. P1-C05：Profiler 如何定位“少算却更慢”？

冻结记录中的问题：RTX A4000、小规模 FP32、`Ksel=2`，Gathered Reference 的 Main FLOPs 约为 Masked-Dense 的 `1/2.65`，却更慢。这个事实只表明**在该具体透明 Reference 路径**中，Python row loops、动态 M、间接 gather、CPU/GPU 同步、许多 tiny kernels 与小写入等成本可能压过减少的数学工作；它没有比较两种优化后的 CUDA kernel。

**先分清你现在要解释哪种时间**：

| 想回答的问题 | 首选证据 | 不能直接推出 |
|---|---|---|
| 同一 callable 在固定 GPU 计时范围内多慢、稳定分布如何 | warmup 后用 CUDA Event 取样，明确 start/end 的 stream 与放置位置 | 不能从一个 sample 宣称整个 Python end-to-end 都快；Event 范围内可能包含 CPU 发射迟滞导致的设备空洞，取决于标记的位置 |
| 费用主要落在哪些 CUDA/ATen/CPU 操作 | Profiler 的 Self CPU/CUDA 汇总表，按 operator/kernel 聚合 | 表项 Self-time 的求和不能冒充单次 E2E wall time；CPU/CUDA 量纲和作用域需分别看 |
| Python launch、DtoH、同步、tiny kernel 的先后因果是什么 | Chrome trace / Perfetto timeline，观察 host 与 CUDA stream 的具体顺序和空洞 | 单个 trace span 不能取代稳健 latency 统计 |
| 实际是否有更少 HBM 请求、K/V 物理复用 | 具体实现与相关 memory counters/trace/代码核对 | GQA 数学共享并不自动意味着同一份 K/V 只加载一次 |

**从症状到证据的复原路线**：

1. **固定同一工作负载与语义**：同一输入、dtype、device、selection/support、输出检查；先确认 O/LSE 等价，别把错误快速路径当性能提升。
2. **测三个完整 callable**：Dense、Masked-Dense、Gathered，明确 Event 包围的是哪一段，取多次采样而不是单点大小。
3. **切换为归因问题**：Profiler 中先找到高 Self CPU/CUDA 的 operator/kernels；如果是许多小 launch，转向 trace 检查它们之间的 Host 空洞和同步等待。看到 `.item()` / CPU 驱动动态索引等点，需定位具体源码与被等待的 stream。
4. **审查 GQA 的物理共享**：`repeat_interleave` 这类扩展若物化 K/V，就不能用 Hkv 少直接当成 IO 降低。Tensor view 与 materialized copy 的区别要结合 stride/数据实际移动判断。
5. **最后得出适用范围内的结论**：透明 Reference 是用于数学/梯度验证的 Oracle；当前证据没有证明新的 packed scheduling、fusion、large-N、low precision 或真正 Sparse CUDA Kernel 的收益。

**常见误判**：把 Profiler Step 的 CPU span 当 CUDA Event 的 device latency；看到某个算子的 GPU Self Time 较低就说整段快；看到 FLOPs 比值直接宣称 speedup；把 timeline 的 host 空洞全部归咎于 HBM 带宽。任何一个都跨越了证据边界。

**恢复题**：给一条只有 20µs 真实 GPU 计算、但被数十个零碎 Kernel 与 Host 同步隔开的时间线，指出哪几种指标可能给出不同的“耗时答案”，以及要证明“Kernel 本身慢”还缺少什么。

---

## 第二部分｜只有遇到问题时再翻：不占核心复习时间

### 7. 实施时经常卡住的 PyTorch 原语（精确回查）

- `torch.where(bool_row)[0]`：一维 bool 输入返回包含一个坐标 Tensor 的 tuple，`[0]` 拿到 token 位置列表 `[M]`，不是把数据值做切片。
- `k[b, selected, hkv, :]`：固定 b/hkv 两轴、用 `[M]` 高级索引选择 key-token 轴、保留 D；得到 gathered `[M,D]`，不能假定是普通连续 view。
- `[:,None]`：在 `[G]` 后插入 M 侧的 size-1 轴 `[G,1]`，给 `grad_lse` 对 `[G,M]` 的广播。
- `sum(..., keepdim=True)`：保留 `[G,1]`，防止 softmax 中心化时 G/M 对错。
- `new_empty` vs `zeros_like`：前者只适合保证覆盖所有槽的输出；后者适合累加与 support 外保持精确零的梯度。
- `scatter_add_` 与高级索引 `+=`：多来源映射同一目标时需要明确累加语义；当前 P1 一行无重复 `selected`，跨行仍共享位置。
- `reshape`/`flatten`/`permute`：它们改变轴的表达不自动保证逻辑 head 的语义排序；`reshape` 也不保证物理零拷贝。

详细 API 字典保留在 [P1 PyTorch Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE1_NOTES.md)，无需逐项背诵。

### 8. 四个用于恢复能力的短题（有意不写成基础定义题）

1. `P[G,M]` 与 `dO[G,D]` 已知，请写出 `dV_sel` 的 matmul 顺序、shape 和收缩轴；若漏一个 G head，原始 `dV` 怎样错？
2. 两个 query 分别选择 `[1,3]` 与 `[1,2]`，请写出 `dK[1]` 在两个迭代结束时为何是两项之和，及将 `+=` 改为 `=` 的错误。
3. `M=1`，输出路径 `dS=0`；什么时候 `dS` 又会非零？需要哪一种 upstream 接口？
4. 一个 gathered Reference FLOPs 减少，CUDA Event 更慢。你先去看 Profiler 哪一种视图？如果看到很多 tiny kernels，下一步沿 trace 找什么？

**对照锚点**：① `P.T@dO → [M,D]`，收缩 G；②原始 token 1 有两个不同 query 的贡献，覆盖丢一项；③显式可微 LSE 输出收到非零 `grad_lse`；④先按 operator 汇总 Self CPU/CUDA，再查 host-to-device launch、同步、kernel 间空洞及源码。

### 9. 来源与状态边界

- [P1-C04 Numerics & Gradients Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md)：单 row 的梯度合同、shape、可选 LSE、cross-query scatter-add、验证层级。
- [Phase 1 Learner Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md)：当时 GQA/causal 较熟练，而梯度 ownership、LSE、Profiler 检索、部分 API 仍脆弱的历史整理。
- [P1-C05 Freeze](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C05_FREEZE.md)、[P1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md)：具体硬件和实验结论的适用边界。
- [P1-C01 Support](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C01_SUPPORT_TASK.md)、[C02 Masked Dense](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C02_MASKED_DENSE_TASK.md)、[C03 Gathered](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md)：前向 support 与 Oracle 约束。

**不在这份复习稿里声称的事**：没有本轮重新执行 Autograd Oracle、GPU Profiler 或用户无提示回忆；原 Phase 1 Gate 的 PASS 不能替代长期记忆验收；没有把后续 Router/Selection 梯度偷偷混进 P1 fixed-selection backward。