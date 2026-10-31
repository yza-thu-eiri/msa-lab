# 从 Index 到 Main：隔几周也能重新写出算法的恢复稿

> **这是什么**：P2-C01–C03 的“算法与接口重建”练习，不是第二份 C03 Closure，也不是 PyTorch API 速查表。先用纸笔把一个样例算完整，再回到源码看最短实现。以下小数字例子是**为学习构造的手工输入**，不是历史训练/测试结果。

## 先记住目标、成果和最危险的误解

任务不是“用 Index 找出几个 block”这么简单，而是将每个 query/KV-group 的相关性变成可复现、可校验的 **selected token support**，再让同一个 Main Attention 接口消费它。

`Qidx/Kidx → token score → causal BlockMax → block relevance → local-aware top-k → canonical block IDs → effective token support → Main O/LSE → o_proj`。

最容易误解的两点：**按 relevance 选谁**与**按 block ID 规范化元数据**是不同排序；`valid_count` 数的是有效块槽位，**不是**实际可见 token 数。下面用一个小例子把两者拆开。

历史边界：C03 的真实历史验收只证明了 one-layer forward、fixed/real 交汇和若干正确性对照；后续 Routing-KL/训练、Kernel 性能与长期记忆保持**不在此证据内**。完整历史依据见 [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)。

## 1. 从合同恢复每个轴和 owner

| 阶段 | 输入 → 输出 shape | 哪一轴在变、谁消费 |
|---|---|---|
| Index projection | `x_attn [B,N,d_model]` → `Qidx [B,N,Hkv,didx]`、`Kidx [B,N,1,didx]` | Kidx 的一个 Index head 在各 KV-group 上广播；**Main K/V 仍是 Hkv heads** |
| token scorer | → `Sidx [B,Nq,Hkv,Nk]`（本例 Nq=Nk=N） | 对 `didx` 点积除以 `sqrt(didx)`，保留 query 与 key-token 轴 |
| causal BlockMax | → `Midx [B,N,Hkv,Nb]`，`Nb=ceil(N/Bk)` | 先把 `key>query` 置 `-inf`，再按每块 `Bk` 取最大；partial block 填 `-inf` |
| selection | → `block_ids [B,N,Hkv,k]`，`valid_count [B,N,Hkv]` | `k` 是**总**预算；local 恰好一次、占其中一个位置 |
| support | `block_ids` → bool `[B,N,Hkv,N]`，或等效 selected token ids/mask | 扩展 block 内 token，交 `0≤key<N` 和 `key≤q`；得到实际可见集合 |
| Main | `Q[B,N,Hq,D]`、`K/V[B,N,Hkv,D]` + support → `O[B,N,Hq,D]` 与 `LSE[B,N,Hq]` | Main 在 **key/selected token** 轴做 softmax，grouped Q heads 复用对应 K/V |
| public Attention | `O` flatten 后经 `o_proj` → `[B,N,d_model]` | TransformerBlock 不需要理解内部元数据 |

这里的 `k` 同时是 block ID 结果最后一轴长度，不代表每行一定有 `k` 个合法块。`Midx` 仍是每个 block 的浮点 relevance；`block_ids` 是整数 metadata。二者都不是 Main Q/K/V 的持久状态。

来源：[C01 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57)、[C02 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L7)、[Main integration](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119)。

## 2. 一张表从 token score 演算到 Main support

取一个 batch、一个 KV group 的单行；`N=14`，`Bk=4`，所以 `Nb=4`，`k=2`。key blocks 是：

| block ID | 内部 key-token 位置 | 备注 |
|---|---|---|
| 0 | 0,1,2,3 | 完整 |
| 1 | 4,5,6,7 | 完整 |
| 2 | 8,9,10,11 | 完整 |
| 3 | 12,13,14,15 | 14,15 是 `N` 之外的 padding |

设 `q=9`，因此 **local block = floor(9/4)=2**。先假设 Index 已算出当前 query 的**未经 causal mask 的 token score**，按四块排列：

```text
block 0: [0.1, 0.7, 0.5, 0.3]
block 1: [0.7, 0.2, 0.6, 0.4]
block 2: [0.1, 0.2, 9.0, 9.5]  # key=10,11 在未来
block 3: [12.0,13.0, --, --]   # key=12,13 在未来；14,15 为 padding
```

`Sidx[b,q,g,t]=〈Qidx[b,q,g],Kidx[b,t,0]〉/sqrt(didx)`。这些分数只是一个**能够观察筛选语义的构造输入**，不表示训练模型有这样的结果。

**先 token-level causal，再 BlockMax：**

| block | causal 后的 token scores | `Midx[q=9]` |
|---|---|---|
| 0 | [0.1,0.7,0.5,0.3] | 0.7 |
| 1 | [0.7,0.2,0.6,0.4] | 0.7 |
| 2 | [0.1,0.2,-inf,-inf] | 0.2 |
| 3 | [-inf,-inf,-inf,-inf] | -inf |

所以 `Midx row = [0.7,0.7,0.2,-inf]`。若**先取 BlockMax 再裁掉 future**，block 2 会被错误的 `9.5` 污染；这不是只改最后一个可见性 flag 就能修好的。

**再做 C02 的两个不同排序：**

| 操作 | score values | 对应 block IDs | 为什么 |
|---|---|---|---|
| 原始 relevance | [0.7,0.7,0.2,-inf] | [0,1,2,3] | Index 给的块分数 |
| 只改临时 ranking score | [0.7,0.7,+inf,-inf] | [0,1,2,3] | 保证 local 2 被选入，但不改原 `Midx` |
| stable 降序 relevance 排名 | [+inf,0.7,0.7,-inf] | [2,0,1,3] | 0 与 1 同分，输入块轴从小到大，所以 0 先于 1 |
| 取总预算 `k=2` | [+inf,0.7] | [2,0] | local 已占一个名额；block 1 因预算被挤掉 |
| 无效判断（仅 `-inf`） | [false,false] | [2,0] | local 的 `+inf` **不是**无效 |
| `-inf` ID→`Nb=4` sentinel | — | [2,0] | 当前两个都合法，无替换 |
| **按 block ID 升序** | — | [0,2] | canonical metadata，非 relevance 排名 |
| sentinel→`-1` | — | **[0,2]** | 没有 padding |
| `valid_count` | — | **2** | 合法 block slots 数 |

**最终选中 `block_ids=[0,2]`，但有效 token support 是 `{0,1,2,3,8,9}`，只有 6 个 token，不是 `k×Bk=8`。** block 2 的 10、11 仍不可见；block 3 没被选中。注意理论有效 support 数不等于某个尚未实现的 GPU Kernel 实际内存访问次数。

**算完再查三件事（检查算法结果，不是背名词）**：① 排序后的 `block_ids` 里有几个不是 `-1`？这个数才叫 `valid_count`（有效块数）。② 把每个有效块展开成位置，去掉未来位置和越界位置，实际能读哪些 token？③ 当前 query 自己所在的位置 `q` 是否包含在最终结果里？本例依次得到 **2 个有效块、6 个可读 token、包含 `q=9`**。不要把 `valid_count`、可读 token 个数与总预算 `k` 混成同一数。

**早期 query 再补一个 invalid slot：** `q=1`，local=0，设可见 score 最大值为 0.4，则 `Midx=[0.4,-inf,-inf,-inf]`：

```text
ranking score            [+inf,-inf,-inf,-inf]
stable ranked IDs        [0,1,2,3]
top-2 values / IDs       [+inf,-inf] / [0,1]
invalid mask             [false,true]
valid_count              1
invalid ID → Nb=4        [0,4]
ascending canonical      [0,4]
Nb → -1 padding          [0,-1]
effective support        {0,1}，仅 2 个 key tokens
```

这解释了四种**外表相似但角色不同**的分数与占位标记：

- `-inf`：**浮点 score**，使未来 block 不参与合法 selection；允许在 block reduction 中传播；
- `+inf`：只用在 **ranking score** 上的 local 优先级，不是模型真实学到的 relevance；
- `Nb`：**临时整数** ID sentinel，比合法 ID `0…Nb-1` 大，升序时沉底；
- `-1`：最后对外返回的 **metadata padding**，必须在尾部，不能提前参与升序排序。

来源：[Index implementation](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py#L76)、[Selection implementation](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L74)、[Support consumer](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L110)。例中数字均为这次新构造，**不是**历史 test stdout。

### 从表格回到代码：每行算法能怎样写出来？

上面的表说明“这一行发生了什么”。隔几周复习时，更重要的是能够把表格还原为**控制流和中间变量**，而不是记住 `torch.sort` 的参数。下面是**单个 `[b,q,hkv]` row 的解释性 Python 骨架**，不是直接替换冻结 Tensor Reference 的实现：

```python
def select_one_row(midx_row, q, block_size, k):
    nb = len(midx_row)            # 上游保证 nb == ceil(N / block_size)
    local = q // block_size
    ranking = list(midx_row)      # 不能原地覆盖真实 Midx
    ranking[local] = float("inf")

    ranked_ids = sorted(range(nb), key=lambda j: (-ranking[j], j))
    top_ids = ranked_ids[:k]
    top_values = [ranking[j] for j in top_ids]
    invalid = [value == float("-inf") for value in top_values]
    valid_count = sum(not bad for bad in invalid)

    with_sentinel = [nb if bad else j for j, bad in zip(top_ids, invalid)]
    canonical = [-1 if j == nb else j for j in sorted(with_sentinel)]
    return canonical, valid_count
```

这里的 `(-ranking[j], j)` 显式实现“relevance 降序、同分 ID 升序”，在本章假定**无 NaN、原始 block 轴按 0..Nb-1 排列**时，与冻结 Reference 的 stable descending sort 等价。`valid_count` 必须在整数 sentinel 替换前从**选中的 score**计算；`+inf` local 合法，只有 `-inf` 无效。将 `nb` 临时 sentinel 换成 `-1` 必须是排序后的最后一步。

对同一行接上支持集转换：

```python
def effective_keys(canonical_ids, q, N, block_size):
    keys = set()
    for bid in canonical_ids:
        if bid == -1:
            continue
        for t in range(bid * block_size, (bid + 1) * block_size):
            if 0 <= t < N and t <= q:
                keys.add(t)
    return sorted(keys)
```

这是**集合语义**。冻结 `block_ids_to_group_mask` 用 `scatter_add_` 生成 `[B,N,Hkv,N]` 布尔 support，`gathered_sparse_gqa` 再用 `where(support_row)` 形成 `[M]` 的 selected indices；不能把以上 Python 的 `set` 当成实际 GPU Kernel 的内存组织或访存次数。

这两段对应完整形状合同的分解：

| 边界 | 输入 | 输出 | 最小不变量 |
|---|---|---|---|
| C01 `causal_index_blockmax` | `Qidx [B,N,Hkv,didx]`，`Kidx [B,N,1,didx]` | `Midx [B,N,Hkv,Nb]` | future-only block 为 `-inf`，partial block 正确 padding |
| C02 `select_topk_blocks` | `Midx`、`block_size`、`k` | `block_ids [B,N,Hkv,k]`、`valid_count [B,N,Hkv]` | local 在预算内且只一次；ID 升序；`-1` 只在尾部 |
| Support contract | `block_ids`、`N`、`block_size` | bool `[B,N,Hkv,N]` 或同语义 token IDs | block 展开再与 `t<N`、`t<=q` 相交 |
| Main consumer | Q/K/V 和同一个 support 的选择语义 | `O [B,N,Hq,D]`、`LSE [B,N,Hq]` | 对每组 `G=Hq/Hkv` heads 只在有效 key 上归一化 |

**三组可直接用来构造测试的 expected values：**

| 场景 | `midx_row`、`q` | 期望 `block_ids/valid_count` | 期望 effective keys |
|---|---|---|---|
| tie + local | `[0.7,0.7,0.2,-inf]`，`q=9,N=14,Bk=4,k=2` | `[0,2]/2` | `[0,1,2,3,8,9]` |
| early + invalid | `[0.4,-inf,-inf,-inf]`，`q=1,N=14,Bk=4,k=2` | `[0,-1]/1` | `[0,1]` |
| local-only budget | `[-inf,-inf,0.8,-inf]`，`q=8,N=14,Bk=4,k=1` | `[2]/1` | `[8]` |

第三行是**额外的边界测试**：`k=1` 时仍不能误认为“总要选一个 nonlocal + local”。这些输入是手工构造，需作为 fixture 注入 Reference 才属于实际代码测试；表中期望值本身不是本轮的 PyTorch 运行结果。

## 3. 错误实现会在哪里首先被抓到？

| 容易写错的简化 | 最小反例 / 预期失败 | 最短判别测试 |
|---|---|---|
| 先 BlockMax 再 causal mask | 上例 `q=9`：block 2 被未来 9.5 污染 | 针对 `q=9` 断言 block 2 分数 **0.2**，block 3 **-inf** |
| 强制 local 后再额外追加 local | `k=2` 却产生 3 个 ID 或重复 local | `q=9` 断言 `len(ids)=2`、local 2 恰好一次 |
| 对 selected values 用 `isfinite` | forced-local `+inf` 被误判 invalid | `q=1` 断言 `[0,-1]`、`valid_count=1` |
| 无效 ID 直接变 `-1`，**然后**排序 | `[0,-1]` 升序得到 `[-1,0]`，padding 跑到前面 | `q=1` 断言所有 `-1` 必须只在尾部 |
| 把 relevance 排名当 canonical ID 排序 | `q=9` 得 `[2,0]` 而非 `[0,2]` | 同一选中集合再断言有效 ID 升序 |
| 把 `valid_count×Bk` 当有效 token 数 | `q=9` 得到 8 而非 6；`q=1` 得到 4 而非 2 | 通过 expanded support 精确计数 |
| 多写重复 defensive validation | C02 的内部 `Midx` 已有 C01 基础合同，异常检验遮蔽几何本身 | C02 只需要明确 `Bk>0`、`1≤k≤Nb`、`Nb=ceil(N/Bk)` 等直接影响数学的参数检查；**不泛化到外部 API** |

这张表是**测试设计建议**，并没有执行 repository PyTorch 测试。

## 4. Producer 可以更严格，Consumer 可以更宽松

C02 **承诺的 output**：合法 ID 不重复、local 恰好一次、合法前缀**升序**、尾部 `-1`；`valid_count` 是合法块数。

Phase 1 `validate_fixed_block_ids` **接受的 input**：合法范围、无重复、至少一个合法 ID、`-1` 只出现在尾部；**合法块不要求已经升序**。例如 `[2,0]`（不含 padding）是有效的固定 metadata，但并不是 C02 的 canonical 输出。

这不是规范冲突：`Producer 输出集合 ⊂ Consumer 接受集合`。未来替换成 GPU selection kernel 时，应验证新 producer 的**更强输出承诺**；Main 不应因为接收宽松就放弃 canonical producer 测试。

参考：[C02 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L28)、[Phase1 support validator](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L5)。

## 5. Module 到底应该持有什么，为什么 real/fixed 共用 Main？

```text
                    CausalMSAAttention（长期 Module）
                     ├── Main Parameters: q/k/v/o_proj
x_attn [B,N,d_model] ─┤
                     └── Index Parameters: q_idx_proj, k_idx_proj
                              │ (x_attn.detach() 是 C03 intended 边界)
                              ↓
                    Index token scores → BlockMax
                              ↓
                            C02 selection ──┐
                                            ├─ block_ids → effective support → Main
              fixed_block_ids (测试注入) ────┘                          │
                                                                    O/LSE
                                                                      ↓
                                                             flatten + o_proj
                                                                      ↓
                                                              [B,N,d_model]
```

- **持久 Parameter owner** 是 Attention `nn.Module`，Parameter 随模型保存/加载/更新；把算法 helper 移到独立文件，不意味着这些参数的所有权改变。
- **临时 forward Tensor** 包括 Q/K/V、Qidx/Kidx、`Midx`、Main `O/LSE`，均按调用产生；不要把所有中间量都永久挂成 Module 字段。
- **Metadata** `block_ids` 与 `valid_count` 表达路由决定；它们本身不是模型权重，`block_ids` 是两种 producer 的公共接口。
- **Diagnostics/aux** 只输出确有消费者需要的观测量，不为省一次 recompute 就无条件暴露所有 Tensor、延长 graph lifetime。
- **fixed selection** 是**对照注入点**，不是第二个 Attention 算法。使用相同 `block_ids`，real/fixed 必须共享 Main 的 support 与计算语义。
- **detach 的边界**：C03 文档提出让 Index 输入来自 `x_attn.detach()`，其梯度语义需要 C04 gradient probe，不能只凭 forward 图宣称已验收。

**故障定位的逻辑**：不能只比较 `real 输出` 与 `fixed 输出` 而不控制 support。至少区分三种对照：

| 对照 | 固定条件 | 能排除/缩小什么 | 仍不能证明什么 |
|---|---|---|---|
| **real-to-fixed replay** | 同权重、同输入，将 real 实际产生的 `block_ids` 原样注入 fixed，比较 `O/LSE` | 是否在公共 Main/support 接口之后出现两条路径的语义不一致 | 两者一致也不能证明路由选块正确 |
| **known-good fixed fixture** | 由独立 Oracle 给定合法 support，固定 Main 的 Q/K/V | fixed 错时优先查 support/Main/shape；fixed 对而 real 错时缩小到 Index/Selection/交接 | “real 错”不能仅凭 fixed 不同直接断言 Index 某一行有 bug |
| **same-support Main differential** | 冻结同一 support，比较 gathered 与 masked-dense Oracle 的 `O/LSE` | Main 的 gather、GQA group、softmax/LSE 或写回错误 | 不测哪一组 block 最应该被 Router 选择 |

这三个对照分别验证**路径一致性、给定元数据下的正确性、和 Main 的语义等价性**。最后还需独立测试 C02 producer 的 canonical 不变量：Main consumer 接受合法无序输入，不意味着 producer 可以输出乱序。

**可优化但不能乱改的边界**：将 C01/C02 替换为 fused GPU kernel，仍要保留它们的数学 relevance/selection 语义及 `block_ids` 合同；未来 Q-outer → reverse K-outer/CSR 是为 K/V reuse 做的**执行布局规划**，不构成另一套数学选择算法。

历史 C03 报告的 real-to-fixed replay 为 exact equal，all-visible sparse-to-dense O/LSE 最大误差分别 `4.47e-8` / `2.38e-7`；这是**原始文档的报告**，不是这次重跑。当前冻结代码已增加后续 FULL/SPARSE、KL diagnostics 的分支，不能倒填成 C03 当年已经验收训练。

参见 [C03 Closure §3/§8](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119)、[当前模块源码](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L95)。

## 6. 一次新的“闭卷重建”：不要照抄刚才的样例

新条件：`N=11`、`Bk=3`、`k=2`、某一 `[b,q,g]` 行 `q=6`；已正确完成 C01 后得到 `Midx=[0.5,0.5,0.1,-inf]`。

先不看源码回答：

1. 算出 `Nb`、local ID；列出 ranking score、stable 排名的 `top_values/top_ids`、invalid mask、`valid_count`、最终 `block_ids`。
2. 展开成精确 effective token positions。解释为什么实际可见数量不等于 `k×Bk`，并给一个关于 tie 的单测。
3. 写出 **不依赖 PyTorch 语法** 的三个函数边界（score/blockmax、selection、support/Main），给每个边界一个针对性错误反例。
4. 若上线后的 GPU top-k 路径错，如何用 fixed selection 和同 support 的 differential test 缩小故障范围？

**自检答案放在文末**。先自行在纸上列出每一步的中间态，再向下翻到“答案核对区”，避免刚读完题目就被答案提示。

通过这些任务只能说明**这份材料具备恢复推理的路径**；**只有未来你本人真正无提示做出来**才能把 retention 标为 `verified`。

---

### 来源及使用建议

- 原课程合同：[C01](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md) / [C02](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)；API 细节仍回查 [P2 PyTorch Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md)。
- 现有工程大文档仍看 [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)；原 W02 速读条目保留：[REVIEW_CANDIDATES](REVIEW_CANDIDATES.md)。
- 本次增量只在 **完整手工数值链 + 错误实现与最短测试 + 真正新的迁移题**。不替代冻结 Reference、训练诊断或历史 Gate。

## 自检答案核对区（完成 §6 后再阅读）

**§6 的自检锚点**：`Nb=4`、local=2；stable ranking 按 `[2,0,1,3]`，top IDs `[2,0]`、top values `[+inf,0.5]`；`valid_count=2`、canonical `[0,2]`；effective keys `{0,1,2,6}`，共 **4** 个。若移除 local override，top-2 会是 `[0,1]`，这是一个简单的 local 强制性反事实。

这只是文档给出的 expected values；没有你的真实无提示作答，就没有长期保持的验收证据。
