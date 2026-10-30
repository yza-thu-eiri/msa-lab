# PyTorch Phase 2 Learning Notes

## Purpose

This is a living API/implementation notebook for Phase 2. It is not a prewritten tutorial and should not be filled speculatively.

Add an entry only when an API or implementation pattern is actually learned, reused, or blocks progress.

Each useful entry should answer:

```text
What problem does this operation solve?
What are the important input/output shapes?
What is the smallest syntax worth remembering?
Where does it appear in the MSA pipeline?
What common mistake should be avoided?
```

Prefer short, learner-written explanations over exhaustive API documentation.

## Carry directly from Phase 1

Normally reuse without re-teaching:

- `reshape`;
- `softmax(dim=-1)`;
- `repeat_interleave`;
- `expand`;
- `clone`;
- CUDA Event timing basics.

Brief reminder on first reuse when useful:

- `flatten`;
- `None` / `unsqueeze` / broadcasting;
- `logsumexp`.

Use a small isolated example when needed:

- nontrivial `matmul` / `@` / `transpose` combinations;
- `torch.where(condition)[0]`;
- `torch.arange` with deliberate device/dtype handling.

Do not assume fluency yet for:

- `einsum`;
- functional `torch.gather`;
- autograd/gradient-inspection APIs beyond what has been explicitly used;
- optimizer/checkpoint/RNG state APIs;
- new training or routing utilities introduced in Phase 2.

## Phase 2 entries

Add entries here incrementally during P2-C01 and later chapters. Do not pre-fill future APIs simply because they may be used later.

### P2-C01 — 整数参数校验时单独拒绝 `bool`

Python 中 `bool` 是 `int` 的子类，因此：

```python
isinstance(True, int)   # True
isinstance(False, int)  # True
```

如果某个参数在语义上必须是“真正的整数”，只检查
`isinstance(value, int)` 会错误地接受 `True` 和 `False`。可以先排除
`bool`，再拒绝其他非整数类型：

```python
if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError("value 必须是真正的整数，不能是 bool")
```

在 C01-A 中，这用于 `block_size` 的类型合同。类型检查之后再单独检查
`block_size > 0`，从而区分“类型错误”和“整数取值范围错误”。

### P2-C01 — `permute`、批量矩阵乘法与 singleton 广播

`permute` 按给定顺序重新排列全部轴；参数写的是“新位置依次取原来的哪条轴”：

```python
q_for_score = q_idx.permute(0, 2, 1, 3)  # [B,Hkv,Nq,didx]
k_for_score = k_idx.permute(0, 2, 3, 1)  # [B,1,didx,Nk]
```

随后使用 `@` 时，最后两维执行矩阵乘法，前面的维度按广播规则处理：维度相等，
或其中一个为 `1`。因此 Kidx 的 singleton 轴会共享到所有 `Hkv` group，而不是
物理上存在多个 K heads。结果为 `[B,Hkv,Nq,Nk]`，再换轴回
`[B,Nq,Hkv,Nk]`。

常见错误：只看维度数字，不标记 `Nq/Nk` 的语义，容易把 query 与 key 轴换反。

### P2-C01 — `None` 索引、广播比较与 causal mask

对 `position [N]` 插入 singleton 轴：

```python
key_position = position[None, :]    # [1,Nk]
query_position = position[:, None]  # [Nq,1]
visible = key_position <= query_position
```

比较前，两者广播成 `[Nq,Nk]`。每一行固定一个 query 位置，每一列固定一个 key
位置，因此 `visible[q,k]` 表示 `k <= q`。`torch.arange` 应显式跟随参与计算的
Tensor device：

```python
position = torch.arange(sequence_length, device=token_score.device)
```

常见错误：把两种 `None` 位置写反，导致 mask 的行列语义颠倒。

### P2-C01 — `masked_fill` 与负无穷

`tensor.masked_fill(mask, value)` 会在 `mask == True` 的位置写入 `value`。如果
已有的是“可见位置为 True”的 mask，填充非法位置前要先取反：

```python
masked = score.masked_fill(~visible, float("-inf"))
```

`float("inf")` 和 `float("-inf")` 分别创建 Python 浮点正、负无穷；PyTorch 在
写入时会转换到目标 Tensor 的 dtype/device。C01 用 `-inf` 表示 future-only 或
其他无可见 token 的候选，使后续 `max` 不会误选它。

常见错误：忘记 `masked_fill` 填的是 mask 为 True 的位置，从而把可见区域清掉。

### P2-C01 — `F.pad`、block reshape 与 ceil 整除

一维 key 轴右侧补齐的最小形式是：

```python
padded = F.pad(score, pad=(0, padding_length), value=float("-inf"))
```

`pad=(0, padding_length)` 作用于最后一维：左侧补 `0` 个，右侧补
`padding_length` 个。补齐长度由下式得到：

```python
num_blocks = (sequence_length + block_size - 1) // block_size
padding_length = num_blocks * block_size - sequence_length
```

补齐后，最后的 key 轴可以 reshape 为 `[num_blocks, block_size]`。前一维选择
block，最后一维枚举该 block 内的 token。padding 必须是 `-inf`，否则 partial
last block 的最大值可能被伪造的 padding 值改变。

### P2-C01 — `Tensor.max(dim=...)` 的返回结果

指定 `dim` 时，`Tensor.max` 同时返回最大值和最大值所在下标：

```python
result = block_view.max(dim=-1)
block_score = result.values
winner_offset = result.indices
```

也可以直接使用 `.max(dim=-1).values`。C01 只需要 block score，因此取
`.values`；`.indices` 是 block 内 winner 的位置，不是 C02 的 block ID。

常见错误：把整个返回对象当成 Tensor 继续传递，或者误把 `.indices` 当作最终
selection metadata。

### P2-C02 — `expand` 与 `scatter` 表达每个 row 的一个目标位置

`local_block_ids [N]` 保存每个 query 对应的 local block ID。为所有 batch 和
`Hkv` group 建立 scatter index：

```python
local_index = local_block_ids[None, :, None, None].expand(B, N, Hkv, 1)
ranking_score = ranking_score.scatter(-1, local_index, float("inf"))
```

`local_index [B,N,Hkv,1]` 的最后一个 `1` 表示每个 row 只写一个位置；其中的整数
值才是 `Nb` 轴上的目标 block ID。`expand` 只把同一份 query-to-local 映射共享到
batch/group 轴，不会把 index 展开成完整 `[B,N,Hkv,Nb]` mask。

常见错误：把 boolean mask 传给 `scatter(index=...)`。`scatter` 需要整数位置；
已有 boolean 条件时应使用 `masked_fill`。

### P2-C02 — stable relevance sort 与 `values/indices`

```python
ranked_values, ranked_ids = torch.sort(
    ranking_score,
    dim=-1,
    descending=True,
    stable=True,
)
top_values = ranked_values[..., :k]
top_ids = ranked_ids[..., :k]
```

最后一轴原本按 block ID `0..Nb-1` 排列，因此 stable descending sort 在分数相同
时保留小 ID 在前的原顺序。`values` 用于判断 selected slot 是否为 `-inf`，
`indices` 则是原 block 轴位置，也就是 block ID。

### P2-C02 — `isneginf`、sentinel 与 canonical padding

`torch.isneginf(top_values)` 只标记 `-inf`，不会把 forced-local 的 `+inf` 误判为
invalid。对 bool mask 的最后一轴求和可得到每个 row 的真实 valid 数量：

```python
invalid_mask = torch.isneginf(top_values)
valid_count = (~invalid_mask).sum(dim=-1)
```

canonicalization 使用 `num_blocks` 作为整数 sentinel：它大于所有合法 ID，升序
排序后会落在尾部，随后再用 `masked_fill` 改成 `-1`。不要在升序排序前直接写
`-1`，否则 padding 会移动到 valid prefix 前面。

### Foundation F3 — optional Tensor 用 `is not None` 判断是否传入

`labels: torch.Tensor | None` 的语义是“训练调用是否提供监督目标”，而不是 Tensor
里的数值是否为真。因此应判断对象是否存在：

```python
if labels is not None:
    ...
```

不能写 `if labels:`。多元素 Tensor 没有唯一的 Python 真值含义，PyTorch 会拒绝
这种判断；而且我们要判断的是调用方是否传入 labels，不是 labels 内 token ID 的值。

### Foundation F3 — `F.cross_entropy` 接收 raw logits 与 class-index target

语言模型的 raw logits 和 target token ID 分别是：

```text
logits: [B,T,V]，每个位置对 V 个 vocabulary token 的未归一化分数
labels: [B,T]，每个位置唯一正确 token 的整数 ID
```

将 batch、token 两轴视作分类样本轴时，可显式合并：

```python
flat_logits = logits.flatten(0, 1)  # [B*T,V]
flat_labels = labels.flatten(0, 1)  # [B*T]
loss = F.cross_entropy(input=flat_logits, target=flat_labels)
```

不要在 `F.cross_entropy` 前手动 `softmax`。该函数接收 raw logits，内部用数值稳定的
`log_softmax`，再由每个 target ID 选择正确类别并做负对数/默认平均。对概率再
`softmax` 会把概率当作新的未归一化分数，改变目标函数与梯度。

### P2-C03 — Index projection 的 head ownership：`Hkv` 个 Qidx router，共享一个 Kidx head

C03 的 routing metadata 最终按 KV group 产生：

```text
block_ids [B,N,Hkv,k]
```

因此每个 token 要产生 `Hkv` 个 group-specific Index query，也就是 `Hkv` 个 router
query vector：

```python
q_idx_proj = nn.Linear(d_model, Hkv * index_dim, bias=False)
q_idx = q_idx_proj(x_index).view(B, N, Hkv, index_dim)
```

同一 KV group 内的 `G = Hq/Hkv` 个 Main query heads 共用这一份 block selection；
`Qidx` 的 head 轴所以是 `Hkv`，不是 `Hq`。

Index key 则只有一个共享的 Index head：

```python
k_idx_proj = nn.Linear(d_model, index_dim, bias=False)
k_idx = k_idx_proj(x_index).unsqueeze(2)  # [B,N,1,index_dim]
```

singleton head 轴会在 C01 score 中广播给全部 `Hkv` routers。这里共享的是 **Index
K representation 的 head 轴**；不同 key token 仍各自拥有自己的 Kidx vector，Main
branch 的 K/V 也仍保持 `Hkv` heads。不要把它概括成“所有 Main KV 都全局共用”。
