# P1-C01 代码任务｜Support Contract

## 目标

实现：

```python
validate_fixed_block_ids(...)
block_ids_to_group_mask(...)
```

把：

```text
block_ids [B,N,Hkv,Ksel]
```

转换为：

```text
group_mask [B,N,Hkv,N] bool
```

`group_mask[b,q,g,k] == True` 表示：对样本 `b`、query `q`、KV group `g`，key token `k` 属于 selected blocks 且满足 `k <= q`。

## 文件

```text
src/msa_lab/contracts/support.py
learning_tasks/phase1/test_p1_c01_support.py
```

## Checkpoint C01-A｜输入合同

完成 `validate_fixed_block_ids`：

- `block_ids` 必须是 rank-4 `[B,N,Hkv,Ksel]`；
- dtype 必须是整数；
- `seq_len > 0`，`block_size > 0`；
- 本轮 causal self-attention 要求 `block_ids.shape[1] == seq_len`；
- `n_blocks = ceil(seq_len / block_size)`；
- valid IDs 范围 `[0, n_blocks)`；
- 只允许 `-1` padding；
- `-1` 只能出现在尾部；
- 同一 `[b,q,g,:]` 内 valid IDs 唯一；
- 不自动排序、不自动去重、不补 local block。

先运行：

```bash
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py -k "reject"
```

## Checkpoint C01-B｜Block → Token

对每个 block ID `r`：

```text
start = r * block_size
end   = min((r + 1) * block_size, seq_len)
```

将 `[start, end)` 内 token 标为 selected。

此时先不考虑 causal，可在 debugger 观察一个 query/group 的 raw token mask。

## Checkpoint C01-C｜Causal Intersection

建立：

```text
causal[q,k] = (k <= q)
```

并计算：

```text
effective_mask = selected_token_mask & causal_mask
```

若任意 `[b,q,g]` 的 effective support 为空，抛出明确异常。

运行完整 C01：

```bash
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

## 必须观察的 shape

```text
block_ids         [B,N,Hkv,Ksel]
key_positions     [N]
query_positions   [N]
group_mask        [B,N,Hkv,N]
```

## Golden cases

练习测试覆盖：

1. current block 只保留 causal prefix；
2. 两个 GQA groups 使用不同 blocks；
3. block ID 排列改变不改变数学 support；
4. 加入 future-only block 不改变 support；
5. 全 future-only 导致 empty effective support 并 reject；
6. duplicate / out-of-range / padding 错位 / shape 错位 reject。

## C01 Exit

- C01 练习测试全过；
- 正式全量测试仍通过；
- 你能在 debugger 中指出 `group_mask[b,q,g,:]`；
- 不把 raw block IDs、effective token set、未来 gather order 混为一谈。
