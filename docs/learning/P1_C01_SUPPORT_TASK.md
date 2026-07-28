# P1-C01 代码任务｜Support Contract

## 开始前

所有命令都从仓库根目录执行。终端已经显示 `(.venv)` 时，使用 `python`：

```bash
pwd
git branch --show-current
python -m pytest -q
```

当前只修改：

```text
src/msa_lab/contracts/support.py
```

测试文件只读：

```text
learning_tasks/phase1/test_p1_c01_support.py
```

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

## Checkpoint C01-A｜输入合同

只实现 `validate_fixed_block_ids`，暂时不碰第二个函数。

必须检查：

- `block_ids` 是 rank-4 `[B,N,Hkv,Ksel]`；
- dtype 是整数；
- `seq_len > 0`，`block_size > 0`；
- `block_ids.shape[1] == seq_len`；
- `n_blocks = ceil(seq_len / block_size)`；
- valid IDs 范围为 `[0, n_blocks)`；
- 只允许 `-1` padding；
- `-1` 只能出现在尾部；
- 每个 `[b,q,g,:]` 至少有一个 valid ID；
- 同一 `[b,q,g,:]` 内 valid IDs 唯一；
- 不自动排序、不自动去重、不截断、不补 local block。

先运行输入合同测试：

```bash
python -m pytest -q \
  learning_tasks/phase1/test_p1_c01_support.py \
  -k "reject"
```

建议依次处理：

```text
rank / dtype / scalar parameters
→ query shape
→ valid range / negative IDs
→ tail padding
→ empty raw selection
→ duplicate
```

## Checkpoint C01-B｜Block → Token

在 `block_ids_to_group_mask` 中先调用输入校验。

对每个 valid block ID `r`：

```text
start = r * block_size
end   = min((r + 1) * block_size, seq_len)
```

将 `[start, end)` 内 token 标为 selected。最后一个不完整 block 必须裁剪到 `seq_len`。

此时可在 debugger 中观察：

```text
block_ids          [B,N,Hkv,Ksel]
selected_token_mask [B,N,Hkv,N]
```

不要通过修改测试来生成 expected mask。

## Checkpoint C01-C｜Causal Intersection

建立：

```text
causal[q,k] = (k <= q)
```

然后：

```text
effective_mask = selected_token_mask & causal_mask
```

若任意 `[b,q,g]` 的 effective support 为空，抛出包含 `empty` 或 `support` 的明确异常。

运行完整 C01：

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

再验证正式基线：

```bash
python -m compileall -q src
python -m pytest -q
```

## 必须观察的 shape

```text
block_ids           [B,N,Hkv,Ksel]
key_positions       [N]
query_positions     [N]
selected_token_mask [B,N,Hkv,N]
group_mask          [B,N,Hkv,N]
```

每次 `reshape`、`permute`、广播前后，在 debugger 中写下实际 shape，不依靠记忆猜测。

## Golden cases

练习测试覆盖：

1. current block 只保留 causal prefix；
2. 最后一个 partial block 裁剪到 `seq_len`；
3. 两个 GQA groups 使用不同 blocks；
4. block ID 排列改变不改变数学 support；
5. 加入 future-only block 不改变 support；
6. 全 future-only 导致 empty effective support 并 reject；
7. empty raw selection reject；
8. duplicate / out-of-range / 非法负数 / padding 错位 reject；
9. rank / dtype / `seq_len` / `block_size` / query shape 错误 reject。

## C01 Exit

- C01 练习测试全过；
- 正式全量测试仍通过；
- 你能在 debugger 中指出 `group_mask[b,q,g,:]`；
- 你能区分 raw block IDs、effective token set 与未来 gather order；
- 你记录了第一个真实 bug，而不是只记录最终答案。
