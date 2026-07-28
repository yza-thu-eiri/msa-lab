# P1-C02 代码任务｜Masked-dense Oracle

## 前置条件

C01 全部通过后再开始。

## 目标

实现：

```python
masked_dense_gqa(q, k, v, block_ids, block_size=...)
```

输出：

```text
O   [B,N,Hq,D]
LSE [B,N,Hq]
```

它仍计算完整 `QKᵀ`，只通过 selected-support mask 限制可见性，因此是语义 Oracle，不是性能实现。

## 文件

```text
src/msa_lab/reference/masked_dense.py
learning_tasks/phase1/test_p1_c02_masked_dense.py
```

## Checkpoint C02-A｜Shape 与显式 GQA

输入：

```text
Q   [B,N,Hq,D]
K/V [B,N,Hkv,D]
G = Hq / Hkv
```

将：

```text
Q [B,N,Hq,D]
→ Q_grouped [B,N,Hkv,G,D]
```

本 Oracle 不使用 `repeat_interleave`，避免与现有 dense backend 采用同一路径共同犯错。

## Checkpoint C02-B｜完整 Scores

使用显式 GQA 点积：

```python
scores = torch.einsum("bqghd,bkgd->bghqk", q_grouped, k)
scores = scores / sqrt(D)
```

得到：

```text
scores [B,Hkv,G,Nq,Nk]
```

观察规则：

- 同名维度对齐；
- `d` 未出现在输出，因此沿 `d` 点积求和；
- group `g` 严格对齐，不能跨 KV group。

## Checkpoint C02-C｜Mask 对齐

C01 输出：

```text
group_mask [B,Nq,Hkv,Nk]
```

变换：

```python
head_mask = group_mask.permute(0, 2, 1, 3).unsqueeze(2)
```

得到：

```text
head_mask [B,Hkv,1,Nq,Nk]
```

`1` 对应组内 Q-head 维，广播到 `G`，表示同组 heads 共享 support。

然后：

```python
scores = scores.masked_fill(~head_mask, float("-inf"))
```

## Checkpoint C02-D｜Softmax、LSE、PV

```python
probs = torch.softmax(scores, dim=-1)
lse_grouped = torch.logsumexp(scores, dim=-1)
output_grouped = torch.einsum("bghqk,bkgd->bghqd", probs, v)
```

Shape：

```text
probs          [B,Hkv,G,Nq,Nk]
lse_grouped    [B,Hkv,G,Nq]
output_grouped [B,Hkv,G,Nq,D]
```

注意：

- softmax 沿 key 维归一化，但保留 key 维；
- logsumexp 沿 key 维汇总，key 维消失；
- PV 沿 key 维加权求和，key 维消失，Value 的 `D` 保留；
- PyTorch 内部已稳定处理 `max m`。

## Checkpoint C02-E｜恢复模型布局

```text
output_grouped [B,Hkv,G,N,D]
→ permute       [B,N,Hkv,G,D]
→ reshape       [B,N,Hq,D]

lse_grouped    [B,Hkv,G,N]
→ permute       [B,N,Hkv,G]
→ reshape       [B,N,Hq]
```

## 练习测试覆盖

1. all blocks selected = dense causal GQA；
2. O/LSE shape 正确；
3. 手写 mask 与 Oracle 输出一致；
4. 扰动 unselected K/V 不改变 O/LSE；
5. 同组 heads 共享 support，但输出可以不同；
6. block order permutation 不改变 O/LSE；
7. future-only block 为语义 no-op。

运行：

```bash
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
```

最后：

```bash
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

## 本章明确不做

- gathered sparse；
- backend registry 接入；
- 模型训练接入；
- backward 证明；
- FP16/BF16 容差；
- GPU benchmark。
