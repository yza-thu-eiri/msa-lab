# P1-C02 代码任务｜Masked-dense Oracle

## 前置条件

C01 全部通过后再开始：

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

当前只修改：

```text
src/msa_lab/reference/masked_dense.py
```

测试文件只读：

```text
learning_tasks/phase1/test_p1_c02_masked_dense.py
```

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

## Checkpoint C02-A｜输入合同与显式 GQA

输入：

```text
Q   [B,N,Hq,D]
K/V [B,N,Hkv,D]
G = Hq / Hkv
```

先检查：

- Q/K/V 都是 rank-4；
- batch、sequence、head dimension 兼容；
- K/V shape 一致；
- `Hq % Hkv == 0`；
- Q/K/V device 一致；
- Q/K/V dtype 一致且为 floating point；
- `block_ids` 的 B、N、Hkv 与 Q/K 对齐；
- `block_size > 0`。

然后：

```text
Q [B,N,Hq,D]
→ Q_grouped [B,N,Hkv,G,D]
```

本 Oracle 不使用 `repeat_interleave`，避免与现有 dense backend 采用同一路径共同犯错。

必须在 debugger 中确认：

```text
q.shape
q_grouped.shape
Hq == Hkv * G
```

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

判读规则：

- 同名维度对齐；
- `d` 同时出现在输入、未出现在输出，因此沿 `d` 点积求和；
- group `g` 严格对齐，不能跨 KV group；
- `q`、`k` 都保留，形成每个 query 对所有 key 的 score 行。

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

含义：

- `permute` 把 KV group 维移到和 `scores` 相同的位置；
- `unsqueeze(2)` 新增 group 内 Q-head 维；
- 长度 `1` 广播到 `G`，表示同组 heads 共享 support。

然后：

```python
invalid_mask = ~head_mask
scores = scores.masked_fill(invalid_mask, float("-inf"))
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

- softmax 沿 key 维归一化，但为每个 key 保留一个概率；
- logsumexp 沿 key 维汇总，key 维消失；
- PV 沿 key 维加权求和，key 维消失，Value 的 `D` 保留；
- `torch.softmax` 与 `torch.logsumexp` 已隐式进行 max-shift 稳定化；
- 本章先使用普通 PyTorch autograd，不写 manual backward。

## Checkpoint C02-E｜恢复模型布局

```text
output_grouped [B,Hkv,G,N,D]
→ permute       [B,N,Hkv,G,D]
→ reshape       [B,N,Hq,D]

lse_grouped    [B,Hkv,G,N]
→ permute       [B,N,Hkv,G]
→ reshape       [B,N,Hq]
```

`reshape` 不理解 head 语义；正确性来自 reshape 前已经把 `Hkv` 和 `G` 按连续 GQA 分组顺序放到相邻位置。

## 练习测试覆盖

1. all blocks selected = dense causal GQA；
2. `block_size = 1` = token-selected attention；
3. one block covers sequence = dense causal GQA；
4. O/LSE shape 正确；
5. 手写 mask 与独立 expanded-GQA Oracle 一致；
6. 扰动 unselected K/V 不改变 O/LSE；
7. 同组 heads 共享 support，但 probabilities/O/LSE 可以不同；
8. block order permutation 不改变 O/LSE；
9. future-only block 为语义 no-op；
10. shape、head divisibility、dtype 与 metadata 对齐错误被拒绝。

运行：

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
```

最后：

```bash
python -m compileall -q src
python -m pytest -q
```

## 本章明确不做

- gathered sparse；
- backend registry 接入；
-模型训练接入；
- backward 完整证明；
- FP16/BF16 容差；
- GPU benchmark。
