# P2-C04 Findings

## Confirmed code facts

### 1. C03 attention path

`CausalMSAAttention.forward` currently computes:

```text
x_attn
├-> Main q/k/v
└-> x_attn.detach()
    -> q_idx/k_idx
    -> causal_index_blockmax
    -> Midx
    -> select_topk_blocks
    -> block_ids / valid_count

block_ids + Main q/k/v
-> gathered_sparse_gqa
-> O/LSE
-> o_proj
```

### 2. Fixed support currently bypasses Index computation

When `fixed_block_ids` is supplied, current C03 code directly uses fixed metadata and does not compute `q_idx/k_idx`.

C04 gradient probes likely need to separate:

```text
who produces support
!=
who is scored/trained on that support
```

Therefore fixed support should not automatically imply “no Index student computation” once routing supervision is introduced.

### 3. C01 already computes token-level Index scores internally

`causal_index_blockmax` contains:

```text
token_score [B,N,Hkv,N]
-> causal token score
-> BlockMax
-> Midx [B,N,Hkv,Nb]
```

but its public output is only `Midx`.

C04 student needs token-level logits on the effective support. Do not reopen C01 merely because the needed tensor exists internally; first decide whether recomputation or a new C04-local boundary is cleaner.

### 4. Phase-1 Main already computes selected logits/probabilities internally

`gathered_sparse_gqa` computes per `[b,query,hkv]`:

```text
support row
-> selected_indices
-> q_row [G,D]
-> k_selected [M,D]
-> score_selected [G,M]
-> prob_selected [G,M]
-> O/LSE
```

but public output exposes O/LSE, not selected logits/probabilities.

Teacher construction therefore faces the same design choice: expose frozen internals vs minimal transparent recompute outside the frozen Oracle.

### 5. Effective support adapter already exists

`block_ids_to_group_mask` provides the existing canonical conversion:

```text
block_ids [B,N,Hkv,Ksel]
-> exact causal token support [B,N,Hkv,N]
```

C04 should reuse this semantic contract rather than invent another interpretation of selected blocks.

## Theory constraints already settled

```text
student:
  Index token logits on same effective support -> softmax -> P_idx

teacher:
  Main per-Q-head selected logits
  -> softmax per Q head
  -> mean probabilities over G heads in each Hkv group
  -> detach

loss:
  KL(P_teacher || P_idx)
  -> one row loss per (B, query, Hkv)
  -> mean over valid rows
```

Local student-logit gradient:

```text
P_idx - P_teacher
```

Gradient ownership:

```text
routing KL -> Index q/k projections      yes
routing KL -> Main teacher               no
routing KL -> shared x_attn producer     no
```

## Implementation mental models confirmed with learner

### Gather：逐行语义如何翻译成 Tensor API

Main K 选取的原始算法只有一行：

```python
token_id = safe_token_ids[b, q, h, m]
k_selected[b, q, h, m, :] = k[b, token_id, h, :]
```

`torch.gather` 按标量而不是“整条向量”定义，因此先把末尾的 `:` 展开成
`d` 循环：

```python
k_selected[b, q, h, m, d] = k[b, token_id, h, d]
```

随后只做 API 所需的轴对齐：

```text
K input: [B,Nquery,Hkv,Nkey,D]
index:   [B,Nquery,Hkv,M,   D]
                         ^ dim=3
output:  [B,Nquery,Hkv,M,   D]
```

对输出坐标 `[b,q,h,m,d]`，`index[b,q,h,m,d]` 的值只替换 input 的
`Nkey` 坐标；其他坐标保持不变。`unsqueeze` 新增 size=1 的逻辑轴，
`expand` 让该轴上的多个坐标引用同一份底层数据，通常不物理复制：

```text
K 沿 Nquery expand：每个 query 查看同一张 K 表；
index 沿 D expand：完整 K 向量的每个 d 使用同一个 token ID。
```

Index K 使用同一语义，但原始 `[B,Nkey,1,didx]` 中的 `1` 是共享
Index-K head，需要逻辑展开到 Hkv；Main/Index 分别从同一份四维
`safe_token_ids` 派生最后一轴为 `D` / `didx` 的 gather index。

### KL：padding 与空 row 的数值边界

Forward KL 按 row 计算：

```text
sum_m(P_teacher log P_teacher - P_teacher log P_idx)
```

透明 Reference 使用以下对应关系：

```text
log Q：直接 log_softmax(logits)，避免 softmax 后下溢再 log(0)；
P log P：torch.xlogy(P,P)，显式实现 0 log 0 = 0；
padding：依据 selected_valid 把 log Q 和 token KL 贡献置零；
empty row：softmax 前使用有限占位 logits，row KL 后排除；
all-empty batch：valid-row 分母 clamp 到 1，返回留在 autograd 图中的 scalar 0。
```

KL 沿 M 求和，不额外除以 token 数；随后只对 `row_valid` 取平均。

## Confirmed interface decisions

1. C04 routing KL Reference 消费已经产生的 token-level bool support：
   `token_support [B,N,Hkv,N]`。`block_ids -> token_support` 继续由现有
   `block_ids_to_group_mask` 合同负责。
2. Reference 消费 projected Main q/k 与 Index q/k，不接收 `x_attn`、projection
   modules、V、`block_ids`、`block_size` 或 `lambda_kl`。
3. Main teacher 与 Index student logits/probabilities 在 C04 内按最终 token support
   最小 recompute；不为复用局部中间量 reopen C01 或 frozen Main Reference。
4. `P_teacher.detach()` 属于 C04 KL 计算；`x_attn.detach()` 属于 attention 的
   Index projection 入口。
5. fixed support 只替换 support producer。需要 routing KL 时仍计算 q_idx/k_idx，
   但不运行 C01/C02 selection。
6. selected-support 与未来 full causal support 通过同一个 token-level support
   输入复用 teacher/student/KL 定义；C04 不实现 C05 调度。

## Resolved integration questions

1. `CausalMSAAttention` 使用显式 `compute_routing_kl` runtime signal 区分 routing-loss
   path 与普通 C03 replay。
2. standalone Reference 的稳定输出只保留 scalar loss；per-row KL 不扩大 public contract。
3. `routing_kl` 作为训练量进入返回状态，不受诊断开关 `return_aux` 控制；该最小接口已
   足够完成 one-layer evidence，模型级结构化 loss 汇总留给后续训练集成。

## Closeout performance boundary

当前实现是 correctness Reference，不是 production MSA execution path：

```text
token_support / positions: [B,Nquery,Hkv,Nkey]
selected Main K:           [B,Nquery,Hkv,M,D]
selected Index K:          [B,Nquery,Hkv,M,didx]
```

主要性能债：

- dense token support、完整 positions 与全 `Nkey` 排序重新引入 `O(B*Hkv*N^2)`
  存储，以及每 row 的 `O(N log N)` 排序；
- `expand` 通常只是 view，真正昂贵的是 gather 后 selected-K Tensor 的物化；
- routing KL 为 teacher/student 重算 selected QK/softmax，尚未复用 Main/Index forward
  的 LSE；
- teacher 在输出概率后 detach，梯度归属正确，但未来 mature path 可从入口用
  detached q/k 或 `no_grad` 避免建立无用 autograd 图；
- student 同时形成 `softmax` 与 `log_softmax`，其中最终 KL 只需要后者；
- bf16/fp16 训练尚未建立 fp32 logits/LSE/KL accumulation contract。

后续性能阶段应保留本 Reference 为 Oracle，另建 compact metadata、query chunking 与
fused/tiled execution path，并用 parity evidence 证明等价；不要原地优化本文件。

## Known non-goals

- no Phase-1 sparse Reference optimization;
- no adaptive lambda research;
- no joint-backbone routing research;
- no C05 warmup/resume state machine;
- no production kernel/scheduler work.
