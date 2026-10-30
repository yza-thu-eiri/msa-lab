# Foundation Interlude — Dense Core Reconstruction（学习已收口）

> 状态（2026-09-12）：F0–F3 learner candidate 与六课 seed/candidate 源码对照均已完成。
> 本任务的完成标准是 dense core 不再是黑盒，不要求立即替换 active runtime。
> `learning_scratch/` 保留学习实现，dense seed 继续作为当前 baseline；下一次主线动作是
> learner 确认后恢复 P2-C03 顶层设计。

## 为什么现在插入这一段

Phase 1 已建立 sparse Main 的 correctness References，P2-C01/C02 已建立 Index 与
Selection。但模型、dense GQA backend 与训练基础仍来自初始 seed；如果直接进入 C03，
`Index -> Selection -> Main` 会被接进一个 learner 尚未真正掌握的 attention 外壳。

本任务把 dense seed 从黑盒变为可解释 baseline，并让 learner 在不重开 P1/P2 frozen
References 的前提下，亲手重建 dense core 的透明 candidate。它不是新的 P2 chapter；
完成后恢复 P2-C03 顶层设计，不自动执行 active-source promotion。

## 整体数据流

```text
input_ids [B,T]
-> token embedding + position embedding
-> residual stream x [B,T,d_model]
-> TransformerBlock
   -> ln1 -> CausalGQAAttention -> residual
   -> ln2 -> FeedForward -> residual
-> final norm -> tied lm_head
-> logits [B,T,vocab] -> optional cross-entropy loss
```

attention 内部：

```text
x_attn [B,T,d_model]
-> q/k/v projections
-> q [B,T,Hq,D], k/v [B,T,Hkv,D]
-> dense GQA backend
-> output [B,T,Hq,D], lse [B,T,Hq]
-> o_proj
-> attn_out [B,T,d_model]
```

P2-C03 将在这个相同边界内把 dense backend 路径换成
`Index -> Selection -> frozen Main`；本任务不实现该 MSA 路径。

## Learner-owned reconstruction artifacts

| Component | Learning artifact | 输入 -> 输出 | 关键不变量 |
|---|---|---|---|
| Dense GQA backend | `learning_scratch/foundation_f1_dense_gqa_candidate.py` | Q/K/V -> `AttentionOutput` | GQA 映射、causal、O/LSE 布局 |
| Attention module | `learning_scratch/foundation_f2_attention_candidate.py` | `x_attn` -> `attn_out, aux` | projection width、head reshape、`main_lse` aux |
| Transformer block / FFN | `learning_scratch/foundation_f3_feedforward_candidate.py` | residual x -> residual x | pre-norm 与两次 residual |
| Tiny LM | `learning_scratch/foundation_f3_tiny_lm_candidate.py` | IDs -> learner LM output | embedding、ModuleList、tied head、loss |

`backends/base.py` 的 `AttentionOutput` / backend contract 与 `ModelConfig` 的核心模型
字段，会在相关 component 的设计阶段由 learner 解释并按需改写。CLI、manifest、
JSONL writer 等薄包装不在本任务的 learner-owned implementation target 中。

## 工作方式与 checkpoints

先共同完成每个 component 的输入、输出、axis ownership、语义中间量和下游消费者
分解；再一次性建立该 component 的完整 learner scaffold。checkpoint 是 review 和
证据坐标，不是人为阻止一次完整实现的闸门。

learner 完成 F1–F3 candidate 主路径后，进入源码对照阅读。
该阅读从现有外层调用出发，逐类比较 seed 与 learner candidate；相同计算跳过，
API、state、dtype、shape contract 与 execution 差异必须展开：

```text
docs/learning/FOUNDATION_DENSE_SOURCE_READING_GUIDE.md
docs/learning/FOUNDATION_DENSE_SOURCE_DIFF_LEDGER.md
```

这一步仍属于 Foundation Interlude，不激活 C03；checkpoint/resume、routing API 与
production kernel 仅标记为 deferred，不在当前阅读中展开。

### F0 — 全链路阅读与 shape ledger

只读追踪 `TinyCausalLM.forward` 到 `CausalGQAAttention`、backend，再回到 loss。
对每层记录：输入 shape、参数、输出、消费者、梯度来源。完成时 learner 能说明
`input_ids` 为什么不能直接进入 attention，以及 `x_attn` 在何处产生。

### F1 — dense GQA backend

先重建 Q/K/V 到 O/LSE 的数学和 tensor 语义。learner 亲写一个小型 GQA hand case 或
独立 Oracle，覆盖 `Hq/Hkv/G` 映射、causal key axis 与 LSE。通过后完成 F1 学习
checkpoint；不自动 promotion 到 active backend source。

#### F1 学习笔记：causal mask 的行、列与广播

对 score 的最后两个轴，始终固定如下解释：

```text
score[..., tq, tk]
          行   列
          query key
```

因此 causal valid mask 的每一个元素必须表示：

```text
valid_mask[tq, tk] = (tk <= tq)
```

最直接、可推广到不同 query/key position 集合的 tensor 表达是：

```python
query_idx = torch.arange(T, device=q.device)[:, None]  # [T, 1]，行
key_idx = torch.arange(T, device=q.device)[None, :]    # [1, T]，列
valid_mask = key_idx <= query_idx                      # [T, T]
```

广播后，`valid_mask[i, j]` 就是 “query 位置 `i` 是否可读取 key 位置 `j`”。它是
包含对角线的下三角 True 矩阵：过去和当前位置有效，未来位置无效。

若 mask 的语义是 **valid**，则 `Tensor.where` 的 True 分支正好保留原 score：

```python
masked_score = qk_score.where(
    condition=valid_mask,
    other=float("-inf"),
)
```

即 `valid=True -> 保留 score`，`valid=False -> 替换 -inf`。如果改用
`invalid_mask`，则要么在 `where` 中取反，要么使用
`qk_score.masked_fill(invalid_mask, float("-inf"))`。不要仅凭 self-attention 中
Q/K 都恰好为 `arange(T)` 的数值巧合交换行/列命名；score 的 axis ownership 才是
可推广的合同。

### F2 — attention module

从 `x_attn` 创建 q/k/v projections、reshape、backend call、o_proj 与 layer-prefixed
aux。保持 `CausalGQAAttention.forward(x, return_aux=...)` 的外部合同。通过后，
TransformerBlock 无需知道 backend 内部细节。

#### F2 学习笔记：head 合并与 output projection

backend 的 main output 是每个 Q head 独立计算的 `O_heads = P @ V`：

```text
O_heads: [B,T,Hq,D]
```

它不是最终 residual-stream output。应先将相邻的 `[Hq,D]` 合并为
`[Hq×D]`，再输入可学习的 `W_O` / `o_proj`：

```text
Concat(O_heads) [B,T,Hq×D]
-> W_O
-> attn_out [B,T,d_model]
```

`W_O` 允许多个 head 的 channel 做可学习的交叉混合，并将结果送回 residual
feature space。当前 `Hq×D=d_model` 只意味着矩阵数值上为方阵，不意味着它是
identity 或多余的变换。

`reshape(B, T, -1)` 中的 `-1` 只表示由总元素数自动推断该维度；它不自带
“合并轴”的语义。本例保留 `B,T` 后恰好只剩相邻的 `Hq,D`，故推断结果为
`Hq×D`。若希望代码直接表达“合并 Hq 与 D”，可使用 `flatten(2,3)`。

### F3 — TransformerBlock 与 TinyCausalLM

重建 pre-norm/residual/FFN、embedding、block stack、tied LM head 与 optional loss。
保持：

```text
TinyCausalLM.forward(input_ids, labels=None, return_aux=False)
-> LMOutput(logits, loss, aux)
```

完成时，dense 模型可以用既有训练基础设施运行，但本任务不要求重写 trainer。

## Evidence 与未来 promotion

本轮学习已经具备 candidate forward/loss/backward 与小型 float32 seed differential，足以
支持“dense core 不再是黑盒”的学习结论。它不能证明低精度、rectangular causal、
state-dict compatibility 或 GPU performance，这些不作为返回 C03 的阻塞项。

如果未来明确启动 active-source promotion，再按顺序补齐：

1. learner-owned hand evidence；
2. 最窄的 component check；
3. stable regression；
4. 与 `seed-v1.0` 或 frozen dense Reference 的行为差分；
5. learner 对参数、shape、梯度边界的口头解释。

`seed-v1.0` 只作为 baseline/Oracle。若未来需要同时运行它与重建版本，使用 disposable
external worktree 或固定 golden fixture；不得在 active runtime 保留长期镜像。

## 当前明确不做

- 不修改 frozen Phase 1 或 completed P2-C01/C02 learner References；
- 不创建 C03 source、acceptance 或 MSA backend；
- 不重写 train/eval/generate/checkpoint/resume；
- 不开始 Triton、custom autograd、packed scheduling 或生产性能优化；
- 不把 seed 的 `repeat_interleave` 当作 production GQA reuse 的目标实现。

## 完成出口与定点重开

F0–F3 与源码对照已完成；learner 能从 `input_ids` 追到 `loss`，并解释 dense attention
的参数、tensor、operator、autograd 和调用边界。当前退出 Foundation，等待 learner
确认后恢复 P2-C03 顶层设计。

未来只在以下时机定点重开，不整章重学：

```text
P2-C03：重开 CausalGQAAttention/backend 边界，确定 Index/Selection/Main 插入点。
P2-C05：重开 cfg、module path 与 state_dict 影响，处理真实状态恢复合同。
P3：重开 SDPA 与显式实现的中间 Tensor 生命周期，连接 GPU kernel 设计。
显式 active promotion：重开 LSE dtype、rectangular causal、validation 与差分 gate。
```
