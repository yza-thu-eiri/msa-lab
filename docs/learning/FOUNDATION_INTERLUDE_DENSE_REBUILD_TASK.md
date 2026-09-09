# Foundation Interlude — Dense Core Reconstruction

## 为什么现在插入这一段

Phase 1 已建立 sparse Main 的 correctness References，P2-C01/C02 已建立 Index 与
Selection。但模型、dense GQA backend 与训练基础仍来自初始 seed；如果直接进入 C03，
`Index -> Selection -> Main` 会被接进一个 learner 尚未真正掌握的 attention 外壳。

本任务把 dense seed 从黑盒变为只读 Oracle，并让 learner 在不重开 P1/P2 frozen
References 的前提下，亲手重建 active dense core。它不是新的 P2 chapter；完成后才
恢复 P2-C03 的顶层设计与激活。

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

## Learner-owned reconstruction targets

| Component | Active source target | 输入 -> 输出 | 关键不变量 |
|---|---|---|---|
| Dense GQA backend | `src/msa_lab/backends/dense_sdpa.py` | Q/K/V -> `AttentionOutput` | GQA 映射、causal、O/LSE 布局 |
| Attention module | `src/msa_lab/model/tiny_lm.py` | `x_attn` -> `attn_out, aux` | projection width、head reshape、`main_lse` aux |
| Transformer block | `src/msa_lab/model/tiny_lm.py` | residual x -> residual x | pre-norm 与两次 residual |
| Tiny LM | `src/msa_lab/model/tiny_lm.py` | IDs -> `LMOutput` | embedding、ModuleList、tied head、loss |

`backends/base.py` 的 `AttentionOutput` / backend contract 与 `ModelConfig` 的核心模型
字段，会在相关 component 的设计阶段由 learner 解释并按需改写。CLI、manifest、
JSONL writer 等薄包装不在本任务的 learner-owned implementation target 中。

## 工作方式与 checkpoints

先共同完成每个 component 的输入、输出、axis ownership、语义中间量和下游消费者
分解；再一次性建立该 component 的完整 learner scaffold。checkpoint 是 review 和
证据坐标，不是人为阻止一次完整实现的闸门。

### F0 — 全链路阅读与 shape ledger

只读追踪 `TinyCausalLM.forward` 到 `CausalGQAAttention`、backend，再回到 loss。
对每层记录：输入 shape、参数、输出、消费者、梯度来源。完成时 learner 能说明
`input_ids` 为什么不能直接进入 attention，以及 `x_attn` 在何处产生。

### F1 — dense GQA backend

先重建 Q/K/V 到 O/LSE 的数学和 tensor 语义。learner 亲写一个小型 GQA hand case 或
独立 Oracle，覆盖 `Hq/Hkv/G` 映射、causal key axis 与 LSE。通过后才 promotion 到
active backend source。

### F2 — attention module

从 `x_attn` 创建 q/k/v projections、reshape、backend call、o_proj 与 layer-prefixed
aux。保持 `CausalGQAAttention.forward(x, return_aux=...)` 的外部合同。通过后，
TransformerBlock 无需知道 backend 内部细节。

### F3 — TransformerBlock 与 TinyCausalLM

重建 pre-norm/residual/FFN、embedding、block stack、tied LM head 与 optional loss。
保持：

```text
TinyCausalLM.forward(input_ids, labels=None, return_aux=False)
-> LMOutput(logits, loss, aux)
```

完成时，dense 模型可以用既有训练基础设施运行，但本任务不要求重写 trainer。

## Evidence 与 promotion

每个 F1–F3 gate 必须按顺序具备：

1. learner-owned hand evidence；
2. 最窄的 component check；
3. stable regression；
4. 与 `seed-v1.0` 或 frozen dense Reference 的行为差分；
5. learner 对参数、shape、梯度边界的口头解释。

`seed-v1.0` 只能作为只读 Oracle。若需要同时运行它与重建版本，使用 disposable
external worktree 或固定 golden fixture；不得在 active runtime 保留长期镜像。

## 当前明确不做

- 不修改 frozen Phase 1 或 completed P2-C01/C02 learner References；
- 不创建 C03 source、acceptance 或 MSA backend；
- 不重写 train/eval/generate/checkpoint/resume；
- 不开始 Triton、custom autograd、packed scheduling 或生产性能优化；
- 不把 seed 的 `repeat_interleave` 当作 production GQA reuse 的目标实现。

## 完成出口

F0–F3 全部通过后，learner 能从 `input_ids` 画到 `loss`，并解释 dense attention 的
参数、tensor、operator、autograd 和调用边界。届时提出精确的 P2-C03 activation
状态，再等待 learner 确认。
