# Foundation Dense Core Seed / Candidate 差异账本

> 状态：源码对照已完成并收口。此账本是未来定点查询材料，不是当前 runtime
> replacement 待办；只有具体主线消费者出现时才重开对应差异。

## 使用规则

本账本服务于源码逐行阅读和 promotion-readiness，不是待办代码清单。`deferred`
表示该问题属于后续 chapter 或正式 promotion 设计，当前只需理解其影响。

定点重开索引：C03 读取 Attention/Backend；C05 读取 TinyLM/FFN STATE；P3 读取
Backend EXECUTION；只有 learner 明确启动 active promotion 时才处理完整兼容矩阵。

## 总览

| Component | 相同逻辑 | 写法等价 | API 差异 | 真实逻辑差异 | 设计原因 | Promotion 影响 |
|---|---|---|---|---|---|---|
| Tiny LM | embedding、blocks、final norm、tied head、loss、aux | `[None]`/隐式广播；`reshape`/`flatten` | `ModelConfig` vs 标量；`LMOutput` 类型名；`model.cfg` | candidate 的 config validation 边界较窄 | seed 把架构配置和 public model 绑定 | 必须保持现有构造与 output contract |
| TransformerBlock | 两次 pre-norm residual | 显式中间量差异 | cfg 下传 vs 多个标量 | 无核心数学差异 | config 减少跨层签名同步 | 保留 block public behavior |
| Attention | Q/K/V/O projection、head layout、aux | `reshape(...,-1)` 与显式 width | backend object vs direct function；cfg vs 标量 | backend 可选择性不同 | 参数拥有者与执行器解耦 | 保留 backend execution boundary |
| Dense backend | GQA causal attention、O/LSE/aux | 最终 layout 相同 | class `__call__` vs function；required/default causal；validation | SDPA vs 显式算子；LSE dtype；rectangular causal | 统一 backend contract 与执行选择 | learner 计算需装入 active backend shell |
| FFN | Linear/GELU/Linear/Dropout | Sequential vs 显式 forward | module 属性名不同 | train/eval Dropout 已对齐 | 紧凑组合 vs 可读命名 | state_dict key 需在 promotion 时处理 |

## 1. TinyCausalLM / LMOutput

### SAME

- token embedding：`[B,T] -> [B,T,d_model]`；
- learned position embedding；
- `nn.ModuleList` 保存独立 blocks；
- `final_norm -> lm_head`；
- token embedding 与 lm head weight tying；
- `return_aux` 的逐层聚合；
- labels 存在时计算 cross entropy。

### EQUIVALENT

```text
seed:      token_emb + position_emb[None]  # [B,T,D] + [1,T,D]
candidate: token_emb + position_emb        # [B,T,D] + [T,D]
```

PyTorch 会从左侧为较短 shape 补 singleton，二者 broadcast behavior 相同。

```text
seed:      logits.reshape(-1, logits.shape[-1]) / labels.reshape(-1)
candidate: logits.flatten(0,1) / labels.flatten(0,1)
```

二者都得到 `[B*T,V]` 与 `[B*T]`；candidate 更直接表达“合并 B/T”。

### API

- seed：`TinyCausalLM(cfg: ModelConfig)`；candidate：多个显式标量；
- seed 保存 `self.cfg`；candidate 保存多个 `self.xxx`；
- generation 当前读取 `model.cfg.max_seq_len`；
- seed 返回 public `LMOutput`；candidate 返回 `LMOutputCandidate`。

### LOGIC

- seed 在 model construction 调 `cfg.validate()`，一次校验 head divisibility、FFN
  width、dropout 和 backend name；
- candidate 已校验 forward 的 input rank、max length 和 labels shape，但没有等价的
 集中 architecture validation。

### STATE

- 两版 weight tying 都让 `lm_head.weight is token_embedding.weight`；
- public class/module path 改动会影响调用者和 checkpoint key，但 migration 方案 deferred。

## 2. TransformerBlock

### SAME

```text
x1 = x0 + Attention(LN1(x0))
x2 = x1 + FFN(LN2(x1))
```

两版输入输出均为 `[B,T,d_model]`，attention aux 原样返回。

### API

- seed 只接收 `cfg, layer_id`；
- candidate 显式接收 `d_model, d_ff, n_q_heads, n_kv_heads, layer_id, dropout`。

cfg 方式的当前价值是统一架构来源并减少跨层签名同步；显式标量方式更适合初次学习
每个子模块消费哪些字段。

## 3. CausalGQAAttention

### SAME

- Q projection：`d_model -> Hq*D`；
- K/V projection：`d_model -> Hkv*D`；
- backend output `[B,T,Hq,D]` 合并后经过 `o_proj`；
- `main_lse` 与 backend aux 添加 `layer_{id}.` 前缀。

### EQUIVALENT

- candidate 为 projection、reshape、o_proj 使用更多具名中间量；seed 压成较少行；
- 对已验证合法的输入，二者 projection/head restore 数学一致。

### API

```text
seed:
cfg.attention_backend
-> build_attention_backend(...)
-> backend object
-> self.backend(q,k,v,...)

candidate:
import dense_gqa_candidate
-> dense_gqa_candidate(q,k,v,...)
```

seed 保留执行实现可替换性；candidate 当前硬绑定 learner dense function。

### 精确 name 边界

```text
ModelConfig.attention_backend
  当前真正提供选择字符串，例如 "dense_sdpa"。

build_attention_backend(name) 的 name
  factory 的局部参数，接收上述字符串。

DenseSDPABackend.name
  class attribute；当前仓库没有调用者读取它。
```

不得声称 `DenseSDPABackend.name` 参与当前 factory 分派。

## 4. Backend factory / Protocol / DenseSDPABackend

### API

- `registry.py` 当前是只有 `dense_sdpa` 分支的 factory；
- `AttentionBackend` 是结构 Protocol：规定 `name` 和 `__call__` signature；
- `DenseSDPABackend` 未继承 `nn.Module`，也不持有 Parameter；
- `DenseSDPABackend.__call__` 使 backend object 可以写成 `backend(...)`；
- seed 的 `causal` 为必填 keyword；candidate 默认 `True`；
- seed 在 backend trust boundary 校验 rank、batch/sequence/KV-head 与 Q/K head dim；
  candidate 当前假设调用者提供合法 Tensor。

### LOGIC — GQA mapping

```text
seed:
K/V [B,T,Hkv,D]
-> repeat_interleave(G, dim=H)
-> [B,T,Hq,D]
-> transpose [B,Hq,T,D]
-> SDPA

candidate:
Q [B,T,Hq,D]
-> reshape [B,T,Hkv,G,D]
K/V 保持 Hkv，并增加 singleton G axis
-> broadcast matmul
```

两者实现相同的连续 head mapping：`hq -> hq // G`。

### LOGIC — LSE / shape support

- seed output 由 SDPA 计算；请求 LSE 时另外以 `.float()` 重算 score；
- candidate output 与 LSE 共享显式 score，LSE dtype 当前跟随输入；
- 已有 float32 差分不能证明 float16/bfloat16 的 LSE dtype/numerics 等价；
- seed 对 causal LSE 的 `Tq != Tk` 明确抛出 `NotImplementedError`；
- candidate causal mask 使用 Q sequence length 构造方阵，实际同样假设 self-attention，
  但缺少清晰的 rectangular contract error。

### EXECUTION

- seed 的 `repeat_interleave` 显式 materialize 重复 K/V；
- candidate 没有显式扩展 K/V，但会产生完整 score/prob 中间量并调用多个 PyTorch op；
- SDPA 可能选择 fused implementation；candidate 的 Python 表达不等于 production
  group-reuse kernel；
- 当前不从源码推断速度，不做 benchmark 或 kernel 设计。

## 5. FeedForward

### SAME / EQUIVALENT

```text
Linear(d_model,d_ff)
-> GELU
-> Linear(d_ff,d_model)
-> Dropout
```

seed 用 `nn.Sequential` 自动串联；candidate 显式写中间量。数学、参数数目和
train/eval Dropout behavior 已对齐。

### STATE

```text
seed:      blocks.0.ffn.net.0 / blocks.0.ffn.net.2
candidate: blocks.0.ffn.up_proj / blocks.0.ffn.down_proj
```

同一小配置下两版参数总数均为 `8992`，但 FFN state-dict key 不同。当前只理解
module tree 如何形成 key；checkpoint migration 与 exact resume deferred。

## 6. 已观察到的差分证据边界

同权重、小型 float32 配置已观察到：

```text
TinyLM logits 最大绝对差：约 1.9e-6
loss 差：0
代表性参数梯度最大绝对差：约 1e-7
aux keys：一致
同 RNG seed、非零 dropout 的 train forward：约 1.9e-6
```

这些证据支持：当前 float32 self-attention 路径、loss、aux、gradient 和 Dropout
语义一致。

这些证据不支持：

- float16/bfloat16 LSE dtype/numerics 等价；
- rectangular causal attention 合同等价；
- checkpoint key compatibility；
- GPU 性能、memory traffic 或 kernel efficiency；
- C03 sparse integration 已准备完成。

## Deferred

- C03 routing / MSA backend API；
- KL 与 gradient ownership；
- checkpoint schema、migration、resume 与 RNG；
- Triton/CUDA 与 production execution；
- 正式 promotion 的 source patch。
