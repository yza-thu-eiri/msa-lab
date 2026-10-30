# Foundation Dense Core 源码阅读指南

## 当前位置与目的

Foundation Interlude 已完成，P2-C03 prepared 但尚未激活。learner 已经从数学与
Tensor 层面重建 dense GQA、attention module、TransformerBlock 和 TinyCausalLM 的
candidate；本指南记录如何把 seed 从“看得见但不理解的高级代码”变成可逐层解释的
工程结构。它不是 active-source replacement checklist。

本轮没有修改 active runtime、设计 C03 或展开 training state、checkpoint/resume 与
production kernel。

## 完整调用链

```text
training / generation 的少量调用行
-> ModelConfig
-> TinyCausalLM
-> TransformerBlock
-> CausalGQAAttention
-> build_attention_backend
-> DenseSDPABackend.__call__
-> AttentionOutput
-> o_proj / attention residual
-> FeedForward / FFN residual
-> final_norm / tied lm_head
-> LMOutput(logits, loss, aux)
```

## 源码对照面

| 课程组件 | seed symbol | learner candidate |
|---|---|---|
| Tiny LM / output | `src/msa_lab/model/tiny_lm.py::LMOutput,TinyCausalLM` | `learning_scratch/foundation_f3_tiny_lm_candidate.py::LMOutputCandidate,TinyCausalLMCandidate` |
| Transformer block | `src/msa_lab/model/tiny_lm.py::TransformerBlock` | `learning_scratch/foundation_f3_feedforward_candidate.py::TransformerBlockCandidate` |
| Attention module | `src/msa_lab/model/tiny_lm.py::CausalGQAAttention` | `learning_scratch/foundation_f2_attention_candidate.py::CausalGQAAttentionCandidate` |
| Backend construction | `src/msa_lab/backends/registry.py::build_attention_backend`、`src/msa_lab/backends/base.py::AttentionBackend` | candidate 当前无对应 factory/Protocol |
| Dense backend | `src/msa_lab/backends/dense_sdpa.py::DenseSDPABackend` | `learning_scratch/foundation_f1_dense_gqa_candidate.py::dense_gqa_candidate` |
| FFN | `src/msa_lab/model/tiny_lm.py::FeedForward` | `learning_scratch/foundation_f3_feedforward_candidate.py::FeedForwardCandidate` |

详细差异按类别记录在：

```text
docs/learning/FOUNDATION_DENSE_SOURCE_DIFF_LEDGER.md
```

## 固定讲解方法

每次只完成一个 class；用户可以在任意源码行暂停。讲解严格按以下顺序：

```text
1. 当前 class 的调用者是谁
2. __init__ 接收什么、创建什么、持有什么
3. forward / __call__ 每一段实际执行什么
4. 返回值被谁消费
5. 找到 candidate 的对应源码
6. 差异分类
7. 只展开会影响 API、逻辑、数值、参数注册或 execution 的差异
8. 标明当前处理还是 deferred
9. learner 用自己的话复述本层调用链
```

差异使用统一分类：

```text
SAME
  完全相同，直接跳过。

EQUIVALENT
  写法不同但数学与 public behavior 相同，只解释一次等价关系。

API
  构造、返回类型、模块边界或调用者合同不同，需要展开。

LOGIC
  dtype、shape support、校验、随机性或数值路径不同，需要展开并验证。

STATE
  参数注册、module path、state_dict key 或外部持久状态不同；当前只说明影响。

EXECUTION
  materialization、operator、kernel 数量或 memory behavior 不同；当前只建立意识，
  不提前做生产优化或性能结论。
```

## 课程进度

| 课程 | 状态 | 本轮核心问题 |
|---|---|---|
| 第 1 课：外层约束 + `TinyCausalLM` | complete | 数学相同为何仍不能直接替换 public model？ |
| 第 2 课：`TransformerBlock` | complete | config 下传、子模块注册和 residual 生命周期如何连接？ |
| 第 3 课：`CausalGQAAttention` | complete | 参数拥有者为何通过 backend object 调执行器？ |
| 第 4 课：factory / Protocol / `DenseSDPABackend` | complete | 函数、可调用对象与执行策略分别解决什么？ |
| 第 5 课：`FeedForward` | complete | `Sequential` 压缩了什么，又改变了哪些 state key？ |
| 第 6 课：返回链复盘 | complete | 如何从 backend 输出追到 loss/generation？ |

## 第 1 课 — 外层约束与 TinyCausalLM

### 只读外层约束

只读取以下使用点，不展开其内部领域：

```text
src/msa_lab/training/engine.py::train
  TinyCausalLM(config.model)
  output = model(input_ids, labels)
  output.loss

src/msa_lab/training/generate.py::greedy_generate
  model.cfg.max_seq_len
  model(generated).logits

src/msa_lab/training/checkpoint.py
  model.state_dict()
  model.load_state_dict(...)
```

这些调用只用于锁定当前 model public contract：

```python
TinyCausalLM(cfg: ModelConfig)
TinyCausalLM.forward(...) -> LMOutput
model.cfg.max_seq_len
稳定、可解释的 module/state_dict 路径
```

### TinyCausalLM 阅读边界

逐段读取：

```text
LMOutput
-> __init__: cfg.validate / self.cfg / embeddings / blocks / final norm / tied head
-> forward input contract
-> token + position embedding
-> block loop + aux aggregation
-> final norm + lm_head
-> optional loss
-> LMOutput return
```

这一课跳过 TransformerBlock 内部；先把每个 block 当作：

```text
[B,T,d_model] -> ([B,T,d_model], block_aux)
```

### 第 1 课结束问题

learner 应能解释：

```text
为什么 seed 与 candidate 的 TinyLM 数学结果相同，
但删除 cfg、改变 output type 或改变 module path 后仍不能直接替换？
```

## 后续课程边界

### 第 2 课 — TransformerBlock

聚焦 `ln1 -> attention -> residual -> ln2 -> FFN -> residual`、子模块注册、aux 与
config 下传。已经理解的 pre-norm 数学不重复展开。

### 第 3 课 — CausalGQAAttention

聚焦 projection ownership、backend construction/call、head restore、o_proj 与
layer-prefixed aux。C03 只作为未来消费者出现，不设计 routing API。

### 第 4 课 — Backend

聚焦 factory、Protocol、普通函数、可调用对象，以及两版 GQA execution。讨论
dtype、shape support、materialization 与 operator 边界，不做 Triton 或性能优化。

### 第 5 课 — FeedForward

聚焦显式 forward 与 `nn.Sequential` 的等价性、适用条件和 module path。只建立
state_dict awareness，不展开 checkpoint migration/resume。

### 第 6 课 — 返回链复盘

从 `AttentionOutput` 追到 `LMOutput`，完成参数、shape、调用者、消费者和梯度来源
ledger，并写出 promotion 原则。

## 当前明确不讲

- P2-C03 的 Index/Selection/Main 接入方案或 MSA backend API；
- P2-C04+ 的 KL、detach、routing gradient ownership；
- trainer、optimizer、scheduler 的实现；
- checkpoint payload、resume state machine、RNG 恢复和 key migration；
- Triton/CUDA、tiling、packed scheduling、online softmax；
- 未经测量的 GPU 性能结论。

## 课程收口（2026-09-12）

六课已经完成。完成含义是 learner 能沿真实源码解释 dense core 的算法、Tensor、模块
和调用边界；它不要求把 `learning_scratch/` candidate 迁入 active runtime。当前 dense
seed 继续作为主线路径，candidate 与本指南作为透明学习证据保留。

返回 P2-C03 后不再从 TinyLM 基础重讲，只按真实消费者定点重开：

```text
P2-C03 -> 第 3/4 课：attention/backend boundary、shape 与 aux
P2-C05 -> 第 1/5 课：cfg、module tree、state_dict
P3     -> 第 4 课：SDPA、显式 intermediates、materialization 与 GPU execution
```

除非上述 public contract 实际变化，TinyLM、TransformerBlock 和 FFN 基础保持 closed。

## 完成标准

- 能从 `TinyCausalLM(cfg)` 追到 `DenseSDPABackend.__call__`，再追到 loss/logits；
- 能解释每层参数与 Tensor ownership；
- 能区分 config 字符串、factory 参数与 backend class attribute `name`；
- 能区分普通函数、可调用对象和 `nn.Module.__call__ -> forward`；
- 能指出数学相同但 API、state、dtype 或 execution 不同的位置；
- 能说明当前 FP32 差分没有证明低精度、性能或 checkpoint compatibility；
- 能说明 candidate 是学习证据，并按 C03/C05/P3 的真实消费者定点重开相关部分。
