# P2-C03 收尾：One-layer MSA、成熟代码结构与 Production 映射

## 1. 当前状态

P2-C03 已完成，Phase 2 forward half 已关闭：

```text
X
-> Index
-> Selection
-> frozen Phase 1 Main
-> O/LSE
```

Learner-owned 实现：

```text
src/msa_lab/model/msa_attention.py
```

Codex-assisted debug evidence：

```text
learning_debug/phase2/test_p2_c03_debug_cases.py
```

本章证明的是单层 forward 的语义与集成，不是 learned routing 已经能够训练，也不是
production sparse kernel 已经完成。P2-C04 仅处于 prepared/not-active 状态。

## 2. C03 到底解决了什么问题

P2-C01 已经回答：

```text
Qidx/Kidx
-> causal token score
-> BlockMax
-> Midx
```

P2-C02 已经回答：

```text
Midx
-> Top-k + current-local
-> canonical block_ids / valid_count
```

Phase 1 已经回答：

```text
给定合法 block_ids
-> exact causal support
-> gathered sparse GQA
-> O/LSE
```

C03 没有重新发明这些局部算法。它回答的是一个模块级问题：

> 三个已经单独正确的组件，能否在一层 attention 中以正确的参数、Tensor、控制流和
> 返回合同连接起来？

因此 C03 的主要困难是 integration/ownership，而不是新的 attention 数学。

## 3. 我们实际经历的设计过程

### 3.1 从局部函数切换到模块视角

开始时最不适应的地方，是以前常写：

```text
一个输入
-> 一个局部函数
-> 一个输出
```

而 C03 必须同时回答：

```text
谁长期持有 Parameter？
谁只是在一次 forward 中产生临时 Tensor？
哪个结果交给哪个下游消费者？
哪条控制路径用于真实计算，哪条用于隔离故障？
```

这就是从“实现一个算子”升维到“设计一个模块”。模块设计的起点不应是先列代码行，
而应是：

```text
public input
-> semantic invariants
-> parameter/tensor ownership
-> semantic intermediates
-> public output
-> downstream consumer
-> correctness evidence
```

### 3.2 Foundation 插曲为什么有必要

为了不把 `TransformerBlock`、`nn.Module`、projection、backend 和 aux 当成黑盒，我们
暂停 C03，亲手重建并阅读了：

```text
dense GQA backend
-> CausalGQAAttention
-> TransformerBlock
-> TinyCausalLM
```

回到 C03 后，下面这些不再是陌生外壳：

- `nn.Module` 持有并注册 projection Parameter；
- `forward` 表达一次数据流，而 `__call__` 由 PyTorch module 机制代理到 `forward`；
- Q/K/V projection 先产生 flat feature，再 reshape 为 head axes；
- backend/Reference 返回 O/LSE，`o_proj` 把多头结果混回 residual width；
- aux 是非主输出的信息通道，不应改变 `attn_out`。

### 3.3 先确定一层 attention 的公开合同

输入和输出保持 TransformerBlock 可消费的布局：

```text
x_attn  [B,N,d_model]
-> CausalMSAAttention
-> attn_out [B,N,d_model]
-> residual add
```

内部 head axes 不泄漏给 Block：

```text
Q    [B,N,Hq,D]
K/V  [B,N,Hkv,D]
```

这使 MSA 可以改变 attention 内部，而不迫使 residual/FFN/TinyLM 理解稀疏细节。

### 3.4 确定参数 ownership

Main 参数属于 attention layer：

```text
q_proj / k_proj / v_proj / o_proj
```

Index 参数也属于同一 attention layer：

```text
q_idx_proj: d_model -> Hkv * didx
k_idx_proj: d_model -> didx
```

这里的 head ownership 是：

```text
Qidx [B,N,Hkv,didx]
-> 每个 KV group 有自己的 Query router

Kidx [B,N,1,didx]
-> 一份 Index Key 表示在 Hkv router 间广播
```

Kidx 的 singleton head 不表示 Main K/V 只有一个 head；它只描述 Index Branch 的共享
方式。

### 3.5 在 `x_attn` 处分出 Main 与 Index

最终前向图：

```text
x_attn
├-> q_proj/k_proj/v_proj ------------------------------┐
│                                                      │
└-> detach -> q_idx_proj/k_idx_proj                    │
             -> causal_index_blockmax                  │
             -> select_topk_blocks                     │
             -> block_ids / valid_count ---------------┤
                                                        v
                                             gathered_sparse_gqa
                                                        │
                                                   O / LSE
                                                        │
                                                  flatten + Wo
```

`detach` 在 C03 中先作为 intended ownership boundary 接入；它对真实梯度的效果要在
C04 用 gradient probe 证明，而不是只凭代码阅读宣布成立。

### 3.6 为什么要设计 fixed-selection control

真实路径是：

```text
Index -> Selection -> block_ids -> Main
```

如果最终输出错误，只看 `attn_out` 无法判断是谁错了。fixed control 允许：

```text
手工合法 block_ids -> Main
```

于是故障可以分层：

```text
fixed 也错
-> Main/integration 问题

fixed 对、real 错
-> Index/Selection 问题
```

fixed control 不是第二套长期算法，而是 Selection -> Main 边界上的最小控制注入。

### 3.7 为什么两个分支在 `block_ids` 汇合

两种选择 producer：

```text
real producer  = C01 + C02
fixed producer = 调用者指定 metadata
```

它们产生同一个公共合同：

```text
block_ids [B,N,Hkv,k]
```

Main 不需要知道选择来自 router、hand fixture 还是未来 GPU Top-k kernel。这是本章最
重要的工程边界，也是后续替换实现而不改变语义的基础。

### 3.8 aux 的最终范围

当前稳定输出：

```text
两种模式：main_lse、effective block_ids、valid_count
real only：midx
```

开发时可以临时加入 Qidx/Kidx 来定位问题，但稳定接口不默认返回每个中间 Tensor。
原因不是后续量能数学恢复前面量，而是没有消费者的 Tensor 会扩大接口并延长
Tensor/autograd graph 生命周期。

## 4. Shape 与消费者账本

| Tensor | Shape | 产生者 | 消费者 |
|---|---|---|---|
| `x_attn` | `[B,N,d_model]` | `ln1(x)` | Main/Index projections |
| `q` | `[B,N,Hq,D]` | `q_proj` | sparse Main |
| `k/v` | `[B,N,Hkv,D]` | `k_proj/v_proj` | sparse Main |
| `q_idx` | `[B,N,Hkv,didx]` | detached `q_idx_proj` | C01 BlockMax |
| `k_idx` | `[B,N,1,didx]` | detached `k_idx_proj` | C01，沿 Hkv broadcast |
| `midx` | `[B,N,Hkv,Nb]` | C01 | C02 / diagnostics |
| `block_ids` | `[B,N,Hkv,k]` | C02 或 fixed control | support/Main |
| `valid_count` | `[B,N,Hkv]` | C02 或 fixed metadata | diagnostics/future state |
| Main `O` | `[B,N,Hq,D]` | gathered Main | flatten |
| Main `LSE` | `[B,N,Hq]` | gathered Main | aux / future teacher reconstruction |
| `attn_out` | `[B,N,d_model]` | `o_proj` | residual add |

轴的意义比字母本身更重要：

```text
Hq  = Main query-head ownership
Hkv = Main KV sharing group，同时也是 Index Query-router ownership
1   = shared Index K head
Nb  = 全部 KV blocks 的评分空间
k   = Selection 后的稀疏 block budget
```

## 5. 当前代码与“更成熟的高级代码”有什么不同

### 5.1 先说相同点

当前实现和 seed 的成熟 dense shell 在核心模型结构上同构：

```text
nn.Module owns projections
-> project x
-> split head axes
-> execute attention
-> flatten heads
-> o_proj
-> return attn_out + aux
```

“高级”不是把这条数学链换掉，而是让可替换实现、配置、状态和消费者之间的边界更
稳定。

### 5.2 当前 C03 为什么直接调用三个 Reference

当前代码显式调用：

```text
causal_index_blockmax
select_topk_blocks
gathered_sparse_gqa
```

这是正确的 transparent Reference 写法，因为每个语义边界都可见、可单测、可定位。
它适合学习和 correctness Oracle。

### 5.3 成熟 runtime 可能如何分层

下面是结构示意，不是当前要实现的答案：

```text
ModelConfig / MSAConfig
-> 全局验证 d_model/Hq/Hkv/didx/block_size/k/backend mode

TransformerBlock
-> 只依赖统一 attention module contract

CausalMSAAttention orchestrator
-> 持有 Main/Index Parameters
-> 在 x_attn 处分支
-> 调用 routing backend 与 Main backend
-> 组装稳定 output/state

Routing backend
-> Reference implementation
   或未来 GPU Index + Top-k implementation

Main backend
-> dense control
   或 gathered Reference
   或未来 sparse GPU implementation

Typed internal output/state
-> O/LSE + selection metadata + training-needed state

Public aux/metrics adapter
-> 只暴露外层消费者真正需要的字段
```

这会形成类似 seed 的替换链：

```text
cfg.backend name
-> factory
-> callable backend object
-> common output contract
```

但 MSA 不宜简单塞进当前只接收 Q/K/V 的 dense backend，因为 routing 还需要
`x_attn -> Qidx/Kidx` 和 selection orchestration。更成熟的设计要先决定：

- projection/orchestration 仍由 model module 持有；
- backend 只接收投影后的 Tensor 与 metadata；
- 或建立更高一级的 MSA execution interface。

无论选择哪一种，都必须保持 TransformerBlock 不感知内部稀疏细节。

### 5.4 当前显式参数与 config 封装

当前 constructor 使用：

```text
cfg + index_dim + block_size + top_k
```

它非常适合学习，因为新增 MSA 参数一眼可见。成熟 runtime 通常会将这些字段纳入可
验证、可序列化的 config，使多层模型、checkpoint 和 resume 共享同一份语义。

但这要等真实消费者出现：C03 不应为了外观高级而提前引入 C05 的训练 mode/state。

### 5.5 普通 dict aux 与 typed state

当前 `dict[str, Tensor]` 适合轻量诊断和跨层聚合。随着 C04/C05 出现，内部可能需要
更明确的 typed state 来区分：

```text
forward public output
training-required saved state
optional diagnostics
logging metrics
```

成熟设计通常在内部使用结构化 output/state，再在模型边界转成稳定 aux/metrics；但
只有消费者明确后才值得增加该抽象。

## 6. 从当前 Reference 到 Production MSA

### 6.1 数学语义不变

production 仍必须保持：

```text
Index score
-> causal BlockMax
-> Top-k + local
-> exact selected-token Main attention
-> O/LSE
```

优化不能改变 selection/support/Main 三者的语义边界。

### 6.2 当前 Reference 的执行方式

当前路径偏向 Q-outer、语义透明：

```text
每个 [batch, query, Hkv]
-> 读取 block_ids row
-> 展开为 selected token indices
-> gather K/V
-> 小矩阵 QK / softmax / PV
```

优点：

- 每个 row 对应数学定义；
- 可观察 effective support；
- 易与 masked-dense Oracle 差分。

代价：

- Python row loops；
- dynamic indexing 和大量小 Tensor；
- host control、launch 与潜在同步；
- K/V reuse 和 GPU occupancy 很差。

所以 Reference FLOPs 少，不代表 Reference latency 低。

### 6.3 Production forward 的典型分层

```text
Model/orchestrator
-> project Main Q/K/V and Index Q/K

GPU Index kernel
-> device-side score / causal BlockMax

GPU selection kernel
-> Top-k + local + canonical q2k block IDs

Metadata planning
-> q2k selection
-> reverse k2q/CSR metadata
-> device-side work schedule

Sparse Main kernel
-> tile selected Q/K/V
-> reuse K/V across grouped queries/heads
-> online softmax
-> write O/LSE

Integration
-> o_proj / residual
```

关键变化不是公式，而是 computation ownership 和 work scheduling。

### 6.4 为什么会从 q2k 变成 k2q

当前 `block_ids [B,N,Hkv,k]` 是 Q-outer 表示：

```text
给定 query，问它选了哪些 KV blocks？
```

它最适合表达算法和做正确性验证。但 GPU Main 可能更希望：

```text
给定一个 KV block，哪些 queries 需要它？
```

即 K-outer/reverse metadata。这样可以把共享同一 K/V tile 的 query 工作聚在一起，
减少重复加载并形成更规则的 work units。

当前官方 CuTe-DSL 推荐接口就是：

```text
q2k_indices [Hkv,total_q,topK]
-> build_k2q_csr(..., return_schedule=True)
-> k2q_row_ptr / k2q_q_indices / schedule
-> sparse_atten_func
```

这不是另一种 selection 语义，而是同一稀疏关系的执行布局转换。

### 6.5 schedule 为什么是单独对象

不同 KV block 被选中的 query 数量不同，工作量天然不均衡。production planner 会把
长 row 切分、组合 work，并预先生成 kernel 可消费的 schedule。

因此 schedule 解决的是：

```text
哪些工作存在
-> 怎样分给 GPU work units
```

而不是：

```text
哪些 block 在数学上可见
```

官方当前接口把 schedule 作为 CSR builder-owned opaque object，避免调用者手工拼装
内部调度字段。

### 6.6 为什么需要 online softmax 与 O/LSE combine

一个 query 的 selected blocks 可能被多个 tile/work unit 分段处理。每段都能得到局部：

```text
partial max
partial normalization sum
partial output accumulator
```

production kernel 使用 online softmax 保持数值稳定，并在需要时组合 partial O/LSE，
而不是物化完整 score/probability matrix。

这与当前 Reference 返回 LSE 的语义是一致的：LSE 不只是诊断量，也是跨 tile 归一化、
后续重构概率与 backward 的关键状态。

### 6.7 Production 还必须处理的现实问题

- FP16/BF16/FP8/FP4 的存储与累加精度；
- varlen、paged KV、tail page；
- head grouping 与 K/V tile reuse；
- metadata 全程 device-resident，避免 DtoH/sync；
- launch 数量、workspace 与 JIT/compile cache；
- unsupported shape/hardware fallback；
- backward 的 reverse metadata、worklists、冲突累加和负载均衡。

这些属于 P3/P4，而不是重新打开 C03 Reference。

### 6.8 官方公开实现的边界

2026-09-13 核对：

- 官方仓库：`MiniMax-AI/MSA`；
- 当前 `main`：`80434d7f67877c6570ca19cac444b84bc9855dac`；
- seed 设计采用的固定快照：`e2ebe7656649f619af0ad1d457b534283034655e`；
- 当前公开包主要面向 NVIDIA SM100 production inference kernels；
- 公开栈包含 csrc JIT dense/Top-k 与 CuTe-DSL sparse/paged/quantized forward；
- 当前公开 sparse support 对 `D`、dtype、`qhead_per_kv`、Top-k 和 block size 有硬件特化
  限制。

本地 RTX A4000/SM86 无法把官方 SM100 实现作为可运行 gate。当前只借用它验证一般
production 原则和公开 metadata/API 映射，不声称已经复现其性能。

一手资料：

- <https://github.com/MiniMax-AI/MSA>
- <https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/README.md>

## 7. Learner Reference、成熟 shell、Production kernel 对照

| 层 | 当前表示 | 主要目标 | 未来替换时必须保持 |
|---|---|---|---|
| Learner C03 | 显式函数 + Q-outer `block_ids` + Python gathered Main | 语义透明、可定位 | selection/support/O/LSE |
| 成熟 model shell | config、factory、common output、module registration | 可组合、可恢复、调用者稳定 | public model/attention contract |
| Production Index | fused/device-side BlockMax + Top-k | 减少物化、launch、host control | Midx/selection 语义 |
| Production metadata | q2k -> reverse CSR + schedule | K/V reuse、负载均衡 | 同一稀疏关系 |
| Production Main | tiled group-reuse + online softmax | 带宽、occupancy、数值稳定 | exact selected-token O/LSE |
| Production backward | reverse worklists + accumulation/combine | 正确梯度与可扩展调度 | frozen backward Oracle 语义 |

## 8. C03 evidence 为什么这样设计

### 8.1 fixed-selection smoke

隔离：

```text
Selection -> Main -> O/LSE -> Wo
```

它不证明 Index/Selection 正确。

### 8.2 real routing smoke

证明 C01/C02/Main 的 shape 与 public contracts 已接通，但仅“能运行”不能证明每个边界
语义正确。

### 8.3 real-to-fixed replay

```text
real routing -> block_ids -> output_real
same block_ids as fixed control -> output_fixed
```

观察到 output/LSE/valid_count exact equal，证明两个 producer 在 `block_ids` 处真正汇合。

### 8.4 all-visible sparse-to-dense

令 `top_k = Nb`，选择全部 causal-visible blocks：

```text
sparse attn_out ≈ dense attn_out
sparse main_lse ≈ dense lse
```

观察误差：

```text
output max abs diff = 4.47e-8
LSE max abs diff    = 2.38e-7
```

这证明 Main 在完整 causal support 下退化为 dense causal GQA。

### 8.5 回归与 evidence boundary

```text
C03 hand cases:             2/2 passed
P2-C01/C02 regression:     41/41 passed
Phase 1 frozen regression: 63/63 passed
stable baseline:           14/14 passed
compileall/diff/frozen audit: passed
```

这些证据不能证明：

- Index 得到了正确的学习信号；
- routing 会在任务上学好；
- checkpoint/resume 精确；
- transparent Reference 在 GPU 上快；
- 官方 SM100 kernel 已在 A4000 上复现。

## 9. 复杂度收口

算法账本：

```text
Index ~ Hkv * didx * N^2
Main  ~ 4 * Hq * D * N * k * Bk
```

固定其他参数，`N` 增长时：

```text
Index -> quadratic
Main  -> linear（当 k、Bk 固定）
```

已核算的教学例子：

| N | Index | Main | Index/Main |
|---:|---:|---:|---:|
| 16 | 2,048 | 4,096 | 0.5 |
| 128 | 131,072 | 32,768 | 4.0 |

这说明稀疏 Main 并不会自动消除全部长序列瓶颈；Index 设计也必须进入 production
优化。但 FLOPs 账本没有包含 Top-k、metadata、memory movement、launch、occupancy 或
同步，因此不能替代 GPU benchmark。

## 10. C03 可迁移的设计方法

以后遇到多个正确函数需要组合时，先做：

1. 从外层调用者定义 public input/output；
2. 区分 Parameter、forward Tensor、metadata 和 diagnostic state；
3. 为每个中间量写出唯一消费者；
4. 找到组件汇合的公共合同，而不是直接耦合实现；
5. 在关键边界设置 control injection；
6. 用 property/differential test 隔离每段；
7. 最后再讨论 config、factory、typed state 和 production scheduling。

这套方法不仅适用于 attention，也适用于 compiler passes、data pipeline、distributed
training 和 storage engine。

## 11. C04 准备：forward 已闭合，但 router 还不会学习

### 11.1 C03 留下的唯一核心缺口

当前 forward 中：

```text
Midx
-> Top-k / discrete block_ids
-> Main output
-> LM loss
```

离散 `block_ids` 不是连续可导映射。因此 C03 只证明 router 能控制 forward，不能证明
LM loss 能直接教会 Index 怎样排序。

### 11.2 C04 的第一张问题图

```text
Main attention behavior
-> teacher distribution
-> detach

Index token logits
-> student distribution

teacher vs student
-> routing objective
-> Index Q/K Parameters
```

C04 将回答：

> 如何给不可导 Top-k 前面的 Index Q/K 提供直接监督，同时不让 auxiliary loss 更新
> 错误的参数系统？

### 11.3 C04 中保持不变的内容

- C01 `q_idx/k_idx -> Midx` 合同不重写；
- C02 selection 合同不重写；
- C03 one-layer forward 与 fixed control 不重写；
- Phase 1 support/Main/O/LSE 继续作为 frozen Oracle；
- production kernel、warmup/resume、continuous training 继续不进入当前第一步。

### 11.4 C04 开始时共同推导的四个问题

1. Teacher 到底从 Main 的哪个量构造，在哪个 support 上归一化？
2. Hq 个 Main probabilities 怎样变成 Hkv 个 group teacher？
3. Student 的 Index logits 怎样与 teacher 使用完全相同的 token/support axis？
4. 哪些路径必须 detach，哪些 Parameter 应该从 routing loss 得到梯度？

在回答这四个问题前，不创建 KL helper，不决定 aux 新字段，也不写训练循环。

### 11.5 C04 激活后的学习顺序

```text
为什么 LM path 不足以训练 router
-> teacher/student 输入输出与 shape
-> 一个 hand-computable probability fixture
-> learner 实现 teacher/student
-> KL direction/reduction/lambda
-> selected/full-support forms
-> detach boundary
-> gradient ownership probes
```

P2-C04 当前只是 prepared。下一次由 learner 明确确认开始后，先做顶层 teacher/student
设计，不从完整 KL 公式或代码实现开始。
