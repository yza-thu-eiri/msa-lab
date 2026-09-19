# P2-C06 — Tiny Routing Training + Diagnostics

> 状态：active on `learn/phase2`。本章只证明 learned routing 的训练与诊断闭环；
> 不把 production kernel、真实大规模预训练或数据工程提前塞进本章。

## Chapter question

> 单步 forward/backward 通过后，怎样证明 Router 真的学会保留 Full Main 认为重要的内容，
> 而不是只有训练脚手架、loss 和 mode switch 在运行？

## Confirmed minimal objective

C06 先建立最小、直接、可解释的 routing evidence：

```text
Full Main causal attention probability
-> GQA group 内各 Q head 先独立 softmax
-> 在 probability 空间平均到 Hkv router 粒度
-> token probability 按 block 求和
-> Main block attention mass
```

对每个 `[B, query, Hkv]` row：

```text
Router Coverage
= 实际 sparse block_ids 覆盖的 Full Main attention mass

Oracle Coverage
= 在相同 total-k + current-local 必选约束下，
  Full Main block mass 能达到的最大 coverage

Router Efficiency
= Router Coverage / Oracle Coverage
```

解释边界：

- Full causal probability 已自然把未来 token 置 0；Coverage 是 scalar diagnostic，
  不复制 C02 的 `-inf/-1/valid_count` metadata 流程。
- early query 中真实可见 block 少于等于 k 时没有真实 sparse competition；这些 row 不进入
  Coverage 的最终 mean。只统计 `visible_block_count > k` 的 sparse-active rows。
- Oracle 与 Router 必须遵守完全相同的总预算 `k` 与 current-local 必选规则。
- 理论上 `Router Coverage <= Oracle Coverage`；若违反，优先检查 metric implementation。
- Oracle 高而 Router 低说明 routing learning 有空间；Oracle 本身低则优先检查
  `k / block_size / task`，而不是继续堆训练 step。

Block Recall / teacher-top-k normalized Score Recall 可以在需要解释 block-ID 命中时补充，
但不是起步 blocker。

GQA 语义已经冻结：一个 Hkv Router 服务同组 G 个 Main Q heads，因此每个 Q head 必须先
独立 softmax，再在 probability 空间沿 G 轴取均值，之后才按 block 聚合。Oracle 也只能为
整个 Hkv group 选择一套共享 block_ids，不能给每个 Q head 单独 top-k。

## Data/task contract

C06 主任务保持可诊断 synthetic task，而不是直接用真实自然语言替代。

任务必须同时具备：

- 可学习的稳定规则，而不是纯随机噪声；
- 明确依赖较远历史信息，不能只靠 current/local block 解决；
- 已知 relevant block，便于 task sanity；
- 足够小，可在 A4000 上快速反复跑实验。

现有 `make_increment_batch` 继续保留为 trainer sanity；它的 next-token 规律可由当前 token
解决，因此不能证明 Router 学会远程选择。

synthetic task 第一版采用 associative-recall-style probe，而不是“按 block 造语言”：

```text
普通一维 token sequence
-> 随机较早位置写入 Kx, Vy
-> 靠近序列末尾写入 Q, Kx
-> 目标预测 Vy
```

关键约束：

- key/value/position 每条样本都随机，避免背固定映射或固定位置；
- relevant block 只是 `key_pos // block_size` 的诊断 metadata，不进入模型输入；
- `query_block - key_block >= 2` 作为第一版默认距离约束，防止 local 必选掩盖 Router；
- 第一版可只监督最终 retrieval target，先证明 associative recall 本身能学；
- local LM pattern 只在需要让任务更接近普通 LM 时再加入，不是第一版 blocker。

synthetic task 第一版只追求最小可学性与诊断性。不要提前加入复杂自然语言模式、多重
retrieval、真实 tokenizer 或大 corpus。

真实文本只允许作为 C06 尾部的可选 smoke；如果它要求显著的 tokenizer / packing /
dataset 工程，则整体后移到 C07。

## C06-A — Coverage / Oracle metric contract

目标：

1. 从现有 Main q/k 局部重算 Full causal attention probability；
2. 沿用 C04 的 GQA probability aggregation；
3. 得到 block attention mass；
4. 计算 Router Coverage；
5. 在相同 local+k 约束下计算 Oracle Coverage；
6. 可选记录 Router Efficiency。

FULL 训练阶段可直接做 diagnostic；SPARSE 正常训练不应每 step 额外跑完整 dense Main。
Sparse 阶段默认低频在极小 diagnostic batch 上 `no_grad` 额外跑 Full Main Oracle。

实现方向：Coverage 数学优先放独立 transparent Reference/helper；不要把 attention-specific
数学塞进通用 logging metrics。由于 Main q/k 当前只存在于 MSA attention forward 内部，
后续实现可让 attention 在明确 diagnostic 开关下调用 helper，并只向 aux 暴露少量 scalar，
避免把完整 q/k tensor 提升到 trainer 接口。最终接口以最小 consumer 为准。

## C06-B — Minimal synthetic routing task

先设计最小、明确远程依赖、可计算 relevant block 的任务；验证：

- FULL 模式能学；
- Main attention 形成非平凡 block structure；
- Oracle Coverage 对 `k / block_size` 有区分度；
- 随机/未训练 Router 不应天然接近 Oracle。

若任务过于 trivial，再增加难度；不要第一版就堆复杂 distractor 或真实语料。

## C06-C — One-layer routing training

优先最小 consumer：

- 默认复用现有 `n_layers=2`：Layer 0 保持 Dense GQA，Layer 1 替换为 MSA；
- Dense Layer 0 先让历史 value token 获得局部 key-value 上下文，MSA Layer 1 再承担远程
  block retrieval；“one-layer MSA”不等于“整个模型只有一层 Transformer”；
- 证明 `retrieval loss + lambda_kl * routing_kl` 的 optimizer path；
- 观察 Index parameter delta；
- 观察 routing KL 与 Coverage 轨迹。

不要第一步就把所有 Transformer layer 全部改成 MSA。

## C06-D — FULL warmup -> SPARSE

复用冻结的 C05 mode authority：

```text
global_step < warmup_steps -> FULL
else                       -> SPARSE
```

检查切换前后：

- mode trajectory；
- LM/KL；
- Router Coverage / Oracle Coverage；
- sparse path 是否保持训练可用。

Sparse 阶段 Full Oracle 只低频诊断，不进入每步主路径。

## C06-E — Problem-driven diagnostics / fault / comparison

只在现象需要时增加：

- parameter delta / grad ownership；
- Block Recall / normalized Score Recall；
- local inclusion / support size；
- entropy；
- one controlled fault；
- one controlled comparison，例如 no-warmup 或不同 k/block_size。

诊断顺序优先：

```text
loss 不降
-> optimizer / parameter delta
-> gradient ownership
-> mode / switch
-> Router Coverage / Oracle Coverage
-> Main correctness
-> data learnability
```

## C06-F — Multi-layer promotion

只有 one-layer learning evidence 闭环后，再把 MSA promotion 到更多层，并检查每层最小
routing diagnostic。不要让 multi-layer integration 先于单层机制证据。

## Data roadmap beyond C06

数据工程按真实消费者分阶段增加：

```text
C06:
  synthetic diagnostic task
  + optional tiny real-text smoke

C07（可选 Dense -> MSA CPT）:
  WikiText-103 或同级小型公开语料
  + 成熟现成 tokenizer
  + token stream / packing

Phase 3 / Phase 4:
  冻结并复用已有数据/fixtures
  不同时改变 kernel 与 corpus

Gate 4 后 A4000 真实训练项目:
  FineWeb-Edu / FineWeb-Edu-Dedup 等受控子集
  逐级扩大 token budget

更晚 long-context:
  PG19 / Project Gutenberg 等长文档语料
```

## Explicit non-goals

C06 不做：

- 自训 tokenizer；
- 大规模 dataset cleaning / streaming infrastructure；
- FineWeb 规模预训练；
- Triton/CUDA sparse kernel；
- packed/CSR/worklist production scheduling；
- custom fused backward；
- 为指标方便重写冻结 C01-C05 correctness contracts。

## Exit evidence

Gate P2 前至少需要：

- tiny task 可学习性证据；
- Router Coverage / Oracle Coverage 的可信实现与解释；
- optimizer 真实更新和 Index parameter ownership；
- FULL warmup -> SPARSE 训练轨迹；
- 至少一个 controlled fault；
- 至少一个 controlled comparison；
- one-layer 机制证据闭环，随后再决定 multi-layer promotion；
- 明确 tiny/synthetic 结果不能直接外推为 production performance 或大规模预训练质量。
