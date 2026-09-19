# P2-C06 Task Plan — Tiny Routing Training + Diagnostics

## Goal

用最小可诊断任务证明 Router 真的学会保留 Full Main 认为重要的 attention mass，并完成
FULL warmup -> SPARSE 的真实训练闭环。

## Current checkpoint

```text
chapter: active
current step: C06-A ready for implementation
conceptual/architecture design: frozen enough to execute
implementation: not started
```

## Small steps

- [ ] C06-A：实现/验证 Router Coverage、Oracle Coverage、Router Efficiency。
- [ ] C06-B：实现 associative-recall-style synthetic task（随机 K/V/位置、跨 block、首版只监督 retrieval target），并做 task/oracle sanity。
- [ ] C06-C：默认 Dense Layer0 + MSA Layer1 接入 tiny training，观察 KL、parameter delta、coverage。
- [ ] C06-D：真实 FULL warmup -> SPARSE trajectory + low-frequency dense Oracle。
- [ ] C06-E：按现象增加一个 controlled fault 与一个 controlled comparison。
- [ ] C06-F：one-layer 证据闭环后，再决定 multi-layer promotion。

## Data boundaries

- C06 主任务：synthetic diagnostic。
- `make_increment_batch`：只保留 trainer sanity。
- C06 尾部真实文本：可选 smoke，不成为 blocker。
- WikiText + tokenizer：默认后移 C07。
- FineWeb / A4000 真预训练：Gate 4 后独立项目。
- PG19 / Gutenberg：更晚 long-context experiment。

## Hard boundaries

- 指标先问题驱动，不预建 catalog。
- Coverage metric 不复制 C02 metadata machinery。
- Sparse 正常训练不每 step 重跑 Full Main；Full Oracle 低频诊断。
- 不先改全模型；one-layer consumer 先闭环。
- 不提前进入 Triton/CUDA 或大规模数据工程。

## Durable owners

```text
live state:       docs/course_context/CURRENT_STATE.md
chapter contract: docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md
working memory:   docs/course_context/courses/phase2/C06/
roadmap:          docs/learning/PHASE2_CODE_TASKS.md
```
