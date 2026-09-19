# P2-C05 Task Plan — Warmup / Sparse Switch / Exact Resume

## Goal

在不重写 C01-C04、不改造整个 `TinyCausalLM` 的前提下，建立由
`global_step + warmup_steps` 唯一决定的 FULL/SPARSE 训练语义，并证明跨切换点 exact resume。

## Current checkpoint

```text
chapter: complete and frozen
current step: none
core Python implementation and A/B/C/D evidence: complete
```

## Small steps

- [x] C05-A：mode authority + `warmup_steps` resume compatibility。
- [x] C05-B：同一 attention/参数下的 FULL Main + full-support routing KL。
  - [x] B1：合法 mode/combo、变量 lifetime、FULL/SPARSE `main_result` 与 shared tail。
  - [x] B2：按 consumer 计算 Index Q/K 与 optional dynamic selection/diagnostics。
  - [x] B3：两种 token support 汇合到同一个 C04 `routing_kl_gqa`。
  - [x] B4：FULL parity/KL/gradient/no-selection evidence + SPARSE regression。
- [x] C05-C：短 boundary trajectory，证明只切 execution path。
- [x] C05-D：跨 FULL/switch/SPARSE 的 exact resume evidence。

本 planning workspace 已冻结，保留为 C05 工作轨迹；C06 不复用这里的 planning identity。

## Hard boundaries

- attention 不拥有或递增 training step；mode 不作为第二份 persistent state。
- SPARSE 保持 C01-C04 行为；frozen Phase-1 correctness Oracles 不重写。
- checkpoint schema 和 `TinyCausalLM` 不重新设计。
- 不提前进入 C06 或 production kernel/scheduling。

## Durable owners

```text
live state:       docs/course_context/CURRENT_STATE.md
chapter contract: docs/learning/P2_C05_WARMUP_SWITCH_RESUME_TASK.md
working memory:   docs/course_context/courses/phase2/C05/
```
