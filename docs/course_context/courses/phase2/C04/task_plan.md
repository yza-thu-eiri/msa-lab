# P2-C04 Task Plan — Routing KL + Gradient Ownership

## Goal

在不重做 C01/C02/C03 forward 的前提下，完成 routing KL 的架构设计、透明实现、集成与 gradient-ownership evidence，并为 C05 提供可复用的 support-mode loss 语义。

## Current checkpoint

```text
theory: complete enough on webpage
code stage: architecture-to-code design
implementation: not started
```

## Phases

### Phase 1 — System placement and current-code inventory
- [x] 确认 C04 新能力：为 discrete selection 后的 Index Q/K 提供直接 routing supervision。
- [x] 确认 C01/C02/C03 forward 与 Phase-1 Main 默认 closed/frozen。
- [x] 初步定位 Main q/k、Index q/k、block_ids、effective support 的 producer/consumer。
- [ ] 与 learner 正式确认模块位置和 reopen 边界。
- **Status:** in_progress

### Phase 2 — Tensor / state ownership ledger
- [ ] 为 `x_attn`、Main q/k、q_idx/k_idx、block_ids、support、teacher/student logits/prob、row KL 建立 shape / producer / consumer / lifetime / autograd ownership ledger。
- [ ] 区分 support producer 与 Index student scorer。
- [ ] 明确 fixed support control 下仍需计算哪些 Index Tensor。
- **Status:** pending

### Phase 3 — Interface decision
- [ ] 比较 C04 pure Reference/helper、attention internal aux/state、最小 recompute、修改 frozen Reference 暴露中间量等方案。
- [ ] 决定 support 输入边界：`block_ids` vs token-level support。
- [ ] 决定 selected/full-support 如何共享同一 teacher/student/KL 语义。
- [ ] learner 确认接口后再进入函数/file 设计。
- **Status:** pending

### Phase 4 — Semantic decomposition and learner implementation
- [ ] 将 teacher/student/KL 拆成少量有语义的步骤。
- [ ] learner 完成核心实现；Codex 只针对真实 blocker 提供 Tensor/API/集成支撑。
- [ ] standalone hand fixture 验证 teacher/student/KL。
- **Status:** pending

### Phase 5 — Integration and evidence
- [ ] 最小接入 one-layer MSA/training surface。
- [ ] 验证 teacher detach / Index-input detach / Index q-k gradients。
- [ ] controlled fault A/B。
- [ ] lambda-zero control。
- [ ] C01/C02/C03/Phase-1 upstream regression。
- [ ] 记录 selected-support blind spot，不实现 C05 warmup/resume。
- **Status:** pending

### Phase 6 — C04 closeout / C05 handoff
- [ ] learner 能解释完整数据流、接口选择、KL reduction 和 gradient ownership。
- [ ] evidence 达到 C04 task card exit criteria。
- [ ] 冻结本目录 planning workspace。
- [ ] 经 learner 明确确认后再更新 `CURRENT_STATE.md` 激活 C05，并为 C05 新建独立 planning workspace。
- **Status:** pending

## Hard boundaries

- 不为 C04 美化/优化 Phase-1 triple-loop sparse Reference。
- 不提前进入 C05 warmup/switch/resume。
- 不进入 Triton/CUDA、reverse metadata、production scheduling。
- 不在 learner 确认 architecture/data/interface 之前直接给完整实现。

## Durable owners

```text
live state:
  docs/course_context/CURRENT_STATE.md

teaching / architecture-to-code method:
  docs/learning/COACHING_PROTOCOL.md

C04 contract:
  docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md

this chapter working memory:
  docs/course_context/courses/phase2/C04/
```
