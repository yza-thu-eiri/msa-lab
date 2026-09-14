# P2-C04 Progress

## Current status

```text
chapter: P2-C04
stage: architecture-to-code design
implementation: not started
runtime edits: none
```

## 2026-09-14 — C04 preparation

### Completed

- 网页端完成 C04 核心理论：teacher/student、same support、GQA probability aggregation、forward KL、reduction、lambda、两个 detach、selected-support blind spot。
- C03 forward half 已关闭，C04 不重做 C01/C02/C03 semantics。
- 建立 architecture-to-code 教学规则：system goal -> architecture -> data/state flow -> interface -> semantic decomposition -> implementation -> integration -> evidence。
- 对清理前/清理后文档体系做 C04 冷启动 A/B 模拟；确认清理后控制面信息完整且冲突更少。
- 初步检查当前 `msa_attention.py`、C01 token-score path、support adapter、Phase-1 gathered Main。
- 发现 fixed support path 当前绕过 Index q/k computation。
- 发现 C01/Main 都在内部拥有 C04 需要的 logits，但未作为 public output 暴露。
- 确认 `block_ids_to_group_mask` 可作为现成 effective-support 语义适配器。

### Observed evidence

本阶段只有 source/design inspection，没有修改 learner-owned Python，也没有运行新的 C04 tests。不得把上述设计判断表述为已通过运行时 evidence。

### Current next action

与 learner 正式进入 Design Checkpoint A/B：

```text
system placement
-> tensor producer / consumer / lifetime / autograd ledger
-> support producer vs student scorer separation
```

第一轮不实现完整 KL path。

## Errors / blockers

当前无 C04 runtime blocker。

仓库文档维护期间发现旧 control docs 仍可能通过全仓搜索暴露 stale 状态；这属于文档控制面问题，不改变 C04 数学或源码合同。
