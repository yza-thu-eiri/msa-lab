# P2-C04 Progress

## Current status

```text
chapter: P2-C04
stage: complete and frozen
implementation: standalone routing KL, one-layer integration, and evidence complete
runtime edits: C04 Reference + minimum one-layer integration
```

## 2026-09-16 — C04 closed and C05 prepared

### Completed

- learner 完成数据流、gather、KL reduction 与 gradient ownership 复盘，并明确要求关闭
  C04、提交并推送。
- 将 C04 透明实现定位为 correctness Oracle，记录 dense support/sort、selected-K
  materialization、重复 QK/softmax、autograd graph 与 mixed-precision 等性能债。
- 冻结 C04 task card 与 chapter-local planning workspace。
- `CURRENT_STATE.md` 更新为 C04 complete；C05 prepared/not-active。
- learner 将先在 GPT 上学习 C05 基础；当前没有提前建立 C05 implementation planning。

### Final evidence boundary

提交前重新运行：standalone + integration focused suite `9 passed`，full repository suite
`23 passed`。C04 证明 routing-KL 数学、one-layer control/data flow 与 gradient
ownership，不证明 production efficiency，也不覆盖 C05 training state。

## 2026-09-15 — Standalone routing KL core completed

### Completed

- learner 完成 support 到 padded token IDs、Main/Index selected K gather、Main/Index
  logits，以及同 support 上的 teacher/student distribution。
- Codex 按 learner 明确授权完成 F：稳定的 forward KL、padding token 零贡献、
  token-axis 求和、valid-row mean，以及全空 batch 的可导 scalar zero。
- D/E 已按职责分开：D 只产生 logits；E 负责 mask、空-row softmax 安全处理、
  probability aggregation 和 teacher detach。

### Observed evidence

- 手算 fixture：`P=[0.75,0.25]`、`Q=[0.5,0.5]`，实现得到
  `0.1308121383`，与手算 `0.1308120359` 在 `1e-6` 内一致。
- `D != didx` 且同时包含 valid/padded/empty rows 时 loss 与 Index gradients 有限。
- 全空 batch 返回有限、可导的 scalar `0.0`。
- gradient probe：Main q/k gradients 为 `None`；非退化 fixture 中 q_idx/k_idx
  gradients 均非零。
- `py_compile` 与 `git diff --check` 通过。

### Focused acceptance completed

- 新增 `tests/test_routing_kl.py`，覆盖手算 forward-KL、GQA probability mean、
  support/gather 与 padding 不变量、空 row 和 gradient ownership。
- focused result：`4 passed`。
- full regression result：`18 passed`。

### Current next action

完成 learner closeout 复盘；经 learner 明确确认后冻结 C04 planning，并更新
`CURRENT_STATE.md` 激活 C05。

## 2026-09-15 — One-layer integration and final evidence

### Completed

- `CausalMSAAttention.forward` 新增显式 `compute_routing_kl` 控制；Index Q/K 的
  producer 条件变为“动态 selection 或 routing supervision”。
- fixed support 只跳过 C01/C02 selection；需要 KL 时仍计算 q_idx/k_idx。
- 最终 `block_ids` 通过既有 `block_ids_to_group_mask` 转成 token support，再调用
  standalone `routing_kl_gqa`。
- routing KL 作为训练量进入 aux，不受诊断开关 `return_aux` 控制。

### Observed evidence

- C03 dynamic/fixed replay 与 dense parity：`2 passed`。
- standalone + integration focused suite：`9 passed`。
- full repository suite：`23 passed`。
- fixed support + routing-only backward：shared input 与 Main q/k 无梯度，Index
  q/k projection gradients 非零。
- dynamic selection 与相同 fixed block IDs replay：Main output 与 routing KL 一致。
- lambda-zero control：Main 路径梯度保留，Index q/k gradients 精确为零。
- controlled fault A：仅在测试中移除 teacher detach，Main q/k 立即获得梯度。
- controlled fault B：仅在测试中绕过 `x_attn.detach()`，shared input 立即获得梯度。

### Evidence boundary

以上证明 standalone 数学、one-layer control/data flow 与 gradient ownership；尚未进入
C05 的 warmup/sparse switch、resume state 或完整训练调度。

## 2026-09-14 — Standalone Reference scaffold started

### Completed

- learner 确认初步 architecture/interface 已足够，进入边实现边细化。
- 确认 C04 接收 token-level bool support，并最小 recompute Main teacher / Index student。
- 新建 `src/msa_lab/reference/routing_kl.py` 最小骨架；只固定输入、输出、梯度合同和
  五个 semantic regions，核心 Tensor 计算仍由 learner 完成。
- 未修改 C01/C02/C03 或 frozen Phase-1 Reference。

### Current next action

learner 从 P2-C04-A 开始完成 Main Q 的 GQA grouping，然后沿一个
`[b,query,hkv]` row 实现 teacher/student/KL。

### Evidence boundary

当前只验证 scaffold 可被 Python 编译/导入；尚未实现 routing KL，因此不能声称任何
数值、reduction 或 gradient ownership evidence 已通过。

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

当前无 C04 runtime blocker。提交前 staged diff 首次检查发现 `routing_kl.py` 一处注释
尾随空格；已删除并重新通过 `git diff --check`，不影响代码逻辑或测试结果。

仓库文档维护期间发现旧 control docs 仍可能通过全仓搜索暴露 stale 状态；这属于文档控制面问题，不改变 C04 数学或源码合同。
