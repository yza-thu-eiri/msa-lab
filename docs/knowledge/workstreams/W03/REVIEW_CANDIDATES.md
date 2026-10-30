# W03 · REVIEW_CANDIDATES｜待集成的最小复习卡

> **不是新的章节教材或正式 learner notes。** 正文只保留对 C04/C05 机制的快速恢复，详细示例、测试数值与设计争论应继续从原始 Findings / Progress 读取；是否归入正式 Review，由 W90 对已有资料去重后决定。

## 复习卡 A · 训练 Index 的 KL，究竟教了谁？

```text
selected/full effective token support —— 由上游控制
  ├─ Main Q/K → per-Q-head softmax → GQA mean(prob) → stopgrad teacher P
  └─ Index Q/K (from x_attn.detach) → selected-token softmax → student Q
                         KL(P || Q)
                 token sum → valid-row mean
                           ↓
                     Index q/k 梯度
```

- 概念重点：**support producer 与 student scorer 是两个所有权**；`fixed_block_ids` 不意味着 Index 不再参与 loss。
- 两种 `detach`：teacher `P.detach()` 阻断 Main；Index 输入 `x_attn.detach()` 阻断 shared backbone；不能交换语义。
- `mean(softmax(logits_g)) ≠ softmax(mean(logits_g))`。GQA 的 group aggregation 发生在 probability 空间。
- 一行梯度：`∂KL/∂z_idx = P_idx - P_teacher`。但它**仅监督当前 support 内**相对概率，不能提醒未选择的 block。
- KL 的 row averaging 是先沿 token 求和，再对非空 `[b,q,hkv]` 取平均；非空 token 数不是额外 divisor。

**来源**：[C04 Theory Contract](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md#L73)；[C04 Interface Decisions](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L175)；[C04 Reference](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/routing_kl.py#L213)。

## 复习卡 B · FULL→SPARSE 改变什么，没有改变什么？

```text
TrainerState.global_step (= 已完成 optimizer steps)
  + warmup_steps (resume-compatible training config)
            ↓ main_mode_for_step
       full      |      sparse
          \      |     /
       same attention module
       same Main Q/K/V/O parameters
             ↓
        shared output tail
```

- `global_step < warmup_steps` → FULL，否则 SPARSE；严格边界 `step==warmup` 时首次 SPARSE。**mode 是可推导值，不是第二份持久 state**。
- FULL Main 是 dense causal，FULL KL 用 full causal support 并计算 Index q/k；通常不选 top-k，只有 diagnostics 另行允许 selection。FULL + fixed block IDs 拒绝。
- SPARSE Main 走已有 gathered path，selected support 进入**同一** C04 KL Reference。两种 mode 共用 output `o_proj`。
- C05 的短训练是 test-local one-layer 证明 wiring；当时并未把整个 `TinyCausalLM` 生产训练流程改成完整 MSA。

**来源**：[C05 State Ownership](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L18)；[C05 Truth Table](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L49)；[C05-C Historical Evidence](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L51)。

## 复习卡 C · 初始化、恢复、训练状态分别归谁？

```text
initialize_from: model weights only
resume_from:      model + optimizer + scheduler/scaler + TrainerState
                  + global RNG + data generator + compatible config
                                  ↓
                        derived next mode
```

- 正确的 checkpoint 是一个 step safe point：参数/优化器状态属于已完成的 step，RNG 和 data cursor 则指向**下一个**随机操作。
- 恢复顺序重要：先构造对象并加载权重、optimizer 等 state，然后恢复 RNG/data cursor，避免随机初始化消耗用于继续训练的随机数。
- 历史 C05-D 通过 FULL 内、切换点、SPARSE 内三种 split 的 exact 对照。**只覆盖同一 one-layer 构造合同的安全点**，不包含任意中断点、原子写、分布式一致性。
- `warmup_steps` 是 resume trajectory-semantic 字段；`mode` 不需额外存储。

**来源**：[C05-D State Model](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md#L137)；[C05-D Historical Evidence](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L12)；[Checkpoint Source](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L13)。

## 整合建议（仅候选，不自动更新正式 Review）

三张卡分别提供**梯度所有权 / 执行所有权 / 恢复状态所有权**的可迁移模型。详细 `torch.gather` 推导、padding/empty-row 数值处理、任务中经过的中途设计修正已经在 [C04 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/findings.md#L115)、[C05 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md#L112) 充分保留。

本轮没有可核验的个人延迟回忆或跨周独立作答，因此**不能**写“你现在完全掌握 C04/C05”；只可写“历史 closure 报告了 learner 当时能解释的范围”。正式 Review 的去重范围仍待 W90 全局核对。

## 补充：从历史学习对话中恢复的个人难点（摘要级，待原文核验）

- **C04 / 2026-09-13**：用户曾追问 KL reduction、support 数量对聚合的影响，后来表示理解；这比“整章容易”更精确，适合未来做一次无提示的 row-vs-token reduction 恢复。
- **C04 / 2026-09-13**：检索记录显示用户强调 GQA 要先在每个 head softmax，再平均 probability，以及 `P_idx - P_teacher` 梯度。完整对话未取得，不升级为已通过无提示推导。
- **C05 / 2026-09-16**：warmup 控制权解释出现先“没理解，继续”、随后认为比较容易的转折；这属于**当场理解变化**，非延迟保持证明。
- **历史方案版本**：早期 v1.5 的 C05 课程包提过“checkpoint 保存 mode”；最终冻结 C05 选择 derived mode。请以后以最终 Task/Findings 为准，同时在知识演进记录保留旧设计。

来源边界详见 [HISTORICAL_CONVERSATION_AND_ARCHIVE](HISTORICAL_CONVERSATION_AND_ARCHIVE.md)。这些个人难点都没有对应完整可复核的消息链，因此现阶段只能作为 Review 的**候选条目**。
