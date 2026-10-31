# W01 · V2 新旧 Review 相对比较

> 来源：`V2_DISPATCH.md` 的类型自适应比较协议；仅对**文档能力**进行静态评估，不能证明用户数周后实际的无提示保持。冻结来源 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 类型、现状与选择

- **主类型 C：数学概念与因果心智模型**；辅类型 I：Reference/张量实现。
- 原稿：[REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md)；新稿：[V2_MAIN_REVIEW.md](V2_MAIN_REVIEW.md)。
- **裁决：RESTRUCTURE（保留原稿作快读入口，新稿作为需要恢复 C04/C05 技术机制时的主阅读候选）**。这不是因为新稿页数多，而是它增加了可从状态/形状/具体算例重算的中间步骤。用户表示“没有很大的问题”是初步阅读反馈，不等同于长期恢复测试。
- 与 [P1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md) 及 [Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) 区分：前者保存完整阶段合同/证据，后者保存当时学习卡点；V2 只围绕遗忘后如何重建具体机制，不重写历史档案。

## 至少三个再进入任务：实际可恢复哪些能力

| 再进入任务 | 原稿表现 | V2 提供的路径 | 相对判断 |
|---|---|---|---|
| 两个 Query 共享 K/V，恢复 dK/dV 原 Token 写回 | 卡 3 指出累加原则，缺少矩阵收缩、数值梯度与索引回写全过程 | §2–3 给 `[G,M]` 等 shape ledger、`P.T@dO`、`dS.T@Q`、跨 query `+=` 位置语义和独立教学算例 | **新版更好** |
| M=1，loss 是否消费 LSE 导致哪些 score 梯度 | 卡 4 的 2→3 小反例已经清楚 | §4 保留反例，增补 `grad_lse` 上游与具体 `dS+=P*grad_lse` 的位置 | **新版略好**（旧版快读更省时） |
| FLOPs 降低但 Event 变慢，如何查 Profiler | 卡 5 给粗略“先 Event 再 Profiler/Timeline” | §6 提供目标/测量范围/算子表/时间线/源码回查链，明确不能将 self time 或 trace span 当 E2E latency | **新版更好** |
| 基础 support 与 GQA 迅速确认 | 卡 1–2 直达边界、阅读成本低 | §1、§5 更具体，但对于已掌握的术语与基础未必更高效 | **旧版更好**，保留原稿 |

## F/T/R/X/N 相对静态评分（0–3；不是使用者学习测量）

| 维度 | 旧版 | V2 | 段落依据 |
|---|---:|---:|---|
| F·来源保真 | 3 | 3 | 均保留 fixed selection、LSE、A4000 small FP32 与非 production 限定；见旧卡 3–5、新 §2/§4/§6 |
| T·目标契合 | 2 | 3 | Retrospective 的真实薄弱点在张量归属、LSE 上游和 Profiler 检索；新稿提供完整恢复路径 |
| R·机制可恢复 | 1 | 3 | 旧卡可提醒原则，但不能从头重建 dS、dK 的轴/具体值；新 §2–3 可跟着算 |
| X·变形应用 | 2 | 3 | 新版可处理两个 Query 共享原 Token、插入显式 LSE 梯度等变化情境 |
| N·信息密度/去重 | 3 | 2 | 旧版更短；新版有必要的公式与代码，但若只需概念提醒旧版更省时 |

**总判断**：V2 在技术机制恢复任务上明显更强，旧稿在 30 秒 recall 上仍有独立价值。保留双轨供 W90/用户决定唯一正式入口，不据此声称无提示保持成功。

## 原文边界与缺口

- 真实学习困难主要依赖冻结 [PHASE1_LEARNING_RETROSPECTIVE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) 的历史整理，完整 GPT/Codex 原始对话未全量可查。
- V2 的 `D=1,G=2,M=2` 数值实例是重新构造的教学例题，而非 P1 原测量或用户当场回答；Profiler 部分没有新运行。
- 缺真正的延迟复习测验，`user_acceptance=PENDING`。
