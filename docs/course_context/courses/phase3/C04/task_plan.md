# P3-C04 · Execution Plan

**动态状态唯一真源**：`docs/course_context/CURRENT_STATE.md`；章节范围与 Gate 见 [TASK](TASK.md)。S01/S02 已完成设计学习，S03 fixed-support Sparse Main learner-owned implementation 当前激活。尚无 C04 Kernel、compile、GPU correctness 或性能证据。当前执行入口：[S03_CODEX_HANDOFF.md](S03_CODEX_HANDOFF.md)。


## 当前唯一切入点（2026-11-12）

1. S01 System/Ownership：完成设计 Review；不重开。
2. S02 GPU Dataflow/Fixture：D1–D5 已确认，设计与学习笔记见 C04 findings 与 `docs/learning/phase3/C04_LEARNER_NOTES.md`。
3. S03 Fixed-Support Correctness：当前 active。先由 Codex 按 handoff 准备 Host/Fixture/Oracle/runner 与单 Kernel TODO 骨架；learner 完成 Program ID mapping 和核心计算。未授权前不编译、不运行 GPU。
4. S04 才连接真实 C03 producer；S05 才做编译布局、性能与 Gate。

## 章节实施顺序

| Unit | 前置条件 | 完成本单元的实际产物 | 下一单元的唯一切入点 |
|---|---|---|---|
| S01 System/Ownership | C03 Gate PASS、P2 Oracle 可读 | learner 主导模块图、shape ledger、CTA ownership 决策记录 | 将被选方案转成按 token 的地址、mask、softmax ledger |
| S02 Fixture/Kernel Design | S01 设计确认 | 一个小 fixture（非空、多 Query support 不同、local/causal/padding），Kernel 签名与最小 Host/Raw-run 设计 | 单个 learner-owned Kernel TODO，Codex 准备机械 Host，禁止预填核心算法 |
| S03 Fixed-Support Correctness | S02 接口与 tiny expected 已核对 | 一份 Triton Kernel，最小固定支持集下 O/LSE 对冻结 Oracle 的 raw parity | 加入最少必要边界 + 多 shape |
| S04 Generality/Integration | S03 已核对 | GQA 映射、不同 Query support、mask/tail/空 slot、多形状；然后接 C03 动态 block_ids/valid_count 并核对 | 冻结正确性基线，进入性能测量设计 |
| S05 Performance/Gate | S04 验证完成 | GPU Dense vs Sparse Main 及 Index+Selection+Main 分段/Joint raw timing；必要 NCU 与 learner-led 归因；Gate 复盘 | 完成 HANDOFF 后准备 C05 |

## Intra-CTA Parallelism 的嵌入式学习约定（2026-11-11 补充）

- **S02 机制/设计**：对一个确定的 `Q[G,D] @ Kᵀ[D,BLOCK_N]` 和在线 `m/l/acc`，区分逻辑元素数、CTA 线程/Warp 数、实际协作与 reduction 轴；说明同 Tile 可并行、跨 Tile 最小实现为何顺序更新。Learner 先画出数据/依赖，warp 数和 layout 留待设计与实测。
- **S03 实现**：在唯一 learner-owned kernel 内实现 Tile 内 QK/reduction/PV 与跨 Tile 在线状态，能指出编译器负责的映射和尚需核验的物理布局；不以 API 编写成功等同硬件理解。
- **S05 原始证据**：结合资源报告、TTGIR/PTX 与受控性能证据回答一个实际 CTA 内并行/资源问题；仅在必要时做定向 NCU，不另开矩阵式调参或独立 Gate。
- **C05 深化**：沿已验证的 Forward 路径考察 group reuse、Warp/布局/片上资源取舍。复杂 warp specialization、异步流水线、跨 CTA Split-K 按后续真实需要决定，不列为 C04 前置。

## 本章风险与缩范围规则

1. **Highest risk：Query 间 selected blocks 不一致**。S01 决定数据/CTA ownership，不能先写一个所有 Q rows 共用同一 K Tile 的错误实现。
2. **Numerical risk**：冻结 P2 PyTorch Reference 的 dtype/rounding 与 C02 FP32 online state 不完全一致。S02 先测明比较合同，不改 Oracle、不用过度严格的 bitwise 误判。
3. **Mask correctness**：`-1` slot、N 尾块、causal 不可见 token、局部强制入选，Score 无效位置必须不参与 softmax；有限行不能被 masked tile 的 `-inf - -inf` 造成 NaN 污染。
4. **Physical cost**：单 Query CTA 可能浪费 MMA 与减少复用，多 Query CTA 可能引入 irregular lane/layout、重复加载与更高片上资源。先做可验证 Baseline，优化延期由实测决定。
5. **Experiment hygiene**：沿用现有 A4000/SM86、PyTorch/Triton 环境；先检查当前版本与可用性，不擅自安装升级，不预先运行 GPU；Raw evidence 保留真实命令、环境、源码快照和失败记录。

## 历史 S01 启动清单（已完成，不再执行）

1. 读 [START_CARD](S01_START_CARD.md)，由 learner 无提示恢复一行 selected-token support；若需要最小提示，再补相关机制。
2. 讨论 A/B/其他 CTA ownership，可画工作分配及 dataflow，拒绝未经设计确认的完整 Kernel。
3. 决定一套固定 fixture 和 S02 的唯一实验范围；真实设计决策再写到 [findings](findings.md)。
4. S01 复盘通过后更新 chapter progress，并明确 S02 给 Codex 准备什么；运行仍由 learner 发起。

**历史边界**：上述清单记录 S01 开始前的约束；当前不再执行 S01。S03 只按 [S03_CODEX_HANDOFF.md](S03_CODEX_HANDOFF.md) 准备机械脚手架，核心 Kernel 由 learner 实现，实验由 learner 亲自运行。
