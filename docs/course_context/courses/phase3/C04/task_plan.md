# P3-C04 · Prepared Task Plan

**状态：ready_not_active（2026-11-10 备课）**。当前未执行 C04 课程单元，不包含任何编译、Kernel 或 correctness 结果。动态进度以 `CURRENT_STATE.md` 为准；任务验收以 [TASK](TASK.md) 为准。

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

## 真正开始 S01 后才执行的步骤

1. 读 [START_CARD](S01_START_CARD.md)，由 learner 无提示恢复一行 selected-token support；若需要最小提示，再补相关机制。
2. 讨论 A/B/其他 CTA ownership，可画工作分配及 dataflow，拒绝未经设计确认的完整 Kernel。
3. 决定一套固定 fixture 和 S02 的唯一实验范围；真实设计决策再写到 [findings](findings.md)。
4. S01 复盘通过后更新 chapter progress，并明确 S02 给 Codex 准备什么；运行仍由 learner 发起。

**此时不做：** 本地初始化、GPU 预跑、代码实现、Profiler、Benchmark、分支合并、真实 C04 Gate 确认。
