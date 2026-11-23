# P3-C05 · S03 Start Card — Reuse Performance Investigation

**启动**：2026-11-23 learner 在独立对话明确授权 S03 激活、教学状态与归档维护。动态状态唯一以 [CURRENT_STATE](../../../CURRENT_STATE.md) 为准。本卡是教学入口，不表示已有性能收益或 Chapter Gate 通过。

## 本单元唯一研究问题与产物

在**相同数学输入、canonical support、数值合同及可信测量口径**下，判断：
1. 同一 Group-Fused Gluon Sparse Main 的 Baseline → Q Hoisted 是否带来真实时延/吞吐收益，收益或损失的物理原因与证据限度是什么？
2. Q Hoisted（High Group Fusion）→ Low-Reuse 的真实物理代价与可能收益是什么？需区分 CTA 并行度、有效/名义 MMA、重复 K/V 请求、Cache/L2/DRAM、资源、Occupancy、同步及调度；**不能把时间差直接归因于 K/V sharing**。

最小产物是可复现的 **GQA Physical Reuse 对照案例（Milestone A）**，包括公平计量合同、原始时延/必要诊断、竞争解释及工程判断。不存在预定必须加速的结论；S03 不承担 S04/S05 的结构变体实施或 Chapter Gate。

## 已经成立的物理事实与待证边界

优先回查 [S02 Review](S02_REVIEW.md)、[TASK](TASK.md)、本章 [task_plan](task_plan.md)/[findings](findings.md)/[progress](progress.md)、[C05 Learner Notes](../../../../learning/phase3/C05_LEARNER_NOTES.md)，而非重复讲授 Layout、Mask、Online Softmax。

- 实际源码：`runs/p3_c05_gluon_sparse_main/{sparse_main_gluon_baseline.py,sparse_main_gluon_q_hoisted.py,sparse_main_gluon_low_reuse.py}`。原始证据：`runs/p3_c05_gluon_sparse_main/evidence/{baseline,q_hoisted,low_reuse}/{n34,n256}.log` 与对应 `ir_dumps*/` TTGIR/PTX。三变体两 Fixture 的 O/LSE Oracle 均 PASS（只对固定测试与容差成立）。
- Baseline vs Hoisted：同一 High CTA、M16/N16/D64、4 warps 与语义路径。Q `ttg.local_load` 在循环内→外；PTX 中对应四条 `ldmatrix` 的位置也外移。依据 Fixture/静态 PTX 的**推导路径计数**：n34 416→272；n256 7936→4096；尚非 SASS/NCU 动态指令计数。Regs/thread n34 124→121、n256 124→118；Spill=0，Shared=4096 B。不能由此断定性能或瓶颈。
- High（Q Hoisted）vs Low：高复用 CTA=(b,qtoken,hkv)，低复用 CTA=(b,qtoken,hq)。n34 G=2、Grid 68→136；n256 G=8、1024→8192。Low 仍用 M16 MMA 且每 CTA 仅 M=1 有效；每循环的名义 MMA 形状保留，整体名义工作量/调度机会一起改变。低复用 regs/thread n34/n256 =125/127，0 Spill，4096 B Shared/CTA；未获真实 Cache/DRAM/时延证据。
- 保留证据层级：数学/路径推导 ≠ TTGIR/PTX ≠ SASS/NCU ≠ 热计时；Main 单独计时 ≠ Joint/训练收益；单个寄存器数、指令数和 Cache 命中率都不能单独宣布加速。

## Teaching Progression：每轮一个完整机制，先教后由 learner 设计

**第一轮（立即开始）：Q Load 削减为什么未必转化为 Kernel 时间。**
以已归档的两套 Gluon Q `ldmatrix` 位置和 n34/n256 路径计数为锚点；从 CTA/Warp 指令依赖、SM 调度、Latency Hiding 与受约束的关键路径出发，解释“减少动态指令”如何可能减少发射/共享访存压力、也可能被其他瓶颈或 Launch/调度开销淹没。示范区分一次操作的服务延迟、可重叠延迟、聚合吞吐与 Kernel wall time；不从头重讲 Gluon。给出两种有区别且可证伪的解释之后，将本案测量决策交给 learner。适当关键分岔留一次短预测，不要求无证据猜谁更快。

**后续轮次（按当前停点继续，不一次性讲完）：**
- 先建立“可比 Kernel 时间”机制：GPU Event vs graph-replay 摊销、Warmup、设备状态/竞争、同地址热 Cache、重复分布与 baseline 漂移。以 C04 [isolated protocol](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md) 为经验边界；不直接复跑 C04 六组。learner 主导选择最小 n34/n256 对照、重复安排与公平控制，coach 补未学工具/统计知识。
- 再建立 High/Low 的 **CTA 工作波次 + 有效/名义 MMA + Cache 层级** 成本模型，区别每 CTA、全 Grid、每有效 Head 的分母；Low 的 M16 Padding 是核心混杂，不能假定“相同数学输出”即“相同硬件工作量”。learner 先提出分解与预测。
- 有真实性能现象后才按最有区分力的假设选择最窄 SASS/NCU 原始证据：必要时逐层辨别 LDSM/指令、资源/驻留与 eligible warp、请求→L1/L2/DRAM，而非一次性倾倒指标。NCU replay duration 不替代 benchmark 时延；Profiler 干扰和 Section/单位需核对。保留竞争解释与反证。
- 汇总 Milestone A：learner 先以“现象→假设→支持/反证→未证边界→工程决定”归因；coach 审核并更新现有 findings/progress、Learner Notes 与 S03 Review（实际收口时才创建/更新）。没有可信统计区分时如实写无法分辨；不为了纯 K/V 消融强行增加复杂新 Kernel。

## 实验所有权与冻结约束

- learner 自主制定最小实验、亲自运行并首先查看原始 stdout/stderr、event 计时、SASS/NCU 报告，先解释再交 coach 审核；**本轮没有授权导师代跑 GPU/Profiler 或改 learner-owned Kernel**。需命令/API/薄机械工具时，先说明动作与最小权限，不代替 learner 的判断。
- 优先复用已有 fixture、三 Kernel、C04 benchmark/Profiler 经验；配置、环境、代码身份、编译 cache、graph capture、warmup、sync、数据地址、重复次数、失败与原始输出应可追溯。实际执行时将新 run 保存至不覆盖的 `runs/<experiment>/<run_id>/`，按 AGENTS/Playbook 归档并回读。
- C04、Reference、C03 producer 冻结；S04/S05、C05 Gate、C06 均不自动启动。未经进一步授权不做 learner-owned 核心代码变更。

## 独立续学入口

> 从 `learn/phase3` 最新 `AGENTS.md → CURRENT_STATE.md → COACHING_PROTOCOL.md → C05/TASK.md → S02_REVIEW.md → S03_START_CARD.md` 及本章 planning、Learner Notes 恢复；按实际停点继续。S02 Oracle 与 Q TTGIR/PTX/资源已收口。S03 第一轮从 Q `ldmatrix` 由 loop 内外移与 PTX 路径计数出发，讲清动态工作削减、关键路径/延迟隐藏和 Kernel 计时之间的非等价关系。先教机制再让我独立提出假设与测量；不改 learner-owned Kernel、不代跑、不启动 Gate。
