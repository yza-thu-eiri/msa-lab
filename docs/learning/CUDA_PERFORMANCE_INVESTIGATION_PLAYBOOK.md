# CUDA 性能调查：Learner 主导、Coach 按卡点补位

> **唯一的 CUDA/Profiler 教学方法 owner**，从属于 [COACHING_PROTOCOL](COACHING_PROTOCOL.md)。本文件讲「怎么学会破案」，不存任何 Kernel 的动态状态；S05 等具体案件的进展和原始 run 另行存档。

## 1. 最终要独立掌握什么

面对**陌生**的 Kernel / NCU 报告，learner 最终能独立完成：

```text
确认测试对象与计时口径
→ 读懂原始数据、发现实际现象
→ 提出当前 Best Guess 和至少一个竞争解释
→ 决定最有信息增量的调查目标，以及证据应如何支持/反证
→ 自行找到原始字段、源码、PTX/SASS 或必要的实验
→ 检查单位和统计口径，计算、解释、交叉验证
→ 更新 Best Guess，逐层缩小因果链
→ 给出可复现的工程判断和明确未证事项
```

不能只训练「老师给字段→找到数值」（导航），也不能只训练「听老师归因→复述结论」（解释）。**调查目标选择、原始证据解释、反证和下一轮决策都属于 learner 要掌握的能力。**

## 2. 每轮怎样推进

一轮只处理**一个最有区分力的问题**，但不要机械套表：

| 步骤 | 实际行为 | Coach 应做与不应做 |
|---|---|---|
| **现象** | learner 基于原始测试说明何处不符预期；核对 Kernel 身份、shape、计时可比性 | 补上缺失的单位/比较合同，不重问已答过的条件 |
| **Best Guess** | learner 提出候选机制并排序；保留竞争解释 | 检验机制是否真能解释现象，必要时示范如何列候选，不抢先宣布原因 |
| **调查目标** | 说明这次查什么，以及 **H1/H2 各自预测会看到什么** | 不懂怎么选路时教证据选择方法；已选好路线时不篡改 |
| **原始证据** | learner 亲自查看 NCU 原报告/CSV、源码/IR、必要时运行定向实验 | 视 blocker 教 GUI/CLI、给真实路径与字段、解释口径；先核实 Section/报告确实存在，不伪造读数 |
| **审计与更新** | learner 先解释支持/削弱/未知，更新假设、决定下一轮 | coach 审核计量、逻辑、反证和未证事项，不提前一次性完成所有后续调查 |

**节奏原则**：已经懂的步骤直接通过；不懂的步骤就教到能够继续。新证据只用于更新当前案件的解释，不是「看到一个高指标就再开一个全新瓶颈」。如果已有原始数据足够，先不重复采集。

## 3. 如何选证据、读数据

以下是**导航地图，不是必须遍历的清单**：

| 当前疑问 | 常见原始入口 |
|---|---|
| 真的做了预期工作量吗？ | shape/valid mask、Grid/CTA、Tile、源码、PTX/SASS Inst |
| 资源与并行度是否限制？ | Registers、Shared、Occupancy、Active/Eligible Warp、Scheduler |
| 是否在等待，等待什么？ | Warp Stall、Source/PC Sampling、barrier、指令依赖、执行路径 |
| 数据移动和硬件服务成本？ | Inst → Requests → Sectors/Wavefronts → L2/DRAM；必要时检查 ideal 与实际 |
| 是否是计时/启动假象？ | GPU Event、CUDA Graph、Host Wall、Nsight Systems timeline |

先核对 **raw 身份、采集范围、单位、分母、报告口径**，再算数：
- 数学 FLOPs ≠ 执行指令数 ≠ 请求/扇区/波前 ≠ 用时；PTX 静态指令与 SASS 动态指令也不默认一一对应。
- 平均 Stall/Issued Instruction 不是耗时百分比；`No Eligible` 是发射状态，不直接等于某类 Stall 导致的周期。
- Memory/Compute 利用率、Cache Hit Rate、Bank Conflict 与实测延迟是不同对象；计数「对上了」只能证明计数模型适用，不能证明高效。
- GPU Event 热时间、NCU Replay Duration、CPU Host Wall 不可替换；`ncu-rep` 与表格导出须先确认同一次 Run 和 Section。
- 一个假设需要 **支持证据与竞争解释的反证**；性能根因最终最好再做控制变量验证。诊断警告的预计 Speedup 不等于真实可得收益。

原始操作示意（在**真实 run 目录**执行，路径由案件记录提供）：

```bash
find runs/<experiment>/<run_id> -maxdepth 3 -type f
less runs/<experiment>/<run_id>/ncu/details.txt
rg -n '关键字段' runs/<experiment>/<run_id>/
```

不熟悉 GUI/CLI 时 coach 应给完整路径、Section/字段、读取顺序与示例；熟悉以后逐步让 learner 自行选对象和导航。**不要因为没记住字段名就认定不懂性能机制。**

## 4. Coach 如何按需补位

| learner 当前卡点 | Coach 提供的最小充分帮助 | 判断权 |
|---|---|---|
| 术语/硬件机制不明白 | 同一具体例子讲清对象、执行顺序、反事实和单位 | learner 再解释本案 |
| 不知道哪个方向合理 | 解释候选机制如何导致现象、怎样预测/反证；必要时示范一个选路判断 | learner 参与排序和选择 |
| 不知道在哪里看 | 精确 report/run、GUI 页面、Section、指标名、命令与读法 | learner 亲自观察、解释 |
| 数字矛盾或推断过度 | 核对 Tooltip/计算公式、PTX/SASS 对应、采样限制和反例 | learner 调整解释 |
| 环境/脚本/采集机械步骤 | 经授权交由 Codex 准备、执行、完整保存输出和推送 | learner 决定为何采集、怎样归因 |

**禁止两种极端**：
- 代替破案：coach 把 PTX、指标、根因和优化方案一次性分析完，再让 learner「确认」。
- 放任破案：coach 只抛数值/提问，拒绝解释尚未掌握的工具、机制或证据选择方法。

提示可动态升降，但不是整个人固定的 G0/G1 等级；**同一轮可以由 learner 自主决定方向、coach 教一次 NCU 导航、learner 独立解释结果**。已由 coach 透露的事实不标记为 learner 自主发现。

面对陌生 IR、layout 或 Profiler counter 表示，先讲最小语法与一个可追溯的局部锚点（如具体 warp/lane 元素、单条指令 operand 或单个 counter 的对象、单位与分母），再恢复完整原文与跨层解释，随熟练度逐步撤除导师导航；不能以抽取摘要代替原文，也不能从单切片直接推出全 CTA 同步或实际性能。

## 5. 案件恢复、归档与验收

恢复新对话时，先读具体案件记录的 **当前问题、已知证据、Best Guess、竞争解释、未决项、下一步证据、真实 run 位置**，接着 learner 上次决策继续；**不重复考已完成的分析，不从头罗列所有指标**。

原始命令、环境、日志、错误、exit code、报告和完整采样放在不覆盖的 `runs/.../<run_id>/`；课程调查记录只写有信息增量的推理和回溯链接。失败采集也是有效的**环境证据**，不等于性能指标为零，更不构成性能结论。新实验先检查运行环境（尤其 Python 解释器能否导入依赖）、源码身份和可比性；失败后不自动多次重试。

结案时由 learner 给出：**现象 → 假设 → 支持/反对的原始证据 → 未证边界 → 工程决策**，coach 审计。Codex 的摘要、采集成功、看到漂亮数值都不能替代该能力；课程 Gate 单独验收。
