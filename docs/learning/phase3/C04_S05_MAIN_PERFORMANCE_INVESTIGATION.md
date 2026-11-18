# P3-C04 S05 · Main 性能调查与学习记录

> 收口补记（2026-11-18）：C04 Gate 已获 learner 确认。后续 SourceCounters 已成功采集 `manual_sync_source_20261115T121700Z`，替代下文历史采集失败/待补证的状态；具体 PC/依赖、计数闭合、未证边界和延期优化以 [C04 HANDOFF](../../course_context/courses/phase3/C04/HANDOFF.md) 及 [Learner Notes](C04_LEARNER_NOTES.md) 为准。本文件保留原始调查过程，不再作为活跃调查任务。
>
> 2026-11-14；分支 `learn/phase3`；以下为调查中的历史记录，**不能单独作为最终性能归因或当前课程状态**。  
> 本文件是短小的、可持续更新的调查案卷；不复制原始 NCU 报告，也不替代 [CUDA 原始证据调查手册](../CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md)。

## 1. 案件与第一层假设（先宽泛覆盖，再沿证据收敛）

**问题**：A4000 上 N8192/K8 Sparse Main Hot CUDA Graph 时间约 1.839 ms；在显著减少有效 QK/PV 算术量后，为什么实际速度收益远小于算术比？

初始假设由 learner 主导，按优先级而不是虚假的排他性排列：

- **A · 实际执行工作量超出数学模型**：可能有 Tile 填充、重复工作和非 Dot 指令。已知有效 Dot 8.028 GF、当前 Tile 名义 Dot 17.062 GF（约 2.13 倍），故**存在放大，但不足以单独解释整个时间差距；暂降优先级，未排除**。
- **B · 这些工作在 GPU 上执行效率不足（本案主调查方向）**：先粗分为 **B1 同步/指令就绪** 和 **B2 数据通路/指令发射**；需要时才沿已有分支细化。
- **C · 固定成本/计时机制**：当前采用热 CUDA Graph 摊销 GPU Event，CPU 单次提交开销不构成该时间数值的直接组成部分；其余 GPU 侧开销暂降优先级，未被完全排除。

**不把计算管线峰值吞吐饱和临时添加成独立顶层假设**：learner 最初未提出这一解释，已有 HMMA 读数可作为 B 分支的旁证，但不得倒写成先验调查决策。也不把 Scheduler No Eligible 当成与 B1/B2 平行的根因，它首先是**执行状态/结果**。

## 2. 已有证据怎样收敛假设

| 顺序 | learner 主动选择/观察的原始证据 | 可以更新什么 | 不足以推出什么 |
|---|---|---|---|
| E0 | 理论 Main 8.028 GF useful、17.062 GF tiled；Hot Graph Main 1.839 ms | A 有已知冗余，优先探索 B | 算术比不是应达加速比，不能用差值直接计算效率损失 |
| E1 | **Warp Stall**：Barrier 3.25，MIO Throttle 2.65，Short Scoreboard 2.52（warps/issued instruction 类归一化口径） | B1 同步与依赖、B2 MIO 发射资源均有线索 | Stall 值不是耗时百分比，亦不能证明瓶颈 |
| E2 | **Scheduler**：Active 7.91，Eligible 1.55，No Eligible 42.32%，Issued 0.58/cycle | **确认发射机会不足的现象**，进一步支持研究 B | 没有证明 E1 各 Stall 对这些空闲周期的因果份额 |
| E3 | **执行管线**：LSU 79.06%，ALU 34.88%，HMMA 10.08%（各自相对峰值） | B2 数据通路/访存指令压力优先级提高 | LSU 高不等于 DRAM 忙，也不能由 HMMA 低独立认定最终根因 |
| E4 | **Speed Of Light**：L1/TEX 79.06%，L2 42.34%，DRAM 19.83% | **削弱 B2a 中“DRAM 带宽饱和”的解释**；L1/TEX 相对繁忙，沿片上数据通路 / B2b 继续调查 | L1/TEX 高不等于其已达到硬件绝对上限；与 LSU 79.06% 不视为两条独立的强证据；低 DRAM 带宽也不排除访存延迟 |
| E5 | **Memory Workload Analysis 摘要**：L1/TEX Hit 3.07%，L2 Hit 79.89%，Mem Busy 68.11%，Max Bandwidth 78.93%，Mem Pipes Busy 78.93%（NCU replay） | L1 请求命中率低、L2 请求命中率高；通路与访存指令均有较高压力，继续追查请求来源和颗粒度 | Hit Rate 是各自请求集合下的缓存扇区命中率；Max Bandwidth 不等于 DRAM 利用率，两个 78.93% 不构成独立证据；不能凭此认定低效 coalescing 或确定主瓶颈 |
| E6 | **Speed Of Light Throughput Breakdown**：Compute 顶项 `SM: Inst Executed Pipe LSU` 78.93%，Memory 顶项 `L1: LSUin Requests` 78.93%，随后 `L1: Data Pipe LSU Wavefronts` 68.11%、L2 Sectors 42.34%、DRAM Sectors 19.83% | 确定两个总体 78.93% 都由 LSU 相关活动主导；不支持将 `Compute Throughput` 误读为 Tensor Core 满载或将 `Memory Throughput` 误读为显存带宽耗尽 | 这两项属于相关执行路径，不能认为两个独立瓶颈；请求吞吐与 Wavefront 吞吐各自归一化，不可直接相减推出浪费或效率；还没判定 Global vs Shared 来源 |
| E7 | **核对 Raw CSV 的汇总层级**：`sm__throughput`、`sm__memory_throughput`、`sm__inst_executed_pipe_lsu`、`gpu__compute_memory_throughput`、`l1tex__lsuin_requests` 的 `avg.pct_of_peak_sustained_elapsed` 均为 **78.931405%**；NVIDIA 官方说明 SM 吞吐指标包含 SM memory throughput 分量，Throughput 汇总取子项最大值 | Compute/Memory 同值并非独立的“算力与带宽平衡”证据；归因方向仍保留 B2 访存指令/请求路径 | 同值和峰值贡献只能说明相关路径压力，不能单独判定该环节是性能的因果瓶颈；下一步区分 Global 与 Shared 来源，以及每次请求带来的 Wavefront/Sector 工作量 |
| E8 | **核对 NCU 采集合同**：`ncu/readback.json` 的 requested/observed sections 只有 `MemoryWorkloadAnalysis`，没有 `MemoryWorkloadAnalysis_Chart` 或 `_Tables`，因此 GUI 只显示内存摘要 | 暂不能用本报告的详细 Memory Chart / Tables 判定 Global vs Shared；这属于证据缺口，**不是需要升级 GUI 的证据** | 下一步有两条路径：先用已采集 Raw 指标进一步筛选；若仍不充分，由 learner 自行决定是否授权、亲自执行只增加上述两节的定向 NCU 采集；不把尚未采集的证据写成已知事实 |

**当前可说**：Main 的 Eligible Warp 供给较低；同步及 MIO/依赖是有数据支持的候选机制；**DRAM 带宽饱和不受当前读数支持，L1/TEX/LSU 相关工作较繁忙**，值得沿 B2 向下定位。**仍不可说**“同步/IO 已被证实是主要性能瓶颈”。

## 2.1 E9 · 定向 Memory Chart/Tables 补采（learner 截图，2026-11-14）

- 新报告保留 Main N8192/K8，NCU Memory Tables 中 **Shared Memory** 合计 21,490,688 条相关 Warp 级指令/请求；其中普通 Shared Load 5,210,624、Shared Load Matrix 8,331,264、Shared Store 5,341,696、Shared Store From Global Load 2,607,104。表中 Wavefronts 合计 84,675,298，Bank Conflicts 合计 1,101,926（不同 access-type 子行计数口径必须按表解释，不能用总比率直接认定 Bank Conflict）。
- **L1/TEX Cache**：普通 Global Load 1,238,016 条指令/请求，2,311,296 sectors，1.87 sectors/request；Global Load to Shared Store (bypass) 2,607,104 条指令、1,984,512 requests、31,268,736 sectors、15.76 sectors/request、约 1.00 GB requested bytes。**该两类请求/指令的计数合同不同**；不得将 15.76 无条件认定为不合并访问（需先确认每线程访问宽度和活跃 Lane）。
- **L2 Cache**：GPU Total 33,615,684 sectors、约 1.075 GB requested bytes、79.86% hit rate；**Device Memory**：总计约 251.26 MB（其中 Load 216.65 MB、Store 34.61 MB）。缓存层请求字节不等于实际 DRAM 字节。
- NCU 提示普通 Global Load 利用的 sector 字节约 19.3/32，以及 Shared Store Bank Conflicts 警告。它们是**新线索**，不是已确认的主因或可实现加速比例；Warning 与各表聚合口径需要核对。
- 学习重点：通过 Instruction → Request → Sector/Wavefront → L2 → DRAM 建立不同硬件层级计数关系；**不把命中率、峰值利用率、请求字节数、实测延迟混用**。当前仍只沿 B2 细化，保留 B1 Barrier/依赖的独立候选。补采报告具体目录尚未由 learner 提供，因此本条来源仅记 learner 原始截图；不杜撰 run-id。

### E9 读表纠错 · Shared Memory 的 Wavefront 与 Other

- 截图中的 38,693,516 Wavefronts、64,668 Bank Conflicts 归属 Shared Load（5,210,624 Requests）这一行；不应把 Shared Load Matrix 的 8,331,264 Requests 合并为其分母。Shared Load Matrix 行未展示独立 Wavefront/Conflict 数值，也不能直接断定被归入 Other。
- Shared Load 的 38,693,516 / 5,210,624 ≈ 7.43 Wavefronts/Request 是实际硬件工作量，不表示“额外 6.43 个冲突”。理想 Wavefronts/Request 会受到访问宽度影响，可能大于 1；判定可消除开销应对比 actual 与 ideal 及具体指令。
- Other 不代表一种普通 Shared Load/Store。NVIDIA 论坛对其统计范围的解释包括 S2R、SHFL、完全 predicated-off Shared 访问等；汇总 Bank Conflict 计数还可能包含仲裁冲突，不能将 Other 的 29,720,150 Wavefronts / 1,037,258 Conflicts 直接归因于可通过 Shared Padding 消除的 Bank 冲突。破折号不表示 0 条指令。
- 教学反馈：coach 先前没有核对各行的数据归属，也没有建立必要/额外 Wavefront 的基准，就引导 learner 将 Wavefronts/Request 与“低效”直接挂钩，这是误导性问题，应先说明统计口径，再讨论性能问题。

### E9 二次纠错 · 2026-11-14 Shared Load 合并统计与 Other 的实际公式

- learner 指出：NCU Shared Memory 表中 Shared Load 行的 38,693,516 Wavefronts **不能仅用普通 Shared Load 的 5,210,624 Requests 来解释**。另有 8,331,264 条 Shared Load Matrix Requests，相关矩阵加载 wavefronts 可能合并到 Load 行。NVIDIA 工程师确认部分架构/NCU 口径存在 merged Load cell；SM86 可为 LDSM 计数 wavefronts 和 conflicts。前文“38.69M 完全属于普通 Shared Load，计算 7.43 wavefronts/request”撤回。下一步应先悬停 Wavefronts 单元格核对精确底层公式，**不能未经核实把合并口径当成确定的分母**。
- learner 提供 Other Bank Conflicts 的 NCU Tooltip：`max(0, l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum - (l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum + smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum + smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum + l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum))`。
- 本案实际 `1,101,926 - (64,668+0+0+0)=1,037,258`，因此 Other 是**总冲突计数减已归类冲突的残差**，不是额外一条独立 Load/Store 指令。剩余部分可能包括 LDSM 等未独立归类活动及硬件仲裁；公式本身不能证明 Other 全部是 LDSM Bank Conflict。
- 学习与辅导问题：导师此前根据表格的视觉行定位推断计数归属，又向 learner 追问错误分母下的“低效”分析。此后优先看 Tooltip 中的**组成指标和计算公式**，再选择分母；不能从 UI 中一个空白单元推断物理计数为零。

### E9 Tooltip 核验 · Wavefront 统计归属

- learner 亲自悬停 Shared Load 的 38,693,516 Wavefronts，Tooltip 给出原始计数器 `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`：L1TEX LSU Data Pipe 的 shared-load 类 Wavefront 总量，**没有在指标名中单列 LDS vs LDSM**。
- 与 Shared Load 5,210,624 Requests、Shared Load Matrix 8,331,264 Requests 对照，结合 NVIDIA 对 SM86 LDSM wavefront 可计数、NCU 可能合并到 Shared Load 单元的说明，本案应将 Shared Load Wavefronts 作为**合并 Load 类计数**理解；不能用 38.69M / 5.21M 推断普通 Shared Load 每请求处理成本。即使以两个请求数之和计算总体平均，也不能进一步判定单次指令的理想 Wavefronts 或优化空间。
- 与上一轮 Other Bank Conflicts 的公式不同，这次 Tooltip 只是**一个原始计数器名称**，没有加减公式，因此不能仅凭该 Tooltip 计算 LDS/LDSM 各自贡献。
- 本轮学习行为：按 learner 要求先逐表理解口径，不在此时回到整体主因假设或推进下一张表。

### E10 · L1/TEX Cache 表格口径（learner 补全截图）

- **普通 Global Load**：1,238,016 Instructions/Requests，2,311,296 Sectors（1.87/Req），73,961,472 B，Hit Rate 3.17%，Sector Misses to L2=1,248,771；普通 Global Store：98,304 Instructions/Requests、1,081,344 Sectors（11/Req）、34,603,008 B。
- **Global Load to Shared Store**：`access` 行 0，`bypass` 行 2,607,104 Instructions、1,984,512 Requests、31,268,736 Sectors（15.76/Req）、1,000,599,552 B。注意 bypass 不等于完全绕过 L1TEX 请求单元，而是绕过 L1 Cache 的数据缓存路径。
- **汇总**：Total 3,943,424 Instructions、3,320,832 Requests、34,661,376 Sectors、1,109,164,032 requested B。Loads Wavefronts=3,222,528，Stores=98,304，Total=3,320,832；本报告表中 Load Wavefront 单元格跨行合并显示，不应误认为属于视觉居中的单一访问行。
- **观测边界**：Sector/Req 与访问是否合并，需要按 active lanes / bytes per lane / 对齐条件解释；L1 requested bytes ≠ DRAM bytes；L1 Hit Rate 不适用于 bypass 行；Returns to SM 是返回数据包，不是新的 Warp Load 指令。不要根据本表直接宣布 Kernel Global Load 非合并或 DRAM 饱和。
- 教学目标：先完成 L1TEX 表格中每个字段与各行统计边界的理解，后续才与 Shared Memory、L2、DRAM 表关联，不提前合成最终性能根因。

### E11 · 学习 L1TEX Sector/Req 与 L2 Cache 表

- learner 解释“L1TEX 总计 10.44 Sectors/Request 是不是每次加载的数据比较多”：基本正确，但应写成 **一次硬件请求平均覆盖 10.44 × 32B ≈ 334B 的 Sector 字节**，不是每线程/每条指令实际有效字节，也不能脱离普通 Global Load（1.87）与 Global→Shared bypass（15.76）的加权混合直接评价 coalescing。
- 新定向 NCU L2 Cache 表（learner 截图）：`L1/TEX Load` 有 8,209,000 L2 Requests、32,514,647 Sectors、3.96 Sectors/Req、Hit Rate 79.17%、Bytes 1,040,468,704、Throughput 295,740,947,581.93 B/s、Sector Misses to Device 6,771,602、System=0、Peer=0；`L1/TEX Store` 有 294,912 Requests、1,081,344 Sectors、Hit 100%、34,603,008 requested Bytes、Device Misses=0；`GPU Total` 33,615,684 Sectors、Hit Rate 79.86%、Byte 1,075,701,888、Sector Misses to Device 6,776,078。
- L2 Request 针对单条 128B Cache Line、最多四个 32B Sectors；**L2 的 3.96 Sectors/Req 与 L1TEX 的 10.44 不同粒度，不能用于跨层直接判断效率**。L2 这一行的 hit 口径可复核：`(32,514,647 - 6,771,602)/32,514,647 ≈ 79.17%`。
- L2 Store Hit Rate=100% 是存储请求在 L2 层级的统计，不证明整个 Kernel 没有 DRAM 写回。L2 Eviction Policies 另有 First/Last/Normal/Normal Demote（是驱逐优先级而不是时间先后）；用户要求逐表学习，**先不要跨表总归因，也不把缓存命中率直接当成性能优化结论**。

### E12 · L1 Global Load 统计不闭合（待核对）与 L2 Eviction Policies 学习

- **L1/TEX Global Load 同一截图**：Sectors = 2,311,296、Hit Rate = 3.17%、Sector Misses to L2 = 1,248,771；按 NVIDIA 对同口径 sector hit/miss 的定义，估算 2,311,296×(1−0.0317)≈2,238,028 misses，较表值高约 989,257，远超显示精度误差。**不能据此自造硬件原因**；应悬停各列核对原始指标名与组成公式（若可得到，或后续从本次报告导出 Raw），并考虑多次 Replay/缓存状态差异。结论状态：**UNRESOLVED COUNTER-ACCOUNTING**；不允许悄悄用假定的缓存合并、去重或统计异常填坑。
- **L2 Cache Eviction Policies**：列 First / Normal / Last / Normal Demote 是**L2 sector 访问时采用的 eviction priority 策略**，并非分别代表第一次/最后一次访问，也不是被驱逐的扇区总数；相邻 Hit Rate 是该策略子集合的命中率。learner 截图中 L1/TEX Load Normal 32,511,633 sectors，Hit Rate 79.18%；Store Normal 1,081,344 sectors，Hit Rate 100%；GPU Total 还显示 First 11,493 sectors / Hit Rate 73.08%，Normal 33,595,217 / Hit Rate 79.87%，Last 和 Normal Demote 为 0。大体以 Normal 为主，但不代表已确认替换策略最佳。
- 教学顺序：先在本轮对计数不闭合建未决项，继续单独看 L2 Eviction Policies 的行与列；后续再看 Device Memory，再跨表关联，不用这些表单独宣布根因。

### E13 · L1 三列 Tooltip 与 L2 First 的总计归属（2026-11-14）

- learner 亲自提交 L1/TEX Global Load 三个 Tooltip。**Sectors** 的公式以 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`（T-Stage）减去特定 LDGSTS access/bypass 分类计数；**Hit Rate** 是 `l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct`（T-Stage）；**Sector Misses to L2** 公式以 `l1tex__m_xbar2l1tex_read_sectors_mem_lg_op_ld.sum`（M-Stage，XBAR→L1TEX 数据返回）减去特定 LDGSTS bypass 计数。这三列并非同一阶段的 `total/hit/miss` 互补计数。此前 `2,311,296 × (1−3.17%) ≈ 2,238,028` 不等于表中 `1,248,771` 的现象，可确认**不能套用简单恒等式**，但尚未独立证明 989K 差异中每种硬件合并或 replay 的数量贡献；仍需在具体归因时审查。
- **L2 Eviction Policies First**：learner 截图 `L1/TEX Load/Store/Atomic/Total` 均为 0，`GPU Total` 为 11,493 sectors（Hit Rate 73.08%）。NVIDIA 官方 Profiling Guide 定义 GPU Total 为 L2 所有 clients 总体活动，独立于表中是否单列；NVIDIA 开发者论坛说明 Total 可包含不可见的来源、某些计数还因不同 replay pass 不能与子项精确相加。**不能**据此断言 Kernel 显式设置了 evict_first 或归咎于某一种具体访问。
- 同一截图 `L1/TEX Total Normal=34,438,870`、`GPU Total Normal=33,595,217`；这也提醒总计与子项不必视为同一 replay 下的严格守恒分解，不能机械求差或推断一个不存在的负客户端。
- 学习方法：报告中汇总行的覆盖范围与计算公式，优先通过 Tooltip 或原始指标核对；明确“已定位统计口径差异”不同于“已定量解释硬件事件”。只记录证据，不把这两个口径问题升级为新性能瓶颈假设。

### E14 · learner 补采 Memory 证据 Git 验收（2026-11-14）

- learner commit `6251ea7267834425fac6541f957278f70817db45` 已在 `learn/phase3` 远端核实，报告 `runs/p3_c04_s05_performance/b2_evidence/manual_memory_20261114T130210Z/`。包含 `report.csv`（674 列 Raw）、`details.txt`、`ncu.log`、`metadata/correctness.json`、`metadata/runtime_manifest.json`、`report.sha256`；**原生 report.ncu-rep 未进入 Git，仅在 learner 本地，SHA256 文件可用于后续核对**。日志记录一次 Main Kernel、34 NCU replay passes、`PASS_UNREVIEWED`；这不是热 Graph 性能计时。
- NCU 目标为 A4000 SM86，N8192/K8 Main，源码身份记录 `85093e1f9792f1786c01c63ace605cc467b7bd1a`。Git 现有 B2 Compile run `b2-20261114T074244.575840Z-compile-n8192-k8-main-default-1b077a58` 已归档对应 Main 的 TTGIR/PTX/Cubin。对应 PTX 中实际存在 `cp.async.cg.shared.global`、`ldmatrix.sync`、`mma.sync` 和 `bar.sync`；但**PTX 静态出现不能推出 SASS 动态指令数量或 Stall 来源**。
- 本次 commit 意外同时纳入两组过去 S04 source_snapshot/实验记录；后续归因应使用明确 N8192/K8 编译身份，不把历史 S04 snapshots 误认为本次 Kernel 修改。
- 后续调查动作优先使用已经归档的 Main PTX，定位 `cp.async` 及周围的同步/矩阵加载，再决定是否从本地原生 NCU 报告导出并核对 SASS；**用户要亲自阅读和归因，不由 coach 直接下结论**。

### E15 · N8192/K8 valid_count 封顶求和与 Global→Shared Instr 差异（2026-11-15）

- learner 提出有效选块数是带截断的等差/阶梯数列；核实 Selection `local_block_ids = query_ids // block_size`、`visible_block_counts=local_block_ids+1`、`counts=min(visible_block_counts,k_sel)`；本配置 `block_size=16`、`k_sel=8`、`N=8192`、`Hkv=4`。
- 每个 KV head 的 `sum_q valid_count = 16*(1+2+…+7)+(8192-112)*8=65088`；全 4 个 KV heads / CTA 集合的总迭代数 `260,352`；CTA 数 `32,768`，平均 `valid_count=7.9453125`。
- 仍按**待检验的理想化假设**每选块 K/V 各一份 `16×64×2B=2KiB`、128 threads×16B/inst 可覆盖一个 K 或 V tile、即**每块 8 warp inst**：`8×260,352=2,082,816` Global→Shared warp-instr。NCU 该类别实际 `2,607,104`，**差异精确** `524,288 = 32,768 CTAs × 16 warp-inst/CTA`，即每 CTA 正好多出 16 条等价指令；该“固定差额”是**模型与实测规律**，**不是已证实的冗余**。按32 lanes×16B/warp-inst，其附加指令名义最大载荷容量是 `16×32×16=8192B=8KiB/CTA`，但 predicated-off 的 cp.async zero-fill 不一定从 global 实际读取这些字节。
- 对应 learner 破案逻辑：先推断必要工作量，再区分 PTX/SASS 运行的已选块 K/V 搬运与预取管线的 prologue/epilogue/zero-fill、分支执行边界；只在验证同口径计数后评价开销。建议下一步检查这些正好多出的 16 warp inst/CTA 在编译控制流何处产生，并与 mask 下实际 Sector 区分，不另起无关假设。
- 教学修正：先前把 `Ksel=8` 简化最大 64 warp-inst/CTA 当硬上界是错误表述；正确上限只针对逻辑有效 Tile 的简化模型。**切勿把理论数据字节数等同于硬件 instr / requests / sectors**。

### E16 · 实测 16 Warp Instr/CTA 固定差额与 PTX 软件流水线完全闭合（2026-11-15）

- learner 第一时间独立指出“这不就对上预取了？”，coach 随后**逐段核实原始 N8192/K8 Main PTX 控制流**；之前 E15 的“可能来自预取”现已从解释性假设提升为**受 PTX 控制流和 NCU 全局计数交叉支持的具体机制**。
- **prologue** PTX 209/221/256/265 共有 4 条静态 `cp.async.cg.shared.global`，各自紧跟 `commit_group`。前两条受 `valid_count>0` 控制有效读取字节数，后两条受 `valid_count>1` 控制；`selp` 使无效部分 `src-size=0`，并非跳过整条指令；4 warps/CTA → **固定 16 warp instructions/CTA**。
- **steady-state loop** `$L__BB0_2`（PTX 385/389 起），每轮 PTX 653/663 两条 `cp.async`、每条各一 `commit_group`；前瞻读取的有效字节由 `%p17 = (iteration_index < valid_count-2)` 控制，循环结束通过 `%p31=(valid_count!=rd58)` 回跳；对有效 `valid_count>=1`，loop 执行 `valid_count` 次，每次 2 条/线程、4 warps → **每有效块 8 warp instructions**。
- 全体 Warp Instructions 模型 `ΣCTA(16 + 8*valid_count)=16×32768 + 8×260352=2,607,104`，**和 NCU Global Load→Shared Store 的 2,607,104 instructions 完全一致**。该匹配解释了 **指令工作量为何比此前简单模型多 25.17%**；不能把全部 524,288 warp inst 写成已证实的额外 Global 读取字节/DRAM 流量，因 dummy `cp.async` 的 src-size=0 会 zero-fill。
- **精确的机制是固定两轮先行预取 + 主循环每轮执行一次两轮前瞻的 `cp.async`，末尾两轮虽没有有效 K/V 仍执行 zero-fill 形式的指令**。两个额外 K/V Tile 等价的 Warp 指令开销不表示它们全部搬运了真实 K/V 数据。
- **该阶段只完成数量与机制归因，不等于根因性能判定**：需要核对 SASS 是否保留这些指令以及 stall/控制变量实验，才能说额外指令占用了多少 LSU、是否应优化。对算法有效数据和底层 requests/sectors 应分别核算。

### E17 · Shared Load Matrix / LDSM 指令账本完全闭合（2026-11-15）

- learner 明确破案逻辑：此前并**不知道**存在超额指令；是先建立预期再观察，再解释偏差。对 LDSM 也应如此，目标仍是 B2b LSU/L1TEX 指令/请求工作量，而不是预设它异常。
- 阅读当前 N8192/K8 Main 同一编译身份 PTX：唯一循环标号 `$L__BB0_2`（line 382）到回跳 line 673。每循环执行 **8 条** `ldmatrix.sync`：QK 阶段 K 2 条（411/413）、Q 4 条（415–418）、PV 阶段 P 1 条（610）、V 1 条（613）。静态 `.x4` 表示一个 Warp 协作一次取得四个矩阵片段，不能将其视为四条 Warp Instructions。
- 全 CTA 的有效迭代数（E15）=`260352`，每 CTA 4 Warps → 预期 `8×4×260352=8,331,264` Warp-level LDSM operations，与 NCU Shared Load Matrix 栏 `8,331,264` **精确吻合**。结论仅为**数量符合编译后循环结构，没有无法解释的额外 LDSM 指令数**；不能以此排除 Bank Conflict、L1TEX/LSU 资源压力及结构上可优化的重复工作。
- 下一项具体观察：源码 `q_value=tl.load` 位于 selection loop 外（PTX 132 load、141 shared store），但 Q 的四条 `ldmatrix` 位于 loop 内，故 Q 的寄存器矩阵片段每个有效 Block 重新从 Shared 读，理论关联 `4×4×260352=4,165,632`（全部 LDSM 的 50%）。**这是一条可以分析的重用机会，不是已证实冗余或可获加速**，需评估 Register Pressure/布局/Hoist 的约束及控制变量实验。

### E18 · NCU 分类别计数和 Instructions/Requests 口径审计（2026-11-15）

- learner 指出此前存在风险：不能仅因 PTX 理论值与某个 NCU 行数字相同，就称该类硬件请求/优化空间已解释。必须先建立 **PTX 指令类型 → SASS 类型 → NCU 指令计数器 → 硬件请求阶段** 的对应关系。
- 当前同一份原始 CSV 可精确辨识 **互不相同的 Warp 指令类别**：`smsp__inst_executed_op_ldgsts.sum=2,607,104` ↔ PTX `cp.async.cg.shared.global`；`smsp__inst_executed_op_ldsm.sum=8,331,264` ↔ PTX `ldmatrix.sync`；`smsp__sass_inst_executed_op_shared_ld.sum=5,210,624` ↔ PTX `ld.shared`；`smsp__sass_inst_executed_op_shared_st.sum=5,341,696` ↔ PTX `st.shared`；`smsp__sass_inst_executed_op_global_ld.sum=1,238,016` ↔ PTX `ld.global`；`smsp__sass_inst_executed_op_global_st.sum=98,304` ↔ PTX `st.global`。PTX/SASS 并非无条件一一对应；此处具体类别已有对应与计数闭合。
- **同一个 `cp.async` 的 LDGSTS 类别同时出现在 Shared Memory 的 Global Load→Shared Store 和 L1/TEX 的 Global Load→Shared Store bypass 表格中**：不是两次独立指令数量，跨表绝不能相加；普通 `ld.global` 是另一种类别，`ldmatrix` 也不是普通 `ld.shared`。
- NCU Shared Memory Memory Tables 对 SM86 明确说明每条 Shared Memory Warp 指令发出 **1 次 Shared Request**；因此 `ldmatrix` 的 8,331,264 Inst 与 Shared Matrix Request 数字相同，**不是一条额外独立证据**。真正的后续硬件工作量应研究 Wavefronts/Bank Conflicts 与 per-SASS 理想数量，不应继续重复核算 Requests=Inst。
- L1/TEX 当前报表 Global Load→Shared Store **2,607,104 Inst vs 1,984,512 Requests**；其他普通 Global Load **1,238,016 Inst=Requests**。LDGSTS 的特殊计数差异需核对对应 Tooltip/阶段，不能用普通 LDS/L1 request 恒等式生搬硬套，也不能把差值 `622,592` 直接认定为浪费/零读取。NVIDIA Guide 的 LSU 通则及特殊 `cp.async` 情形需要结合本案原始报告。
- 后续研究重点应从“能否和 PTX 静态计数吻合”过渡到“即便正确执行，是否存在结构上可消除的工作或过高的 Wavefront/Bank Conflict，以及是否真正影响时间”；Q 跨循环反复执行 LDSM 是潜在结构性复用问题，寄存器压力与布局限制尚待验证。64 registers/thread，local load/store 0，不能证明发生了 spill 或编译器放弃复用的原因。

### E19 · 当前 Best Guess 转向 B1 CTA 同步/依赖；核对 Source Stall 数据缺口（2026-11-15）

- learner 将策略收敛为证据驱动 Best Guess：`cp.async` 与 `ldmatrix` **动态 Inst 计数吻合并不等于 IO 执行成本被排除**；DRAM 带宽饱和受到削弱；B1（CTA barrier/Shared 依赖）因 Scheduler No Eligible 42.32%、Warp State Barrier=3.245999、MIO=2.649094、Short Scoreboard=2.524510（每 issued instruction 归一化）升为**下一轮首要核查分支**，B2 LSU/Shared 通路仍保留。用户特别要求“先建立破案假设与反证条件，再选择手法”，不能把每一个新可疑指标都当瓶颈。
- 复查 G2 原始 `ncu/details.txt` 与 `ncu/report.csv`：Active Warps/Scheduler=7.91，Eligible=1.55，No Eligible=42.32%，Issue Slots Busy≈57.67%，Barrier 3.245999 / MIO Throttle 2.649094 / Short Scoreboard 2.524510。以上 stall 数值**非时间百分比**，不能直接证明任一因素限制整体耗时；热 Graph ~1.839ms 与 NCU replay Duration ~3.52ms 不可直接比较。
- 已归档的 Main PTX 内层 loop `$L__BB0_2`（line 382–673）每个有效迭代**静态有 9 个 `bar.sync 0`**（lines 406,486,499,536,573,586,593,609,660），另有 `cp.async.wait_group 2`（405）；循环外有 `bar.sync` 249、676、823，结尾 `cp.async.wait_group 0`（675）。`bar.sync` 与 `wait_group` 属于不同等待契约，不可将 Barrier Stall 全部归给 `cp.async`；`launch__barrier_count=1` 是 barrier 资源计数，**非**“全 kernel 只执行一次 barrier”。
- PTX 源定位：486/499 对应 `sparse_main_experiment.py:300` 的 max reduction 协作，536/573/586 对应 line 310 的 sum reduction，593/609 为 P 写 Shared 并准备 PV dot，660 位于持续预取 K/V 两条 `cp.async` 之间。9×260352=**2,343,168 CTA 级 barrier encounter** 是静态控制流推导的工作量，不是实测 stall 次数、cycle 份额或多余同步证据。
- **证据缺口已核实**：G2 `ncu/readback.json` 的 8 个已采 section **不含 `SourceCounters`**，且 `details.txt` 明确提醒 `smsp__pcsamp_sample_count` 缺失；原始 CSV 有汇总 Stall 指标，但没有 PC/SASS 级采样定位。仓库 `ncu_section_inventory.json` 列出本机 `SourceCounters` section 可用，**仍需 learner 决定是否另做只针对单 Main Kernel 的定向采集**，不可假设现有报告能定位到是哪一条 `bar.sync` 在停。
- 下轮区分：H1 多个 CTA 内 barrier 本身/必需跨 warp 阶段频繁导致就绪不足；H2 barrier 所见等待是前序 Shared/MIO/不同 warp 速度不一致造成，barrier 是等待暴露点而非根本成因。下一份高信息量证据是 SourceCounters/PC-sampled stall 分布及 barrier 前生产者代码，先验证采集口径，再考虑改变协作结构。避免凭静态 9 barrier/loop 或 3.25 stall 直接归因、删除 barrier 或提出优化效果数值。

### E20 · SourceCounters 补采失败：Python 环境问题，不是同步指标（2026-11-15）

- learner/Codex 提交并推送失败现场，run `manual_sync_source_20261115T113129Z`，Git commit `c41e1be8d3c6774c729c5bcaec52a5bd4abd9807`。目标仍为 A4000/SM86、Main N8192/K8，采集命令使用 `--section SourceCounters --section LaunchStats`、原 G2 的单 kernel 过滤/Replay/时钟缓存等设置。
- **实核原始文件**：`runs/p3_c04_s05_performance/b2_evidence/manual_sync_source_20261115T113129Z/ncu.log` 在 `gpu_target.py:38 import torch` 处报 `ModuleNotFoundError: No module named 'torch'`，NCU application exit code **1**。原始 `ncu/readback.json` 将 collection 标为 `FAILED`，所有 PC Sampling 值为 `null`/`MISSING`，未生成 `report.ncu-rep` 等导出。**Kernel 尚未启动；没有任何可用于同步归因的新性能数据**。
- 这是 **实验环境就绪性** 的 blocker，不是 `SourceCounters` 指标不可用，更不能得出 Barrier Stall 为零或同步不重要。未自动重试，保留原失败目录不可覆盖。
- **2026-11-15 复核命令差异**：失败 run 的 `command.txt` 实际使用 `/home/ziang/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12`（uv 基础 Python），而此前 G2 **成功**的 `command.txt` 使用仓库 `.venv/bin/python`。即使 G2 日志中操作系统解析的进程可执行文件显示 uv Python 路径，也不能据此认定 Python 的虚拟环境 `sys.prefix`、`site-packages` 一致。**首先怀疑错误解释器，而不是证明 `.venv` 缺 torch**。下次先用 `.venv/bin/python -c 'import sys,torch; print(sys.executable, sys.prefix, torch.__version__)'` 等只读预检核对真正运行环境和依赖；若通过，再由 learner 决定授权 Codex 以新 run_id 单次重试并保存原文；预检失败时停下，不擅自安装包或重试。除非明确授权，不自动运行/推送第二次 GPU 采集。
- 成功采集后才进入 learner 亲自读 `SourceCounters`/SASS 中 Barrier、Short Scoreboard、MIO Stall 的样本分布，检查同步点与前序 producer 的竞争解释；采样数量不是精准耗时。

## 3. 案件恢复卡：B1 同步/依赖（截至 2026-11-15）

**核心现象**：A4000 Main N8192/K8 热 Graph ~1.839 ms；Scheduler No Eligible 42.32%。DRAM 峰值利用 ~19.8%，不支持显存带宽饱和；LDGSTS 与 LDSM 的动态指令**数量**和 PTX 控制流闭合，但这**不排除** Shared/MIO 服务成本、重复工作或指令依赖。

**learner 已确定的方向**：优先查同步/依赖，保留片上 IO 压力作为竞争解释。已有汇总 Barrier≈3.246、MIO≈2.649、Short Scoreboard≈2.525（均非时间百分比）；PTX 每个有效 Block 迭代静态有 9 个 `bar.sync`，但没有证明谁导致耗时。

**下一层要区分**：H1 频繁 CTA 同步/跨 Warp 协作本身影响就绪；H2 之前的 Shared/MIO/其他生产者工作让部分 Warp 晚到，同步只是观察等待的位置。希望通过 PC/SASS Stall Sampling 定位热点，仍需再用代码路径和必要对照验证因果关系。

**当前真实 blocker**：`manual_sync_source_20261115T113129Z` exit 1；实际命令使用 uv 基础 Python 而非 G2 成功时的 `.venv/bin/python`，该解释器无法导入 `torch`。应先验证 `.venv` 的依赖是否仍可用。无 `ncu-rep`、无 PC 样本，**本次未产生新的性能证据**。下一步先修复/核查运行解释器，必要时重新采集 SourceCounters。新采集应保持相同 Kernel 和配置、独立目录、原样归档；先做可用环境预检，再由 learner 授权 Codex 执行。

**教学方式**：完整分析链由 learner 逐步掌握；coach 依真实卡点补机制解释、指标口径、证据选择方法或 GUI/CLI 导航。详见 [CUDA 调查手册](../CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md)。本记录保存案情，不复制教学协议。

## 4. 本案留下的两个关键教学教训

- **计数闭合不是性能归因**：已解释 `cp.async`、`ldmatrix` 的动态数量，不等于证明其执行高效；实际 Inst、Request、Wavefront、Stall 需分别按计量合同解释。发现不闭合时由 learner 从原始 Tooltip/源码建立证据，而不是 coach 强行补出故事。
- **保留 learner 的调查主导权**：这次最有效的环节是 learner 自己提出「选块数→预期指令→比较 NCU→推测预取→读 PTX 核实」，并在 L1/L2 统计口径不一致时坚持查 Tooltip。coach 的偏差是过早宣称解释完成、被新显眼指标带偏、提前宣布潜在根因，或反过来只给字段让 learner 自己猜。日后按需教学，下一步永远从**现象/Best Guess 与新证据的信息增量**推出，而非机械扫表。详细流程不在本案重复，统一以 [CUDA 调查手册](../CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md) 为准。

## 5. 原始材料

- [理论模型与六配置对照](../../course_context/courses/phase3/C04/S05_THEORETICAL_WORK_AND_HEADROOM.md)
- [Stage B 六配置 Benchmark Review](../../course_context/courses/phase3/C04/S05_B8_N8192_K32_BENCHMARK_REVIEW.md)
- B2 NCU Main N8192/K8：`runs/p3_c04_s05_performance/b2_evidence/b2-20261114T074403.507970Z-ncu-n8192-k8-main-default-90709b8d/ncu/`（仓库根目录相对路径；`report.ncu-rep`、`report.csv`、`details.txt`）。
- NCU 为 Profiler replay，热 Graph Event 为另一测量方式，**两者时长不能直接比较**。

**未完成**：B1 同步/依赖的 PC 级采集与因果归因、其他待验证的 B2 代价、控制变量实验、最终主导瓶颈判定、S05/C04 Gate。最近一次 SourceCounters 采集因 Python 环境失败，不能计入性能证据。
