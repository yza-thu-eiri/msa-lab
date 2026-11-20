# P3-C01 关闭与后续交接

**原始交接日期：2026-10-31；关闭日期：2026-11-01**

**目标分支：** `learn/phase3`

**原收口状态（2026-11-01）：** P3-C01 Gate 已通过并关闭；当时 C02 为 `planned_not_active`。本文件现为关闭与恢复入口；动态进度唯一 authority 是 [CURRENT_STATE](../../../CURRENT_STATE.md)。

## 关闭结论

- S01–S09 理论、Reduction/Scan 代码追踪、结果所有权、同步范围和分层性能账本已完成当前章节学习。
- RTX A4000 上完成连续/stride32 最小访存对照；两个 kernel 分别通过语义 Reference，且 raw run `20261031_215115_6701` 以 exit code 0 完成。
- 独立复核确认：L1 sectors/request 为 `4/32`，stride32 的 L1 sector lookup hit 为 `87.5%`，两者 L2 read sectors 和 DRAM read bytes 基本相同；Event median 为 `0.688128/0.697120 ms`。
- 历史 P1-C05 Reference trace 用于说明 Host-driven tiny kernels、DtoH 与同步的完整 callable 成本；未与本次单 kernel Event/ncu duration 做跨边界减法。
- 证据详情：[P3-C01 coalescing evidence](../../../../../evidence/p3_c01_coalescing_ncu.md)；真实学习难点：[C01 learner notes](../../../../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)；**跨 GPT/Codex 的长期复习入口**：[C01 联合章节总结](../../../../learning/phase3/C01_CS149_GUIDED/06_CHAPTER_REVIEW.md)。

本章不证明完整 attention K/V 访问会有相同 cache reuse，不证明 production sparse kernel 性能，也不把当场理解写成跨周保持。原收口时 raw runs 在 Git 忽略的本地 `runs/` 中，尚未自动远程备份。

**2026-11-20 dated update**：R4 在固定正式 ref 读到 [20261031_215115_6701 raw run](https://github.com/yza-thu-eiri/msa-lab/tree/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/p3_c01_coalescing/20261031_215115_6701) 的 event.log、ncu_contiguous.log、ncu_stride32.log 和 status.txt，已有中位数/L1-L2-DRAM 证据边界不变；不宣称全量 runs 或 P1 Chrome trace 已远端归档。原根目录实验记录现归位至本章 [findings](findings.md) / [progress](progress.md)，原字节保留，为已关闭章历史而非当前任务。

## 实验前交接（历史记录）

## Codex 接手先做

1. 在本地检查 `git branch --show-current`、`git status --short`、与 `origin/learn/phase3` 的同步状态。**先保留和核对任何本地未提交修改**，不要无提示 reset、checkout、覆盖 learner 工作；分支不匹配时按 `AGENTS.md` 停止并报告。
2. 阅读根目录 `AGENTS.md`、`docs/course_context/CURRENT_STATE.md`、`docs/learning/COACHING_PROTOCOL.md`、[本章 TASK](TASK.md)、[S01–S09 课程索引](../../../../learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md)、[learner notes](../../../../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)，按需查正式教学讲义和现有测试。
3. 明确自身角色：**本地教学导师 + 设备实验执行者**，不是仅替网页端跑一遍脚本；与 learner 一起完成机制预测→最小代码阅读/patch→本地 GPU 运行→真实数据解释→Gate review。不能把教材已经讲解的内容重新用大量抽象理论讲一遍，也不能代替 learner 完成属于其学习目标的核心实现。

## 网页端已学且有当场理解反馈

- Work/Span、GPU Grid/Block/Warp/SM、Coalescing、Shared Memory、Barrier、Reduction/Scan；Hillis–Steele/Blelloch 的区别与时间成本拆账。
- S09：Dense/Sparse FLOPs 与端到端时间不等价；Fusion 省掉中间搬运/launch，却可能增加 Register Pressure、改变 ILP/TLP、Occupancy 和 Spilling；编译器负责寄存器分配，SM 负责资源驻留。
- CPU Wall Time（同步/非同步）、GPU CUDA Event（Event 入队，GPU 执行时记录设备时间戳）、Profiler（CPU/GPU Timeline vs Kernel 内部指标）三种时间语义。Event 的两时间戳差可能包含设备空隙，不能直接当作每个 Kernel Self Time 之和。
- 用户已主动指出 P1-C05 gathered Reference 的高风险结构：DtoH/同步过多、数千 tiny kernels，应先调查 Host-driven 调度组织，而不是马上优化 Main MM。
- **具体难点及修正后的心智模型**，以 [学习者笔记](../../../../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) 为准。所有“理解”仅代表当场解释接受，尚不证明跨周独立恢复或实现能力。

## 现有真实数据（不要把它写成这次新实验）

- [P1-C05 GPU Facts](../../../../../evidence/p1_c05_gpu_facts.md)：RTX A4000 / SM86、FP32、`B=1,N=128,Hq=8,Hkv=2,D=64`、Ksel=2；gathered 主 QK/PV FLOPs 比 masked-dense 少 2.65×，但完整 callable Event 中位数 gathered 229.488ms vs optimized Dense SDPA 0.060ms；分别仅 2 samples，**不能作为 production sparse 性能证明**。
- 旧 profiler：gathered 7189 GPU kernels，1283 DtoH，1283 `cudaStreamSynchronize`；GPU kernel 累计约 18.6ms、annotation span 约 332.4ms，是**结构诊断**，不能与单独 Event benchmark 相减。原始表：`evidence/profiler_tables/minimal_self_time_tables.txt`。
- Chrome trace JSON 在本地 `evidence/profiler_traces/`，已被 Git 忽略；缺失时可利用现有 `benchmarks/reference/benchmark_forward.py` 复现，**不是新章必须全面重跑的任务**。P1 correctness Reference 保持只读。

## 下一工作：最小连续/跨步访存实验

先检查本地 PyTorch/CUDA、GPU、`nvcc` 与 `ncu`/Profiler 可用性；不要假定外部工具都已安装。保持最小工程改动。

- **同一输入数据和输出合同**：建议用多个 32×32 float32 tile，两个读地址映射：`src = base + row*32+col` 与 `src = base + col*32+row`，Lane 0..31 的访问分别连续和 stride32；`y[tid]` 始终连续写。两个版本输出的**元素排列不同**，分别与其语义 Reference 校验，不能直接 assert 两个 `y` 完全相同。
- **理论预测**：对齐且一 Warp 32 Lane×4B 时，连续 load 常涉及 4 个 32B sector，stride32 load 常涉及 32 个 32B sector。L1 sectors/request 的预测比可达 8×；不是 DRAM traffic 或 kernel latency 必然 8×。
- **运行证据**：预热后 CUDA Event 多次取样，报告输入形状/size、Block 配置、dtype、设备、toolkit、计时边界和原始样本/合理统计；用 Nsight Compute（如果工具及权限允许）观察 global load sectors/request 与 Cache/DRAM 指标。必要时控制数据规模区分 Warm Cache 和内存带宽；勿使用被编译器消去的 Load 或不公平的地址范围。
- **归因讨论**：比较 sector 请求效率、L1/L2 命中、HBM/DRAM 字节与设备时间的差异，解释缓存复用和并发可能掩盖事务放大。不可把未经运行的假设数填成实测。
- **完成标准**：至少一次正确的连续/跨步访存对照，结合已有 Reference/Profiler 证据，解释 Kernel/Forward/Host 三种测量范围，并与 learner 一起完成 [C01 TASK](TASK.md) 的相关 Gate 检查。环境不支持 `ncu` 时可提供其他可信的观测或明确未满足的指标，不要为了通过 Gate 虚构数据。

## 边界与交接完成条件

- **不修改 P1/P2 冻结代码、不重开 Router 拟合、不跨入 C02 Triton**。
- 不为一次实验搭大框架，不按每个问题改课程表；只在实质性知识错误时改正式讲义。
- Codex 可在授权范围内执行设备命令、协助小步 patch 和记录证据。遵守 `AGENTS.md` 的 learner-owned source 与 Git 权限边界。
- 在本地证据完成、learner 确认后：把真实实验结果归档至合适的 evidence/章节记录，更新 [learner notes](../../../../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) 的实测结论和剩余薄弱点，再进行 Chapter Gate / Handoff 与动态状态的完成标记。**之前不存在的实测数据不能倒填；网页端总结不等于 Gate 通过。**
