# P3-C05 · Progress

## 2026-11-19 · S00

learner 已确认 C05 备课方案并要求在新窗口正式启动。准备 TASK、S01 Start Card、task_plan/findings/progress；C04 Gate 与 baseline 保持冻结。未激活 S01，未生成/修改核心代码、未运行 GPU/Profiler、未开展官方实现对照。实际启动与后续进度以 CURRENT_STATE 和真实学习证据为准。

## 2026-11-19 · S01 正式启动

learner 在独立网页对话明确授权激活 S01；启动前核对 learn/phase3 与备课提交 c0928d53bac38d73f98d4e85ca59cb1f4666b1ab 一致，CURRENT_STATE 已更新。恢复 C04 冻结基线与教学合同；进入普通 Triton 物理控制机制教学。尚未形成 learner 复用设计、未修改核心源码、未运行 GPU 或编译实验，S02 未启动。


## 2026-11-22 · S01 教学路线修订

- 重新核对 `learn/phase3` 最新正式合同、`uv.lock` 与 Triton v3.6.0 官方源码。确认本仓库版本含 Gluon 的显式 Layout、Ampere `mma_v2` 和 Ampere `async_copy` 接口；A4000/SM86 与该 Ampere 路径匹配。
- 根据 learner 反馈修订 C05 TASK 与 S01 Start Card：Triton 负责高层任务/Shape/CTA 表达；需要显式布局、MMA Operand、Shared Memory/异步数据移动时使用 Gluon；不把普通 Triton 间接影响当成替代方案；CUDA/CuTe 延后到 Gluon 表达能力不足的真实需求。
- 同步 CURRENT_STATE、task_plan、findings。本次只修改教学合同与记录；未修改 learner-owned Kernel、未本机 import/compile Gluon、未运行 GPU/Profiler，未形成 GQA 设计，S01 仍 active，S02 未启动。


## 2026-11-22 · S01-C：Shared Memory Descriptor 与 Async Buffer 生命周期续学停点

本条记录本轮实际对话推进，不代表 C 阶段或 S01 完成。

- **Shared Memory Descriptor 对象模型**：已解释 smem_layout 负责逻辑坐标到 Shared Memory 地址的布局映射；gl.allocate_shared_memory(dtype, shape, layout) 分配 Shared Memory 并返回 descriptor；.store(distributed_tensor) 将分布式 Tensor 的值写入该区域；.load(target_layout) 从该区域读取并返回具有指定 Distributed Layout 的 Tensor；.index(...) 取得子区域 descriptor。learner 明确表示已理解。
- **指针类比的边界**：a_smem 可以类比 pointer-like handle，但不是裸地址/普通指针；descriptor 还携带 dtype、shape、layout 等编译期信息。它不是数据本身，.load() 的结果 Tensor 才是读取后的值。
- **三种布局的区分**：源 Tensor 的 BlockedLayout 决定原始 Thread Ownership；SharedLayout 决定 Shared Memory 中的地址组织；DotOperandLayout 决定读取后 MMA Operand 的分布约束。store -> Shared -> load(target_layout) 是一次显式的存储与 Ownership 转换路径。
- **Async Copy 机制的会话确认**：此前已讨论 ring-buffer 的 producer/consumer slot 对齐、commit_group 的提交与完成区别、wait_group 的 Producer→Consumer 就绪依赖，以及 Consumer 完成后才能释放/覆盖 buffer 的独立依赖。learner 已确认：每次都立即等待会保留正确性但失去异步重叠；Fill/Prologue 处理初始填充，Steady State 承担重复流水过程，Drain/Epilogue 处理收尾。
- **当前停点**：停在 Shared Memory Descriptor 的基础对象模型。下一轮从 Triton 3.6.0 的实际 Gluon 示例出发，追踪 .store() / .load(DotOperandLayout) 到 mma_v2 的数据路径和 Ownership 转换，再结合实际 IR 讨论循环外/循环内定义与 SSA/Live Range。不得从头重讲已理解的 Layout、Buffer 与 Pipeline 基础。
- **证据边界**：以上为 API/机制教学与对话理解记录；本轮没有在 learner 本机 import/compile Gluon，没有采集新的 TTGIR/PTX/SASS，没有运行 GPU/Profiler。不能据此声称具体 ldmatrix lowering、物理寄存器分配或性能结果已被本机验证。未形成 GQA 复用设计，未修改目标 Kernel，S02 未启动。


## 2026-11-23 · S01-B/C/D 教学续讲与理解反馈

- 从官方 Triton 3.6.0 源码核对 shared_memory_descriptor 的 allocate(value)、.load(DotOperandLayout)、mma_v2 的 Layout 要求，并以旧 C04 TTGIR 的循环内 Q local_load 为真实锚点；未运行新编译。
- Learner 提出四个具体概念问题：Global 线性 offset、Thread Ownership 的目的、Global Store 是否应转成 Global Layout、DistributedLayout 与 Ownership 的关系。澄清 Global Pointer/Stride、DistributedLayout、SharedLayout 三种映射；讲授 Coalescing（32 Lane 连续/跨行访问的 32B Sector 示例）。
- Learner 提出 Consumer-driven Layout 决策：结果直接在寄存器消费可免转换；跨 Thread/Warp 需考虑通信。补正：跨线程交换不一定必须存入 Global。
- 教学独立 matmul 例子展示循环外/内 DotOperand Load 的 SSA Value、Live Range、LICM 与 Spill/Occupancy 反作用。Learner 自主预测 LDSM 减少但变慢的首要候选是 Spill 或并行度降低；又提出寄存器余量大时更值得尝试复用。校准余量需核对编译资源和驻留阈值。
- D 阶段以独立 8 次 A@B_i 例子讲解 CTA 内复用换取 CTA 间并行度的可能代价，以及数学复用、Shared/Register 复用、Cache 复用与 DRAM 的区别；建立抽象选型和可证伪成本账。
- **下次停点**：必要 A–D 机制已讲授，开始 S01 learner-led GQA 复用对照的独立分析/设计；不预填组织方案。学习内容见 docs/learning/phase3/C05_LEARNER_NOTES.md。没有新 GPU 实验/优化实现，也不代表 learner 的独立工程设计已经通过验证。


## 2026-11-23 · S01 自主 GQA 低复用对照首轮构思（待审查）

Learner 听到“较低组内复用”后，自主提出一个明确对照：C04 当前 CTA owner 为 (b,qtoken,hkv)，若改成 (b,qtoken,hq)，每 CTA 计算一个 Query Head、通过 hkv = hq // G 指向原来对应的 K/V；原先 G 个 Query Heads 在一个 CTA 内共享选块与 K/V，现在分别由 G 个 CTA 读取。Learner 预测：CTA 数量按 G 增加、并行机会增加；K/V Global Load 请求可能重复但 L2 可能命中；每 CTA Shared/状态占用可能下降；同时提出“编译器优化后差别可能不大”的待检验观点。

导师当轮校准：
- L2 命中无法仅凭地址重复保证，Logical Global Load、Cache 命中与 DRAM Read 必须分开计数。
- 每 CTA Shared Memory 分配/寄存器状态可能减少，不代表总体 Shared Traffic 下降。
- 保持 C04 M16 MMA Tile、真实 G 较小的情况下，把一组 Q Heads 拆成 G 个 CTA 可能带来更多 padding/名义 MMA 工作量；不能默认编译器消除无效 MMA 行。
- 这是由 Learner 提出的初步组织假设，尚未确认实现 Tile、编译资源、公平比较和实测收益。下轮继续追问：C04 当前 CTA 数量是否已足以填满设备？额外 CTA 对并行机会是否真正有价值？
- 未修改 Kernel、未运行 compile/GPU；S01 尚未验收，S02 未启动。


## 2026-11-23 · S01 对不充分证据下的并行瓶颈判断的教学纠偏

- 导师曾让 Learner 在只提出 CTA-level lower-reuse 草案后判断 C04 原有并行度是否为性能瓶颈。Learner 正确指出：仅凭当前任务划分及现有材料不足以断定是否为瓶颈，不能要求先猜结论。
- 纠偏原则：将能从架构推导的变化（CTA grid: B*N*Hkv -> B*N*Hq，倍率 G；CTA 间同组 K/V 访问请求可能重复；每 CTA 处理的 head 数下降）与需要编译/NCU/计时验证的现象（L2 hit/DRAM 流量、资源和 occupancy、有效/名义 MMA、eligible warps、总性能）分开。
- Lower-reuse 方案首先是复用因果对照，不需要证明它能加速才能成立；不要把“C04 是否存在并行瓶颈”当成纸面设计的先决口头考题。
- 下一轮在 Learner 现有 (b,qtoken,hq) 提案基础上进入语义 parity、Padding/MMA 公平性及最小可证伪指标设计，保留架构与实现 owner 在 Learner；不开展 S02、GPU 或 Kernel 修改。


## 2026-11-23 · S01 主动结构优化候选排序：先 Q Fragment 重复加载，Stall 后置

Learner 明确决定：先设计 C04 中 Q Shared→DotOperand 的重复加载问题，后续再调查可能存在更大收益的 Stall/同步问题；不能把后一项的性能收益作为已证事实。

恢复真实源与证据：
- C04 learner-owned Triton kernel 的 Q tl.load 位于 selected-block 循环之前。
- 原代表性 TTGIR：tt.load Q -> ttg.local_alloc Q 在循环外，ttg.local_load %q_value_39 -> #ttg.dot_op(opIdx=0) 在循环体内；随后 QK tt.dot。此为已有编译证据，不是新 Gluon 编译或新实验。
- 当前设计问题是如何让同一 Q DotOperand Fragment 在所需迭代间保持可复用，避免该 Shared→Register Operand Load 被重复执行；不改变数学语义、CTA Ownership、Tile、K/V/Online Softmax/输出合同。
- 待 learner 主导选择表达路径：继续普通 Triton 的自动 Operand Lowering，或使用 Gluon 3.6.0 显式 Shared Descriptor + load(DotOperandLayout) + mma_v2。第二者可能引入更大移植及物理混杂；不应仅比较最终延迟而没有 IR/指令资源证据。
- 验证目标：Q local_load/LDSM 的真实降低、SSA/物理寄存器/Spill/资源反作用，以及其他 Lowering 变化；性能结论后置。尚未敲定实施方案，未修改/运行 Kernel，S01 保持 active，S02 不启动。


## 2026-11-23 · S01 learner 反馈教学负担过重，导师完成结构化复盘

learner 反映 S01 学得异常费力、主线混乱。对照 TASK、Start Card、实际学习反馈，导师确认主要额外负担来自重复解释、反复制造伪决策、要求无证据性能猜测，以及在 GQA lower-reuse、Q Fragment、Stall 三条主线间频繁切换；加上本节仅理论尚未实践，缺少即时编译/运行反馈。已将完整教学反思与后续纠偏写入 docs/learning/phase3/C05_LEARNER_NOTES.md。

本轮仅复盘和更新学习记录；A–D 主要机制已讲授但未独立实践验证；Q Gluon 两对照计划尚未编码/运行；GQA matched lower-reuse 对照未冻结；S01 仍 active，不自动激活 S02。


## 2026-11-23 · S01 收口、S02 正式启动（learner 指示）

- Learner 明确要求整理 S01、尽快完成收尾并进入 S02。按 S01_START_CARD、TASK、实际对话和已有 C04 证据完成 S01_REVIEW.md，保留已讲授与尚未独立编程的界限。
- 设计现状：Q 生命周期方向明确，Gluon 完整 Main 的同路径 Q Shared->DotOperand 循环内/外比较；旧 Triton C04 仅外部基线。GQA lower-reuse 初步方案由 learner 提出每 CTA (b,qtoken,hq)，尚未冻结单行 M Tile/名义 MMA 公平实施方式，作为 S02 中需要基于代码解决的约束，不作为 S01 继续反复口头考查的理由。
- S01 机制教学与可证伪的纸面比较已具备进入实践的条件。未完成独立 Gluon 编程/编译/GPU 验证，不能据此宣称 C05 Gate 或 S02 已完成；GQA matched 实验仍为 C05 必做项。
- S02_START_CARD.md 已建立；CURRENT_STATE 将 S02 作为当前活动单元。下次直接由 learner 自主组织 C05 新源码路径/计算数据流并亲手实现，导师提供 API 最小例和实质 Review；未经本轮授权不代跑或改 learner-owned Kernel。Stall/同步专项后置。

## 2026-11-23 · S02 三套 Gluon 实现、运行与证据收口

- 环境/提交边界：`learn/phase3`，Triton 3.6.0 / A4000 SM86（来自 learner 的原始运行日志）。辅助提供完整 Gluon Baseline（commit `26b4304`）；learner 将 Q Operand `local_load` 从 loop 内外移形成 Hoisted（commit `300a38e`），随后编写低复用 CTA=(b,qtoken,hq) 关键映射、Mask 与独立 IR 输出（commit `d0d6c33`）。本轮 learner 亲自运行、上传日志与 TTGIR/PTX；导师远端只读核验，没有代跑 GPU。
- 正确性：`evidence/{baseline,q_hoisted,low_reuse}/{n34,n256}.log` 共六份报告 `gluon_sparse_main_status=PASS`，O/LSE mismatch 全为 0，`oracles_o/lse` 两份独立 Reference 也一致。固定 `n34` G=2 / `n256` G=8；精度和覆盖范围不得外推。
- Q 生命周期证据：Baseline n34/n256 TTGIR 的 Q `ttg.local_load` 在 `scf.for` 内；Hoisted 在外；PTX 四条 Q `ldmatrix` 实际移动到 loop 之前。编译资源 Baseline 124/124 regs/thread，Hoisted 121/118；无 Spill，Shared 4096 B。
- Low-Reuse：Grid `B*N*Hq`，`hkv_id=hq_id//G`；meta/K/V 使用 hkv，Q/O/LSE 每 CTA 只写一个 hq；n34/n256 Oracle PASS。其 regs/thread 125/127，0 spills，Shared 4096 B。TTGIR/PTX 维持名义 M16 与循环 QK/PV 计算；低复用 CTA 数相对高复用增长 2x/8x。
- Learner 代码纠错发生在本轮：最初将 `hkv_id` 误写为 `hq_id%G`、将 `hq_ids` 写成 `G+qm`，导师 Review 后由 learner 修正为 `hq_id//G` 与 `hq_id+qm`；同时识别 `qm<G` 的 CTA 内 M Padding/Ownership 语义，与全局 `Hq` 不同。此为具体 Tensor/Index 合同疏漏，不泛化为不懂 GQA。
- Git 中已归档三套源码、六份运行日志、三套各 n34/n256 的 TTGIR/PTX。未保存新版本 SASS、真实性能/NCU 计数；不标记 Benchmark 通过或优化加速。
- [S02 Review](S02_REVIEW.md) 记录本轮真实产物、物理变化、混杂/限制、实现责任与 S03 恢复入口。**S02 当前实现/正确性与主要编译证据复核收口；C05 Gate 未验收，S03 尚未激活。**

## 2026-11-23 · S03 正式激活（本轮仅教学文档/状态维护）

- 在独立对话收到 learner 的明确启动授权，远端 `learn/phase3` 在写入前确认 HEAD=`0079c1d16d676129c7c87eeccbc817fdc112a9af`，并依次恢复 `AGENTS.md`、`CURRENT_STATE.md`、`COACHING_PROTOCOL.md`、C05 `TASK.md` 与 `S02_REVIEW.md`，再读取 C05 planning、Learner Notes、真实 Gluon Baseline/Hoisted 关键源码和原始 n256 日志、C04 单对象 benchmark protocol 及 CUDA investigation playbook。
- 建立 [S03 Start Card](S03_START_CARD.md)，将 CURRENT_STATE 的 active_task/status 指向 S03，并归档本条启动记录与初始假设。S02 Review 是历史收口事实，不因状态推进而覆写；C04/Reference 不变。
- **执行与证据边界**：本次通过远端 GitHub 文档接口维护仓库（不是 learner 本地 checkout 工作目录）；未改 learner-owned Kernel、未在本地/远端代跑 GPU、Profiler、Benchmark、编译或测试，尚无 S03 时延与吞吐证据，Milestone A / Chapter Gate 未通过。第一轮教学针对“Q `ldmatrix` 路径减少为何不必然减小 Kernel wall time”；后续由 learner 自主提出可证伪假设和最窄实验。

## 2026-11-24 · S03 benchmark harness 已实现并提交，待 learner 本地执行

- Learner 选择 Delay-first（SASS/NCU 用于后续解释），主动提出稳定锁频、variant 间 cache 清洗、共同测量接口；已澄清 eviction 后 warmup 仍是 hot 测量，锁频不替代平衡顺序和漂移检查。曾把 Index 与 Sparse Main 的 Ksel 作用混淆，随后自行纠正：N 放大全局 CTA 数及 Load 总量，实际选块数放大每 CTA 的 QK/PV 等循环次数，Q 可准备一次；总工作量增加不必然增加瞬时争用。
- learner 明确授权将机械 benchmark 接口直接实现并推送。新增 [S03 benchmark](../../../../../runs/p3_c05_s03_reuse_performance/README.md) 的 benchmark_reuse.py、run_s03.sh、README.md；直接调用既有 JIT Kernel，同址预分配、单节点 Graph、ABBA/BAAB、Event 摊销、逐 block 原始数据、可选 eviction_attempt/IR/显式 run-only push。复用 C04 n256 Fixture/双 Oracle/Cache helper 与计时、selected-row 验证机制；独立构造 N4096/K2、K8 synthetic metadata，K8 support 包含 K2，同 N 的 Q/K/V seed 和生成顺序一致，不声称真实 routing。
- 第一动作：本地 n256k2/q smoke，通过且审查原始日志后再正式热计时；必要时推进 N4096 候选与 GQA 对照。已静态核对现有源码接口；未在 learner 环境执行语法检查、GPU/Profiler 或 benchmark，无新实测正确性/时延数据。runner 先执行 bash -n、py_compile、CPU-only plan-only，失败即停止。
- learner 亲自运行、读取 samples.csv / blocks.json / paired_cycles.json 和正确性/资源证据，先解释再由 coach 审核。S03 active，Milestone A 未验收；未修改 learner-owned Kernel、未激活 S04/S05/Gate。

## 2026-11-24 · S03 首轮 n256k2/q 实测与后续调查方向

- Learner 亲自运行并推送 smoke 与正式 benchmark，远端 HEAD a0e705d5ab71c7ddef23321f7ae77b9c679f35c8。原始目录 runs/p3_c05_s03_reuse_performance/run_20261124T030336Z_jyokkDhg（smoke）和 run_20261124T030741Z_1QlxzCsq（正式）。退出码均为 0；双 Oracle、direct/graph O/LSE、全量 pair parity、每 Graph 1 node 全通过；pair O/LSE 最大绝对差均 0；输入 hash 一致。正式 ABBA/BAAB/ABBA 240 Event 样本，16 MiB eviction attempt 后逐 block warmup，测量口径为 hot amortized replay。
- 三轮 A/B block median 均值（us）分别为 26.440/26.030、26.347/26.312、26.642/26.214；观测时延下降 1.55%、0.13%、1.61%，跨轮均值 26.477/26.185（约 1.10%）。Baseline 单轮最大漂移 1.40%；各 block 结束 SM clock 1620–1800 MHz、温度 40→60 C；未确认锁频。故目前只记探索性小幅趋势，不确认稳定收益或因果。124→118 regs/thread、0 spill、4096 B shared/CTA；理论 Q PTX 路径削减 7936→4096，非 SASS 动态计数。
- Learner 反馈优先扩大规模，并指出 SASS/NCU 很难直接换算成时间收益；coach 同意保持 Delay-first、尽可能控制频率，再按现象选择窄诊断。下一候选 n4096k2/q（新 fixture 先 smoke），之后根据结果考察 n4096k8/q；不强制为了 1% 趋势重测 n256。锁频由 learner 在设备许可且支持时操作、记录并恢复，不能用设备快照证明全程稳定。不同频率条件不得直接作规模效应归因。
- S03 仍 active；尚无大规模或 High/Low 实测、SASS/NCU 因果结论。未修改 learner-owned Kernel，未代跑、未启动后续章节。

## 2026-11-24 · N4096/K2 Q 对照：锁频控制与小幅时延趋势

- learner 本地 n4096k2/q smoke 终端报告 PASS，归档时网络失败；随后两次正式 run 已在远端回读核验（HEAD 0327e17f9ebd02c1c26214d39983f6d63eb1f9f9）：run_20261124T032816Z_415Vn8lg（1500 MHz 目标）、run_20261124T033128Z_fy4NPnbv（1200 MHz 目标）。两次 exit=0、240 Event samples、相同输入 hash、36 query-group spot（所有 heads）及全量 pair O/LSE parity PASS；16384 CTA、124→118 regs/thread、0 spill、4096 B shared、各 Graph 1 node。
- learner 在 Windows 宿主机管理员 PowerShell 设置锁频；1500 MHz 连续监控出现降至1365 MHz、功耗接近140 W，功耗限制为竞争解释而非已确认 clock-event reason。改为1200 MHz 后 learner 报告稳定，正式 run 所有 block 前后 SM 快照1200、memory6500 MHz，负载后快照104.11–108.55 W，温度57–67 C。1500 MHz run 有降频，不能与1200直接归因于优化或纯规模变化。
- 1500 run 跨轮均值 A/B=439.316/429.924 us（2.14%）；1200 run=521.310/519.134 us（0.417%），三轮时延下降0.610%/0.283%/0.359%，最大轮内中位数漂移 A/B=0.129%/0.118%。两种频率结果不混合；1200 条件下小幅一致趋势，仍有 P90 长尾（部分约563–571 us），不宣称精确稳定加速或因果。理论 Q PTX 路径削减65280，非实测 SASS 动态计数。
- 下一步保持1200 MHz 目标和相同测量合同，n4096k8/q smoke 后计时；先由 learner 解读 K2/K8 相对收益，再决定最窄 SASS/NCU 调查。未修改代码、未代跑、未启动其他章节或 Gate。

## 2026-11-24 · N4096/K8 Q 对照：显著时延收益，物理归因待查

- learner 亲自运行 K8 smoke（run_20261124T033426Z_J5UIekEl）与正式计时（run_20261124T033510Z_T2DUkyaC），远端回读 HEAD 7003741f455d5c5d217146fe7887d0683ec8b7fe；两者 exit=0，44 query-group spot/all heads、全量 pair O/LSE parity（max abs=0）及每 Graph 1 node PASS。K2 与 K8 Q/K/V hash 完全相同。K8 16384 CTA、129280 high loop iterations（valid_count 1–7 各64、8 为15936）；124→118 regs/thread，0 spill、4096 B shared/CTA，与 K2 相同。
- 正式热计时 240 samples，ABBA/BAAB/ABBA，16 MiB eviction attempt 后逐 block warmup；各 block 前后 SM/memory clock 快照1200/6500 MHz，负载后功耗103.15–108.30 W、温度57–69 C。三轮 A/B block median 均值(us) 1578.463/1432.346、1547.213/1422.925、1566.458/1443.448；时延下降9.257%/8.033%/7.853%，跨轮均值1564.045/1432.906（8.385%，131.139 us）。最大轮内中位数漂移2.878%；仍有长尾，不能宣称精确普适加速。
- 同为1200 MHz 的 K2 对照521.310/519.134 us（0.417%，2.176 us）；K8 的理论 Q PTX 路径削减451584，相较 K2 的65280 增长6.92倍，观测绝对时延差增长约60倍，但 K2 差很小、倍数不宜作精确结论。按现有证据可确认 K8 在此固定支持集、设备和热计时合同下存在明显配对优势，且收益随有效选块深度显著变化；尚不能将全部收益归因于 LDSM 或断定 stall/occupancy/cache 瓶颈。PTX路径计数非动态 SASS 计数。
- 下一步停止扩规模；learner 先对 K2/K8 差异提出解释/诊断优先级，随后针对 K8 baseline/hoisted 的 SASS 与最窄 NCU 对照，按需要补 K2 作为对照；High/Low 的 CTA/MMA/Cache 成本教学及实验尚待推进。未代跑 GPU、未修改 Kernel、未验收 Milestone A 或激活其他任务。

## 2026-11-24 · NCU Source 寄存器调查（learner 初读）

- learner 已打开 K2/K8 NCU reports，K2 初读报告 memory busy/bandwidth 下降、eligible/issued 上升、active 上升、总指令增加、occupancy 近似不变、shared excessive wavefront 下降；尚无原始 report/计数截图回读，均为 learner 自报方向，不能独立核验或归因。
- K2 learner 自报 allocated 124→118，max live 115→111，峰值位置分别 `MOV R83, R70` 与 `HMMA.16816.F32 R64, R36, R64, RZ`；尚不能确认对应计算阶段。Live peak 降低与真实 liveness 压力降低相容，但 allocated−peak 差额不能作独立因果分解；峰值所在指令不是峰值成因。下一操作在 Source and SASS（若可用）选中峰值查看源码关联；若缺失，利用 producer/consumer 及循环回跳边界区分 QK/PV/operand preparation。不得凭 MOV/HMMA 单条指令判断阶段。先由 learner 完成映射再比较匹配计算区域，后续再查动态指令及 wavefront/stall。未代跑/改 Kernel。

- learner 通过本地 Resolve 恢复 Python Source correlation 后，报告 K2 baseline 115 live peak 归属 score/QK 计算，hoisted 111 live peak 归属 PV MMA；均为 learner 观察，尚未独立回读报告。全局峰值转移不等于 PV 局部压力一定上升，也不等于时延瓶颈转移。下一步比较两变体相同 QK/PV 阶段局部 live peak，再按需要追踪 Q fragment 的 producer→consumer 与其他临时值生命周期；不把代码行关联当作完整因果证明。远程报告源码解析失败，经本地源文件 Resolve 成功；后续采集可尝试 `--import-source yes`，需实际验证。

- learner 补齐 K2 匹配阶段局部 Live Registers 峰值：QK 115→104（−11），PV 106→111（+5），截图表支持该自报读数；全局峰值115→111，分配124→118。支持 QK 压力减轻、PV 压力增大及峰值转移，不独立证明具体值的生存期归因。Hoisted Source 截图定位四条 `LDSM.16.M88.4`（SASS 行188–191，目标R32/R28/R24/R20，合计R20–R35）；下一步用 Register Dependencies 列的读写三角与 tooltip，或版本支持的 Register Access / Output Register Dependencies，追踪 R32–R35 的潜在 consumer、覆盖与回跳；静态依赖图不是运行轨迹，须核对源行与循环控制。未修改或代跑 kernel。

- learner 追踪 Hoisted 四条 Q LDSM 的 Register Dependencies，截图 Live Registers 52→56→59→63；目的寄存器组 R32–35/R28–31/R24–27/R20–23 不重叠，+3 只说明净 live 变化，不能断言其中一个 Q register 重用；地址或其他旧值死亡是候选。learner 观察 baseline/hoisted 图中均为 Load 写、Score 读，误将最后可见读点视为释放。教学修正：NCU dependencies 表示静态潜在 def-use，而非运行时间线/物理释放；loop backedge 可使同一静态 HMMA 在后续迭代再次读取循环外定义。优先查实际 BRA target 是否跨越 Q LDSM、HMMA operand 是否同组且循环路径无覆盖/或经 MOV 传播，再用同口径每 PC 动态 Instructions Executed 验证 Q LDSM 次数；图本身未证明跨循环物理寄存器身份。无需逐寄存器追踪全 kernel。未代跑、未改核心代码。

## 2026-11-28 · S03 / Milestone A 收口

- Learner 提交 smoke/正式 run：run_20261128T022227Z_TBwaFDkC、run_20261128T022425Z_UQg1ixfs（HEAD d23ac4ea782329b9fd084a9e26a5b708b9ce84fb）。exit=0，O/LSE全量 pair parity 误差0，抽样 Oracle PASS、无 Spill；三轮 High/Low(us) 1414.605/10301.179、1415.498/10302.234、1412.450/10306.580，均值1414.184/10303.331，倍率7.286，clock 快照1200/6500，最大轮内中位数漂移约0.141%。NCU倍率7.235，差约0.70%，源码身份一致。
- Learner 正确解释 eviction；后半段归因由 coach 带读。最终本人选择保留 Q Hoisted High，原因是减少重复 Q 加载/MIO/指令、当前未增加寄存器压力、高复用减少无效计算；补正混杂与适用范围。详见 [S03 Review](S03_REVIEW.md)。
- Learner 要求先收口再自主探索入口。S03 工程产物完成、教学收口；独立全账本/完整归因及主动结构设计仍待验证。S04/S05/C05 Gate/C06 未激活，无新实验或源码修改，预审候选保密。

## 2026-11-28 · S03 最终关闭 / S04 启动交接

- S03 工程证据沿用原 Review；后续 learner 自主完成 K-only 流水线纸面探索及最终 metadata 取舍，详见 [S03 Review §5](S03_REVIEW.md) 与 Learner Notes。未新增实验，不把辅助后的理解记为完全独立能力。
- learner 明确要求收尾提交、状态同步、新对话启动 S04；新入口 [S04 Start Card](S04_START_CARD.md)，首轮从实现拆解接续。核心实现、实验与首读归 learner；S05/Gate/C06 未激活。按真实证据和新增学习价值决定后续深入，不强求多次优化。

## 2026-11-28 · S04 n34 首轮 GPU correctness

- Learner 亲自运行 K-only 与 KV Prefetch 的 `--case n34`，粘贴终端输出；Triton 3.6.0、SM86、B1/N34/Hq4/Hkv2/D64/block16/Ksel2/seed20261112。双 Oracle O/LSE mismatch=0；两候选均 `gluon_sparse_main_status=PASS`，O/LSE mismatch=0，max abs 分别 3.25202942e-4 / 4.76837158e-7；O max relative 7.49015570e-1（沿用既有 atol/rtol 合同，不是整体误差比例）。K-only 157 regs/thread，KV 154，均 0 spill、4096 B shared/CTA。相同误差摘要不证明逐元素相等；118 regs 为历史 High 数据，未作本轮 matched measurement。未记录独立 exit code、完整 raw run 或本地源 hash，证据为 learner 粘贴真实终端输出，非导师代跑。
- 已按 learner 授权提交两候选 High 文件并回读 blob（HEAD 63f00e0），原 High 冻结不改。新增 `runs/p3_c05_gluon_sparse_main/check_prefetch_pair.py`（589d824），同一 fixture 对 High/K-only/KV 及双 Oracle，覆盖 n34/n256 和 n130k8（count 1–8、有效前缀、tail，复用固定 Q/K/V 生成器）。打印输入/源码 SHA256、资源、逐元素 exact equality 与既有阈值 mismatch；测试脚手架由 coach 负责，静态接口核对后提交，尚未在 learner 环境运行。下一步 learner 亲跑并保存原始日志/exit code，先解释资源差异，再检查编译产物；S04 active，未计时/Profiler，S05/Gate/C06 未激活。

## 2026-11-28 · S04 matched pair 多块 correctness PASS；资源排序随配置反转

- Learner 亲跑并提交 `3f000224b34442856a44e1b058514cb8cc2877a2`，回读 `runs/p3_c05_s04_prefetch_correctness/run_20261128T143744Z/{exit_code.txt,git_head.txt,git_status.txt,stdout_stderr.log}`；exit=0，run HEAD 427695e，status 仅新 run 目录未跟踪，A4000 / SM86 / torch 2.11.0+cu128 / Triton 3.6.0。保留前次 427695e 的 exit127（cwd 导致 python 路径错误，未运行）。新日志记录三源码和每 case 五输入 SHA256，未独立重算 SHA256。n34 G2 count 1–2，n256 G8 count 1–2，n130k8 G8 count 1–8（hist 64 each for 1–7, 72 for 8），双 Oracle 及三个实现 O/LSE mismatch=0；三个实现逐元素 torch.equal=True，pair max abs=0，三个 case 全 PASS。Oracle O max abs 各 3.25202942e-4、3.31938267e-4、6.30140305e-4；LSE 4.76837158e-7、4.76837158e-7、9.53674316e-7。
- High/K-only/KV registers per thread：n34 121/157/154，n256 118/128/161，n130k8 121/157/154；均 0 spill、4096B shared。Learner 提出 metadata 重算使临时寄存器压力增大的假设，coach 校准为同时 live 的值决定压力；新 n256 反转，不能把 n34 的 -3 泛化。G 相同的 n256/n130k8 也反转，不能单独归因 G 或 Ksel；需核对 specialization/真实 lowering，不以分配数证明具体 live values。未测性能。
- 下一步先由 learner 导出并首读 n34/n256 两候选 TTGIR，核对 scf.for iter_args/yield、next K/V load 与 current QK/PV consumer 的位置及 tail；之后 PTX/SASS 窄对照，必要时解释 specialization 差异。正式 Host count>=1，0 不可合法构造；当前候选无 count=0 defensive guard，Start Card 此边界仍未满足，不能标完整 S04 PASS。无核心代码修改、代跑或阶段切换。

## 2026-11-28 · S04 resource sweep before IR reading

- Learner 主动建议先做控制变量实验再看代码，coach 同意，避免从多因素差异直接归因。新增机械脚手架 `runs/p3_c05_gluon_sparse_main/sweep_prefetch_resources.py`（78848d3），复用已有 High/K-only/KV forward、C04 fixture/QKV 与双 Oracle，未改 Kernel。13 configs × 3 variants：固定 B1/Hkv4/G8/Ksel2/cap2 扫 N=128/130/136/144/254/256/258；N=130/256 对照 G2（Hq 与 stride 联动）；同 N/G8 对比 Ksel8/cap2（仅 metadata padding/stride 变化，保留有效支持）及 Ksel8/cap8（同 shape、改变实际 count/support）。记录 inputs/stride/hash、资源、逐元素 parity、TTGIR/PTX 文件及 TTGIR/PTX/cubin hash。N 变化也伴随 batch stride、scalar specialization 等，非隔离单一编译属性；G 改变 Hq；cap 变化运行期数据，并不直接意味着新编译。先读 resources.csv 分组结果再选择窄 IR 对照，不计时、不 profiler。脚手架尚未 learner 本地执行，不宣称新测量或原因确认；S04 active，count=0 防御边界仍待完成。

## 2026-11-28 · S04 resource sweep 初读（learner 粘贴 CSV，原始 run 未推送）

- Learner 粘贴 13 configs × 3 variants 完整 resources.csv 数据：39 rows 均 oracle/high mismatch=0、O/LSE exact=True、0 spill、4096 B shared。固定 G8/Ksel2/cap2，N=128/144/256 的 High/K-only/KV registers 为 118/128/161，N=130/136/254/258 为 121/157/154；各组内每一 variant PTX 与 cubin SHA256 相同。N130/256 下 G2 vs G8、Ksel2 vs Ksel8/cap2、Ksel8 cap2 vs cap8 均保持各自 PTX/cubin hash 及寄存器，部分 TTGIR hash 不同。故在扫描范围内 N%16==0 完美区分两类生成代码，排除仅 2 的幂及测试范围内 G/Ksel/count cap 作为反转的必要解释。不是全参数空间定理，不证明具体编译机制或运行速度。
- 下一步只选同 G/Ksel/cap 的 n128/n130 K-only TTGIR，检查 scalar divisibility/参数属性及 sequence-bound mask、load lowering；再按实际差异选择 PTX/SASS（KV 对照后置）。N 也改变关联 stride 等，不能直接宣称 tail mask 被删、16 对齐本身是已证明根因或寄存器增减已归因。当前远端尚无新 run，证据为 learner 粘贴 CSV；未读真实 TTGIR/PTX、退出码/inputs/provenance 未核验。S04 active，不计时、不改 Kernel；原始 run 待 learner 推送。

- Learner 首读 n128/n130 K-only TTGIR 并粘贴单个 unified diff hunk：函数签名中 sequence_length、blk_stride_b、count_stride_b 的 tt.divisibility=16 属性在 n130 消失；所展示计算体未变（若为完整 diff，则 TTGIR 唯一差异是这三个属性）。按 BNHkvKsel contiguous 合同，N130/Hkv4/Ksel2 的 blk_stride_b 预期 1040，仍整除16，故不能直接解释该属性消失；须查真实 inputs.json/完整 diff。N130 count_stride_b=520 不整除16。未取得原始 run，不能独立核验差异完整性或宣称单参数根因；下一步检查实际 strides 并窄比较 K-only PTX 的 load、predicate、address 路径，再决定是否需要进一步隔离编译属性。未修改 Kernel 或代跑，S04 active。

- 原始 sweep 已推送 `fded9dda4d85f27c8210257b7f6a2aee3bc4219c`，回读 run_20261128T145226Z exit=0、run HEAD b6a78a4、provenance（A4000/Triton3.6.0/torch2.11.0+cu128、三源码 SHA256 与前轮报告一致）、n128/n130 inputs.json 及 K-only/KV TTGIR、K-only PTX。纠正前条长行误读：实际仅 sequence_length 与 count_stride_b 的 tt.divisibility=16 属性消失；blk_stride_b=1024/1040 均保留。K-only 与 KV 各自的两种 N TTGIR 除签名外逐字符一致；K-only iter_args/yield 是 m/l/acc/K/blk，KV 多 V，均无 carried mask。K-only PTX 静态 ld.global.v2.b32=10、ld.global.b64=3、div.s32=3、rem.s32=1 均不变；setp.lt.s64 5→11、selp.f32 44→60、and.pred 16→12。按 .loc 追踪，差异集中在稳态及尾部 score mask：对应 sequence-bound compare 各1→4，where 各16→24 selp.f32；这不是动态执行计数。与 N/block_size 整除16使一个数学块内 sequence-bound predicate 可共享相容，causal/head mask 不因此消失；不是已经证明所有寄存器变化的根因，更不解释 KV 资源反转。下一步 learner 首读针对 score-mask 的差异与真实 load/consumer/loop backedge，必要时 SASS/资源窄查，不反复扩大 sweep。未独立重算全部资源 CSV/hash、未查全部 104 文件、未执行新实验/修改 kernel；S04 active。

- Learner 认可编译器问题已偏离 Prefetch 主线，但希望短补一次。限定 n128/n130 × K-only/KV 的静态 SASS/liveness 诊断，不扩大 sweep、不 NCU/计时；新增 `check_prefetch_liveness.py`（44a9fce），复用原 fixture 与 Oracle，保存 cubin、对原 CSV 的 cubin hash 校验、nvdisasm -g -lrm count 输出/版本/退出码及资源。先由 learner 观察物理 GPR live peak 和所在阶段，再判断是否需要更细 def-use；hash 不匹配或 nvdisasm 不可用不得宣称同一二进制 liveness 成立。脚手架仅静态接口核对，未在 learner 环境执行。Learner 明确要求提供完整可复制命令（定位仓库、同步、运行、归档、仅本次 run staging/commit、fetch/rebase/push），尽量不在其运行期间写远端；保留真实失败，不 force push，不代跑。S04 active，S05 未激活。

## 2026-11-28 · S04 静态 liveness 证据采集完成，今日停点

- learner 亲跑并提交 `f09c5800685c08af3a99c61dbc2256ac11701e95`：run_20261128T151303Z 的 n128/n130 × K-only/KV 四份 cubin，summary 中均 reference_match=true，regs 128/161/157/154，0 spill、4096B shared。首次 exit=1 因 nvdisasm 不可用（provenance=null），保留失败证据。
- learner 继续亲跑官方独立 nvdisasm 12.8.55（安装于 ~/.local，不需要 sudo），提交 `3b07b8302874b8dfa41f460023b208be6856e5bf`，目录 `runs/p3_c05_s04_liveness/final_20261128T151530Z/`。导师回读 exit=0、stdout_stderr、四份空 stderr 与四份非空 SASS，日志中四 cubin SHA256 与原 sweep 一致；抽查 n128 K-only 的指令附带 liveness count 列。未独立重算二进制 SHA256、未全面解析 liveness 或归因；不将采集完成当成机制结论。
- learner 明确今日休息，停止追加实验；下次直接以已归档四份 SASS 做短专题收口（先 learner 首读峰值/位置，必要时 coach 辅助），再回到 S04 原定预取 Load/consumer/backedge/tail 的编译核验。count=0 防御路径尚未满足 Start Card，性能未测，S05/C05 Gate/C06 未激活。无新 Kernel 修改、无导师代跑。

## 2026-11-29 · S04 编译器特化支线收口，恢复 Prefetch 主线

- learner 明确同意结束寄存器专题。四个 exact cubin 的静态峰值已由 learner 首读并经 coach 回读复核；参见 Learner Notes 2026-11-29 与 f6bd0c4。N 的 16 整除性与 score predicate lowering、静态 GPR live peak 及 allocation 变化已证，具体 ptxas 调度和反转根因未完全归因，不再展开。通用的不整除可能影响向量访存、地址运算、mask、padding、调度及 occupancy；本次 K-only PTX global load 数量/宽度未变，不将通用可能性冒充实测。
- 恢复 S04 物理预取核验：真实 K-only 源码 L94/101 首块 blk/K，L104–112 稳态 next blk/K load，L120 current V，L126 QK，L147 PV，L152–153 carried 更新，L161/167 尾块。N128 K-only PTX 已回读确认 .loc 112 对应两条 ld.global.v2.b32，位于 loop header $L__BB0_3 之后且 .loc 126 QK MMA 之前；这仅是 PTX 静态顺序。现有 exact SASS 稳态 .L_x_3，回跳 PC 2cb0；loop 中 1750 标量 64-bit load、1a50/1a70/1ac0/1ad0 四条 predicated 64-bit load，尚需 learner 依据地址来源区分 next K/current V、核对跨 backedge def-use 与 consumer。不能仅凭 LDG 位置、指令间距或静态代码声称实际延迟隐藏；动态 stall/性能留 S05。当前只读已有产物，未新跑 GPU/NCU，未改 Kernel，count=0 防御路径仍未完成。

## 2026-11-30 · Producer Attribution 离线提取辅助任务

- 先 fast-forward 同步并核对远端 `learn/phase3`、原始 Local checkout、clean baseline、
  `CURRENT_STATE`/TASK/S04 Start Card/Learner Notes/Coaching Protocol；本轮不改变课程状态。
- 只读 High/K-only 两份 N4096/cap8 `.ncu-rep`。使用 NCU 2025.1.1 CLI source import、
  官方 `ncu_report`、本机 API/FileFormat 与 NVIDIA 版本文档实查；确认当前受支持接口
  不暴露 GUI `Attributed Stalls — Short Scoreboard` Producer Attribution。没有重跑
  Kernel/profiling，没有用 consumer 或简单寄存器回溯伪造 producer。
- 新增 `runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/`：
  extraction report、完整 2386 行 metric inventory、两份真实 consumer 逐 PC CSV、
  interface audit JSON、GUI CSV 后处理/Producer 分类脚本及纯离线测试。Consumer totals
  4484/2526 与 6595/3071 均与任务给定值闭合；Producer 表及 residual 明确为 N/A。
- `.venv/bin/python -m unittest .../test_extract_short_scoreboard.py` 观察 2 tests OK；
  两个脚本 `py_compile` exit 0。合成 CSV 只验证精度、opcode 分类、Other 不误并和聚合
  平衡，不作为实验数据。本轮继续完成 Git 提交、推送和远端 tree/blob 回读，最终证据
  以远端 commit 为准；S04 仍 active，未激活或关闭 S05/Gate/C06，未修改
  learner-owned Kernel。

## 2026-11-30 · Prefetch 调查暂停点与教学修正

- 已有热计时与15份 NCU 原始报告在 `runs/p3_c05_s05_prefetch_performance/`；N4096/c8 三版重点报告及 raw CSV/SASS 在 `ncu_20261129T074808Z_fyf2xZgy/`，其余主要配置在 `ncu_20261129T074105Z_pC02eWCS/`。二进制报告不能由网页 GitHub 文本接口直接解析；先前核查范围为文本导出/日志，Codex 独立本机读取见 extraction report。
- Learner 已亲自读取 NCU、提出 reg/occupancy 假设、分析 W/L/A 与等待变化，并提供 GUI high.csv、konly.csv。Coach 负责机械聚合；数值、解释及证据限度见 findings 和 Learner Notes（a743351、79d3d9c、4190927、f23751f、cf97992、0765f07）。本轮回读原 timing summary，并对两份附件再次按实际 SASS 表头及 PC 逐行汇总，核对归因计数、指令总量、consumer 样本一致。
- 原始 GUI 文件 SHA256：high.csv ebc08e799afedafb6e56fd8492d425221d4917e9e461aa4005ed93432ff8ea7e；konly.csv 56793811df7f990b1754d6a0790bb4b29d6e54c8019d93a27a724808d5aa26c1。会话附件已打包 C05_N4096_cap8_GUI_raw_20261130.zip，ZIP SHA256 1e600fc7568a26d4ca51c694b7ef060da5b63f82f5ddf1476f5dd42218e3b35e；两成员与原文件逐字节一致。原 CSV 尚未进入 Git（网页执行环境到 GitHub 写接口无已确认原始字节传输链路）；后续由本地 Codex 将两份原文件及 SHA256SUMS 存入既有 short_scoreboard_attribution_20261130/gui_raw/，哈希核验后提交；不影响续学。不得伪称原附件已经远端备份。
- Learner 明确反馈教学跳过中间层、冗长；已更新 S04 Start Card 的 2026-11-30 续学教案，旧初次启动提示历史保留。下一实际动作为 High K tile layout/ownership 的主动教学；不是继续 W hotspot 调查。尚未讲授新桥接，不计为掌握或验收。无 Kernel 修改、新 GPU/NCU、S04 收口或阶段激活。count=0 防御边界未完成。
