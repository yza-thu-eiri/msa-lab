# P3-C05 · Learner Notes（S01/S02 已收口，S03 已激活）

> 2026-11-23 会话级教学归纳。归纳“已经讲授、本人给出过的推理、仍未独立检验”三者；不代表 S01、C05 Gate 通过。版本/硬件边界：Triton 3.6.0、A4000/SM86。

## 1. 关键机制：Layout 是哪一种映射？

- Global Memory 的地址由 pointer + offsets/strides 决定，例如行主序连续矩阵的 offset(m,n) = m*N + n；不由 DistributedLayout 决定。非连续 Tensor 可能使用其他 strides。
- DistributedLayout（BlockedLayout、DotOperandLayout、NVMMADistributedLayout 等）描述逻辑元素在 Thread/Lane/Warp/Register 之间的分布，即教学中的 Thread Ownership。Ownership 是理解数据分布及执行依赖的视角，不是优化目标；主要优化目标是满足 Consumer 的数据要求、减少通信/搬运等开销。
- SharedLayout 描述逻辑元素到 Shared Memory 地址的映射。Gluon shared_memory_descriptor 是带 dtype/shape/layout 信息的内存引用而非裸地址；.store 写入 Shared，.load(target_layout) 读取成指定 DistributedLayout 的 Tensor。
- 即使改变 Thread Ownership，Global Store 的目标地址仍由地址公式计算；需要使地址 Tensor 与值 Tensor 的分布匹配，而不是把 Thread Layout 写入 Global Memory。
- 同一个矩阵的 Warp 访问：32 Lane 连续访问 FP32 32 元素、且 128B 对齐时，理想情况下覆盖 4 个 32B sectors；如果 32 Lane 以 128B 间距跨行访问，则会触及 32 个 sectors。示意比较的是单条 Warp 指令的 Sector 需求，不是 8 倍 DRAM 流量或 Kernel 延迟保证。
- Learner 自主提出：应该由 MMA 结果的后续 Consumer 决定是否转换 Layout；若仍由原 Thread 的寄存器计算消费，可避免不必要的转换；跨 Lane/Warp 通信则需要考虑具体通信机制及代价。导师纠正：跨 Lane/Warp 并非必然要 Global Store，Warp 内 shuffle、Shared 中转等均有可能。

## 2. Operand 生命周期、SSA 与资源

- 独立例子：C = sum_i A @ B_i，A 不变、B_i 改变。把 a_frag = a_smem.load(dot_layout) 放在循环外，让同一个 SSA Value 被多轮 MMA 消费；放在循环内则在语义表达上每轮重新读取。编译器可能执行 LICM/其他优化，源码位置不等于最终物理指令数。
- 跨循环值有较长 Live Range，不代表物理寄存器必然一直保持常驻；可能增大 Registers/Thread、出现 Spill，或跨过驻留 CTA/Warp 的分配阈值。C04 旧 TTGIR 已观察到循环外 Q global load/local_alloc、循环内 Q local_load DotOperand；不是新 Gluon 优化的实验结果。
- Learner 自主提出两类反证：若 LDSM 减少而时延变差，先查 Register Spill 以及占用/并行度降低。
- Learner 后续提出：如果寄存器“还很空”，则复用优化大概率有机会。导师校准：应核对 registers/thread、SM 资源和约束的离散阈值、Spill 与实际调度；不存在可直接替代这些检查的简单寄存器空闲百分比。若瓶颈本来由 Shared Memory/CTA 等其他资源决定，额外寄存器可能不降低驻留数。

## 3. D 阶段：复用与并行度的物理成本账

- 非 GQA 教学例子：8 个独立乘法 C_i = A @ B_i。方案 A 每个 CTA 负责一个 C_i，8 CTA 均发起 A 的加载；方案 B 一个 CTA 处理所有 8 个 C_i，在 CTA 内复用 A，但将 8 个独立调度单元缩为 1 个。两者有效数学工作量相同。
- 示例 A=[16,64] FP16 为 2KiB；按每 CTA 一次加载假设，A 的逻辑读取请求由 16KiB 减为 2KiB，B 总读取 16KiB 不变，8 个 [16,16] FP32 输出共 8KiB。不是 DRAM 真实节约值：多个 CTA 的同地址 A 读取可能命中 L1/L2。
- 复用至少区分：数学上数据相同、CTA 内 Operand 重用、跨 CTA Cache 命中。优化一项可能损害 CTA 数量、占用、寄存器/Shared 资源及同步。
- 抽象选择：Triton 适合 Program/Grid/CTA Ownership、逻辑 Tile；Triton 3.6.0 Gluon 在需要显式 Thread/Warp Layout、MMA Operand、Shared Descriptor、Ampere async_copy 时使用；仅真实控制缺口再考虑 CUDA/CuTe。
- 判断链：目标物理变化 -> 需要表达的执行约束 -> 选择能表达该约束的最高层抽象 -> 预测资源反作用 -> 查真实 IR/PTX/SASS/Profiler 和公平计时。不能直接用指令数/理论 DRAM 流量声称性能收益。

## 4. 当前停点和证据边界

- 会话已讲授 A–D 的主要机制；Learner 对 Shared/Pointer、Layout/Owner、Memory Coalescing、Consumer/转换取舍和 Spill/并行度均有主动提问或正确机制推理；**尚未开展独立 GQA 高/低复用对照设计，也尚未进行本轮独立迁移验收。**
- 下一步在 S01 中由 Learner 主导真实 GQA 复用组织的分析、语义不变量、对照条件及可证伪的物理预测。导师只给必要问题合同和审查，不先替 Learner 设计答案。
- 本轮只阅读官方 Triton 3.6.0 代码及 C04 已有 TTGIR；未改 learner-owned 源码、未编译新 Kernel、未跑 GPU/NCU、无新性能证据；S02 不启动。

### 参考

- Triton 3.6.0 official: python/test/gluon/test_lowerings.py（shared load/store 到 DotOperand 的正确性测试）；python/test/gluon/test_core.py（mma_v2）；python/triton/experimental/gluon/language/_semantic.py（local_alloc/local_load/local_store）。
- C04 冻结证据：runs/p3_c04_s05_performance/b2_evidence/.../sparse_main_forward_kernel.ttgir（具体完整路径在 C05 START CARD 和 C04 Handoff）。


## 2026-11-23 · S01 学习负担与教学组织复盘（learner 主动反馈）

**learner 原始反馈**：「这 S01 为啥我总觉得学起来好累好麻烦」；此前多次指出导师话多、逻辑不清、明知结论却继续追问，要求该快则快、该慢才慢。以下归因主要是导师教学组织问题，不归因于 learner 缺少理解能力。

- **当前实际获得**：已讲授 A CTA Ownership、B Gluon Layout/MMA、C Shared/async/SSA/Live Range、D 复用与物理成本；learner 能指出 Layout 与 Global 地址分离、Consumer 驱动转换、Spill/Occupancy、M16 Padding、Cache 与真实性能不能混算。已自主提出低复用的 (b,qtoken,hq) CTA 思路并识别其混杂。以上属对话反馈，不等于 Gluon 独立编码验证或 Gate。
- **主要摩擦（导师责任）**：反复讲已理解的内容、重复问显然/无证据不能判断的问题；混淆 GQA 组内复用对照、Q Fragment 跨循环复用、Stall/同步调查三个不同实验；在有明确工具路径（显式 Operand 需 Gluon）之后仍制造选择题；S01 连续讲概念但没有可运行反馈，形成高抽象负担。反复流程、证据免责声明也增加上下文切换。
- **有效知识难点**：显式 Thread/Warp/Shared 布局与 MMA Operand 的映射、Shared Descriptor/Async 生命周期、SSA 与物理寄存器资源区别，确有新知识密度；但本身不要求在 S01 无限深挖。
- **教学纠偏**：以最短课程主线推进；已讲清的机制不反复询问、不制造伪决策；将不确定性能归因交给真实编译、资源和时延证据。S01 的主讲部分已具备收口条件，但尚无独立 Gluon 实践；S01 纸面设计仍需与章内 GQA 复用对照合同核对，不能自动宣称 S01 PASS。
- **当前行动**：learner 已明确优先 Q Shared→DotOperand 重复 local_load；Gluon 表达为工作方向；优先在同一套 Gluon 计算组织下比较 Q Fragment 循环内/外 Load，原 C04 为外部基线；Stall 独立后置；单 Q Head 低复用方案仅为待完善对照，不强行当优化方案。后续由 learner 决定并执行实现，导师提供必要 API 支撑和证据审查，未授权修改 learner-owned Kernel 或代跑 GPU。


## 2026-11-23 · S01 单元收口与 S02 接续

- S01 的主要机制已讲授，learner 能做 Consumer/Ownership、寄存器 Spill/并行度、MMA Padding/Cache 混杂的自主机制判断；没有独立 Gluon 编码和新 GPU 实验证据。S01 Review: docs/course_context/courses/phase3/C05/S01_REVIEW.md。
- 已选 Q Shared→DotOperand Fragment 循环外复用为优先实践候选；在**同一 Gluon 正确计算路径**内做循环内/外 Load 比较，C04 Triton 为独立外部基线。
- learner 自主提出 GQA 低复用 CTA=(b,qtoken,hq) 对照，完整 Tile/公平实现尚待 S02，尤其不能把 M16 Padding 带来的名义 MMA 差误当 K/V 复用增益。
- 学习组织纠偏：在确已讲清的机制上直接实践，不重复伪决策或让 learner 无证据猜瓶颈。下次 S02 学习从实际 Gluon API/编译/实现 blocker 前进，学与做紧密结合。
- 章级 Gate 未完成；S02 启动不代表 S02 实现或性能证据已产生；仍由 learner 手写核心 Kernel，亲自运行并分析。


## 2026-11-23 · S01 原计划偏差与结论有效性复核（事后追溯）

- 原始 11-19 S01 明确要求：普通 Triton 的物理控制边界、**learner 自主提出并定型 GQA 高低复用组织与最小公平对照**、S02 实施边界；不写 Kernel、不跑 GPU。11-22 根据 learner 反馈把教学重点改为显式 Gluon 3.6.0，增加了 Layout、MMA Operand、Shared/Async/SSA 的机制深度。这是有价值但高负担的教学范围扩展。
- 实际覆盖：learner 对 Global 地址/Thread Layout 的概念区别、Consumer-driven 转换、SSA Live Range、Spill/Occupancy、M16 Padding 与 Cache/DRAM 混杂有正确的主动推理；不等于已独立实现 Gluon 或证明任何加速。
- 原始 S01 设计目标尚有缺口：GQA low-reuse 的 CTA=(b,qtoken,hq) 已有独立设想，物理成本分类也已提出，但 matched 对照所需的具体 Tile、实现边界/接口/fixture/比较方案尚未最终定型。此前记为“教学/设计收口”应理解为经 learner 选择将这部分实施依赖问题明确延期至 S02，而不是原始每一项全部完成。
- Q Fragment 双变体是后续主动优化研究，**不能代替 GQA 组内高低复用的必备对照**。SASS/LDSM/加速结论仍未获得新的编译/计时证据。
- 技术修正：Gluon 可显式建立 MMA Operand SSA 使用关系，不保证物理寄存器长期常驻；完整 Gluon Main 迁移是当前实践路线而非该机制的唯一证明方式。可在 S02 采用极小 QK 机制编译探针作为学习辅助，再用完整 Main 验证真实语义；不得把机制探针性能冒充 Sparse Main 性能。
- 主要教学偏差归因于导师：未在理论已足够时及时缩减、混淆 GQA 与 Q 两条工作线、让 learner 对无证据性能问题反复猜测、又把迁移 Gluon 包装成额外必选决策。此类偏差须在后续实际教学中纠正，而非将其解释为 learner 必须继续接受形式考核。

## 2026-11-23 · S02 实践与理解反馈（追加，不改写 S01 历史停点）

- **本轮实际活动**：在导师提供且 learner 同意使用的完整 Gluon Baseline 上，learner 亲自完成 Q Fragment Loop Hoisting 和 Low-Reuse Head Ownership 的核心修改、GPU 运行与数据提交。编译/Oracle 证据见 `docs/course_context/courses/phase3/C05/S02_REVIEW.md`，不是独立从零编写完整 Gluon Main 的证明。
- **已经建立的可用认知**：Learner 通过实际 Triton ↔ Gluon 代码对照识别新增物理控制主要是 Distributed/Shared/DotOperand Layout 与显式 Operand 生命周期；普通 `program_id`、stride、地址广播、Mask、Online Softmax 本身不需要重新学习。能理解 Q `local_load` 循环外移为何有复用机会；M16 物理计算与有效 Head 行数不能混为一谈。
- **代码中的两个具体修正**：第一次 Low-Reuse 草稿将 `hkv_id=hq_id % G`、`hq_ids=G+qm`，经审查改为 `hkv_id=hq_id // G`、`hq_ids=hq_id+qm`。前者是 Query/KV 分组编号的商/余数混淆；后者是将 Group Size 错作 Head ID。由导师指出、learner 自行修改，记录真实能力边界，不美化为首次独立无误。
- **Mask 术语的教学纠偏**：Learner 起初把 `qm<G` 视为 Padding、将阈值改为全局 `Hq`；导师先将其单独称 Ownership，使分类看似互斥，后纠正其也代表 M16 物理 Tile 的无效尾行。更稳妥的推理法是“当前 CTA 有效任务行数是多少”，对 High 为 `G`，对 Low 为 `1`。同一组合 Mask 可以同时含 Ownership/Bounds/Algorithm；分类按无效原因，动作按 Load 填零、Score=-inf、Store 抑制分别检查。
- **仍不能自动记为掌握**：Learner 对 MMA Warp Fragment/复杂 Gluon API 不要求脱离文档默写；但 Chapter Gate 仍需验证陌生条件下自主选任务组织、修复索引/Mask、解释真实性能和可靠证据的能力。两 Fixture PASS 与导师提供 Baseline 不能替代独立 Gate；本轮不作跨周保持判断。
- **后续教学**：不要重讲 Mask 三分类或 Triton 基础；从已确认的 High/Low 真实实现与 IR 入手，在 S03 获明确授权后先建立公平测量/名义工作量/资源/Cache 混杂账，再做实测。不要强行制造没有自然解法的等名义 MMA“纯复用 B”，也不要在没有数据时让 learner 猜速度。

## 2026-11-23 · S02→S03 入口核对（非新增掌握证据）

- [S02 Review](../../course_context/courses/phase3/C05/S02_REVIEW.md) 已记录本人实际做过的 Q Hoisting / Low-Reuse 修改、Oracle 与编译证据及 Head 索引/Mask 的真实纠错；不把修正后的代码 PASS 视为陌生场景下完全独立掌握。
- learner 明确授权进入 S03；本轮暂无新的性能观察或本人预测/分析，不提前增添“掌握 NCU 归因”评级。新教学从 **已编译证实的 Q `ldmatrix` 减少为何不保证时延下降** 接续，避免再次讲 Gluon Layout/Ownership、三类 Mask 和 Online Softmax；再由本人主导实验与证据判断。
- 后续 S03 有真实原始输出、个人误判或理解迁移时，在本节追加可回查结论；不预写性能结果。当前活动状态以 [CURRENT_STATE](../../course_context/CURRENT_STATE.md) 为准。

## 2026-11-28 · S03 收口复习

- [S03 Review](../../course_context/courses/phase3/C05/S03_REVIEW.md)：数学任务→CTA owner→名义/有效 MMA→warp 指令→Cache/DRAM→资源/调度→热计时。Q 操作数循环外提实际是 Shared→MMA Fragment 加载外提，Live Range 可能增加；本次 124→118 regs/thread、无 Spill 非一般规律。
- 每 CTA-loop 摊销成本与每有效 Head 总成本是不同分母；T=W/R 区分 workload inflation 与 execution rate。K8 High/Low HMMA 8倍，总指令7.15倍、NCU时延7.235倍、速率0.988倍，L2 sectors约6倍、DRAM约1.01倍；正式时延7.286倍，限当前 M16 Low 对照。不能仅凭倍率归因唯一瓶颈或纯 K/V sharing。
- 本人正确解释 L2 eviction，补充 reuse distance；理解工作量/速率。完整账本及后半段 NCU 调查由导师带领，非独立证据。题面信息缺失、Low SASS 漏读属导师问题。复习见 [work ledger](C05_S03_WORK_LEDGER_PRACTICE.md)。
- Profiler 采集总耗时不等于 Kernel Duration；cache/clock control、serialization、replay/instrumentation 可改变观测。当前一致不推广。Barrier 次数不等于等待量，区分数学依赖/通信依赖/资源竞争。本人希望自主探索同步依赖，但尚无成熟方案。
- 最终选择 Q Hoisted High，导师校准寄存器及混杂边界；S03 收口，独立能力与长期保持未复验，S04 预审候选不公开。

## 2026-11-28 · S03 后自主探索：从 Stall 到跨迭代数据依赖

- Learner 自行阅读 N4096/K8 High 的 NCU，提出 Wait/Long/Short Scoreboard、MOV、Load/Full/Exp、计算依赖调度、Uniform 等调查方向；自主选择 Load，定位 K conversion Long Scoreboard 与 MOV 的关联。Coach 回读 SASS 补足寄存器对：f7e0 LDG.E.64 R38 生产 R38/R39，f7f0 LDG.E.64 R36 生产 R36/R37，f900 IMAD.MOV.U32 R40,RZ,RZ,R39 与 f910 MOV R39,R36 的 Long SB All Samples 分别 4664/493。不是最近的两条 LDG，也不是 MOV 本身服务慢；采样归因在未就绪 Consumer，未证明访存服务异常或 wall-time 瓶颈。Learner 后续正确复述依据 Stall 类别、Operand、真实 Producer 追踪，而非机械前一源码行。
- 归一化 Stall 增加不等于绝对等待变长。K8 Baseline→Hoisted 总动态 warp 指令 197125120→198045696（+0.47%），此前“减少总指令”须校正为减少重复 Q LDSM/相关物理工作；普通 MOV 子类计数不是所有 move-like SASS 的总数。
- Learner 自主提出长延迟操作尽早发射、穿插无依赖计算、延迟 Consumer；委托 coach 机械提取源码变量 DAG。Learner 独立识别 FA2 m/l/acc 跨迭代状态，随后经 coach 提醒修正“只在最后更新才依赖”的理解：m 最早在 m_new 消费，l/acc 在各自 update 消费；alpha 是新旧 m 的缩放系数而非累加器，更新 m 时保留旧值直到 alpha 使用。m_new 的就绪不依赖本轮 l/acc 更新；下一轮可在数学允许范围内交错，但不得在本轮 m_new 前消费下一轮所需的 m。m 是最早递推约束，不等于唯一性能关键链；l/acc 各自仍递推。逻辑数据依赖不等于 BAR 同步，物理 layout/buffer/register/scheduling 约束未分析完毕。
- 当前为 learner 主导的问题发现和纸面设想，尚未冻结结构设计、修改代码或验证性能；DAG 提取和完整 SASS 追踪有 coach 支架，不记整条调查链独立完成。按 learner 要求不泄露导师侧预审候选；S04 正式激活状态不变。

- Learner 提出具体双迭代交错 Timeline（本人方案，coach 仅整理图与审查）：s0 K Load → s1 K Load → s0 V Load/Score/m/alpha/p → s1 V Load/Score/m/alpha/p → s0 PV/acc/l update → s1 PV/acc/l update。在每个 block 的 metadata/mask/数值保持、独立中间值生命周期、按原顺序更新 m/l/acc 且 consumer 等待 producer 就绪的前提下，逻辑依赖合法；不能从该图推定编译器实际调度或性能。下一步由 learner 分析 T4 结束时同时存活的数据（P/V/alpha 等两轮值），对照 baseline 推导资源代价，明确边界 valid_count=0/1/奇数以及共享存储物理依赖，再自行取舍。不是已冻结实现设计，不启动实验，不改源码，不泄露预审候选，S04 正式状态不变。

- T4 生命周期分析：learner 主动识别提前 Load/跨轮交错延长中间量生命周期，提出双份 P/m/alpha 及其他维度信息。Coach 校准：两轮 QK/Softmax 完成而 PV/update 尚未执行时，K/score 已无数学消费者；P/V/alpha 各两份，若已做 sum 则 l_new 两份（未做须保留相应 P）；m 只需最新 m1，Q/l/acc 各一份，固定参数不必重复。Live Range 由最后一次使用决定，不是所有变量保留到循环末尾。逻辑 live tensor 账本非实际 register allocation，编译布局/共享缓冲/复制/spill 尚需独立检查。此为纸面设计反馈，不是自主完成全部账本或新实验，S04 正式状态不变。

- Learner 基于 liveness 代价主动缩小双迭代交错方案：若目标仅 K Load，合并后段使 P/V 等即时消费；原先扩大交错是因为假设 V Load 也有暴露等待，重新读 NCU 后自主质疑该假设。Coach 回读 K8 High SASS：V 的 f8b0/f8c0 LDG.E.64 生产 R44–R47；701a0/701c0/701e0/70210 四条 PRMT 是该组值的直接消费者，Long Scoreboard All Samples 均0，区别于 K 两个主要直接消费者 4664+493=5157；两组 LDG 之间与 V 消费前有 QK/Mask/Softmax 等执行。支持当前 V 直接依赖延迟已较好隐藏，不是 V 整条数据路径无压力或服务延迟为零。K 等待自身也可能为 V 请求提供覆盖时间，削减 K 等待后 V 可能重新暴露；须实测新调度的依赖/资源/时延，不以采样数预测加速。Learner 自主修订目标、尚未冻结具体 Timeline 或实施，无源码/实验变化、S04 正式状态不变。

- Learner 自主提出 Timeline V2：s0 K Load → s1 K Load → s0 V Load/Score/m/alpha/m update/P/l update/PV/acc update → s1 同样完整消费与更新。Coach 审查：在保留旧 m 至 alpha 计算、原 m_safe/mask/数值合同、两轮各自 K/metadata 生命周期与正确消费的前提下，逻辑依赖合法。相较 V1 不再要求两轮 P/V/alpha/l_new 同时驻留；仍需为提前 K 与相关索引/地址/Mask 保留状态，物理 register/shared 及编译调度未验证。下一设计分岔由 learner 决定如何扩展到任意 valid_count（尤其 1/奇数、末尾不越过有效前缀），并预测稳态覆盖窗口与资源反作用；不预给实现方案。此为纸面候选，尚未冻结，未改代码或运行实验，S04 正式状态不变。

- 扩展 V2 时 learner 提出全 K 预取、按就绪顺序消费，类比 warp scheduler，询问是否必须拆 kernel / Hopper CTA cluster。Coach 区分：同一 warp/CTA/kernel 的 LDG 发射与 dependent consumer 之间可以执行独立指令；warp scheduler 选择 eligible warp，不自动对单 warp 的任意后续 tensor operation 动态乱序；全量预取扩大逻辑 live set，按就绪消费是额外的控制与数值合同问题。Cluster 提供 co-residency/DSM/cluster synchronization，不是自动 tile scheduler；Hopper TMA/warp specialization 与访存重叠更直接相关，但 A4000 的常规 LDG/独立指令以及 Ampere async copy 已具备相关能力。公开硬件依据：https://docs.nvidia.com/cuda/hopper-tuning-guide/；当前仍由 learner 自主设计固定容量的稳态调度，不预给目标实现，不扩大到 Hopper 或跨 CTA；未激活 S04、未改代码或实验。

- Learner 在固定两份 K Tile 约束下自主提出 double buffering / 下一轮 K/V 预取与直接消费，询问如何避免重复 Global Load。Coach 校准：初始化装入首块；稳态使用上一轮传入的 current K，每轮只发射下一有效块的新 K Load；通过 loop-carried Tensor 值（SSA iter_args/yield）或显式 shared buffer 所有权转移保存结果，非仅把地址提前计算、非自动依赖编译器合并两次 load。普通 gl.load 的结果可跨轮使用，不必先引入 cp.async；实际指令调度、寄存器/共享资源、就绪时机需核验。V 提前一整轮是 learner 提出的可选扩展，不等于 K-only 的必要条件；原 V 直接消费者没有 Long SB 样本，先控制变量，保留同轮 V 时序作为候选，由 learner 决定。下一轮需要匹配 blk/mask/metadata，设计 0/1/末块不越界、初始化/稳态/收尾。此为本人在 coach 约束下得到的纸面结构，未冻结实现或实测，未激活 S04、未修改源码。

- Learner 自主确定 K-only 优先的成本/收益理由，并提出 prologue 首块 Load、steady state 传入 current K/发射 next K/消费 current、epilogue 仅消费末块的分离结构；询问编译器友好性。Coach 审查：N>=1 时 N-1 次稳态循环、总 N 次逻辑 K Load/consume，原顺序不变，无奇偶约束；N=0 需保护首/末块访问并保留原空支持输出语义，N=1 跳过稳态。稳态无额外末块条件分支，SSA loop-carried values 清晰，但 epilogue 完整消费体可能扩大静态代码、跨循环 K/metadata 增加寄存器压力，实际 LDG 提前、寄存器/occupancy/spill、分支与 SASS 指令仍待编译/测量；不可宣称一定更快。当前基线需保持 blk 与 K 匹配以构造 V 地址和 score mask，learner 自行决定最小 carried metadata 及代码拆解。纸面结构来自 learner，边界与编译风险由 coach 审查；尚未正式激活 S04/冻结实现/改源码/跑实验。

- Learner 明确收敛第一版为 K-only 跨迭代预取，不增加 V/P 等大 Tensor 驻留；若 K stall 消除后 V 依赖重新暴露，再依据证据细化。Coach 基于原源码指出消费阶段仍需与 K 匹配的 blk（V 地址/kv_mask 与 mma_token/valid_score 均由 blk 派生）；最小建议携带 k_tile+blk，其他派生 metadata 可重算，避免重复 block ID load；实际重算与寄存器代价待证据，不要求精确物理 register 数。纸面候选已收敛，待 learner 确认 S04 正式启动后自主实施；未更改 CURRENT_STATE、源码或实验。

## 2026-11-28 · S03 最终复习与 S04 接续

- 最终 learner 曾尝试只携带 K，经 V 地址和 Score Mask 对 blk 的依赖审查，自行确认重复 Load Block ID 不如跨轮保留 blk；确认算法状态 m/l/acc 与性能状态 k_cur/blk_cur 的区别。K-only、固定容量、首/稳态/末尾分离；无显式 shared ping-pong、无 V/P 额外驻留。本人要求以真实能力与新增学习价值而非固定优化数量决定深度。
- 可迁移模型：Stall PC→类型→operand→真实 producer；数学 DAG≠物理同步；延迟暴露=max(0,服务延迟−覆盖窗口) 为简化模型；优化必须核算 live range、重算、资源及整体时延。上述过程有 coach 的 DAG、部分 SASS 与边界审查支架；完整独立调查、定量资源预测、核心实现/排障、真实收益和跨周保持仍待证。
- S03 已关闭，S04 正式启动；接续 [S04 Start Card](../../course_context/courses/phase3/C05/S04_START_CARD.md)，不重学。不披露导师预审候选，不改冻结源码、不代跑实验。

## 2026-11-28 · S04 实现拆解：跨轮状态不变量

- Learner 提出独立变体复用既有 Host/Kernel 接口与脚手架，首块加载、N−1 次稳态、尾块消费；明确委托 Host/测试脚手架，接口与测试设计不记独立能力。初答使用 kdotcur/kdotnext、先更新 blk、尾部使用 next；coach 指出 K 与 V/Score Mask 的 metadata 配对、count=1 时 next 未定义，以及提前 Operand Conversion 可能重新暴露 Load 依赖。Learner 随后纠正 K 表述并提出轮末同步将 current 更新为已加载 next，尾部使用更新后的 current。修正为经提示恢复，不记无提示独立通过。可迁移自检：循环入口/出口的 carried state 必须表示同一个尚未消费的逻辑对象；区分 raw tile 和消费侧 operand 的生命周期。
- 实读冻结 Host：count>=1 且包含 local block；空支持是防御性 Kernel 边界而非合法 Host 输入，不能用非法 fixture 宣称正式验收。原 n34/n256 fixture 仅 Ksel=2；learner 提出按不同 valid 数量验证，coach 补充多轮/奇偶、尾块与有效前缀、双 Oracle O/LSE 和基线 parity。首轮代码未实施、未编译/运行，实际资源与性能未知；S04 active，S05/Gate/C06 不激活。

## 2026-11-28 · S04 首版 learner 实现静态 Review

- Learner 自主提交首版粘贴源码（尚未核验为 Git tracked source），采用独立 prologue/steady/epilogue，N−1 循环次数、next slot 读取、raw K tile 提前加载、online softmax 递推顺序均与纸面方案相容。Coach 静态 Review 标记 E01（L115–118，current/next 的 V 地址与 mask 配对）、E02（L152–154，跨轮 K 与 blk 的状态更新）、E03（L156–181，尾块消费在 count=1 零次稳态路径上的 V 定义/来源）、E04（L55–65、88、197、225，实际使用 Low-Reuse ownership 而非目标 High 基线）；仅提供定位及自检问题，不给修复代码。另需隔离旧 low_reuse IR 输出目录和过时注释，避免污染已归档基线。说明纸面理解尚未稳定迁移到代码，待 learner 自主修正与验证；不是实际编译错误日志或 GPU 测试结果。未改 learner 源码、未代跑，S04 active，后续阶段不激活。

## 2026-11-28 · S04 第二版静态 Review：KV 预取候选与状态/地址区分

- Learner 自主提出保存派生 mask、改为 KV 一起预取，理由是共享地址/mask 构造、简化当前块消费。Coach 澄清最小必要信息（blk 可恢复 token IDs 与 mask）不等于最优物理状态；K-only 与 KV Prefetch 存在重算、V 延迟覆盖和额外 live range/资源压力的取舍，不能从代码便利性推断加速。原 High 基线 V 直接消费者无 Long SB 样本是既有观察，不是未来 V 永远无等待的证明。新候选由 learner 提出，尚未实测。
- 第二版粘贴源码静态检查：L117–124 用二维 bool mask 构造 token 地址且额外插入轴，混淆索引与有效性；L159 更新 k_dot_cur 而 L130/165 从未更新的 k_tile_cur 重建，K 与 blk 仍可能错配；L119/162 预取 V 被赋给 v_tile_cur 却没有消费者，首块没有对应 V 初始化，L124/151 仍在稳态另行加载/消费 v_tile，L184 尾部依赖仅在循环内定义的 v_tile，count=1 路径不闭合。L55–65/88/205/233 仍为 Low-Reuse，不能与目标 High 基线做单因素比较；L286–290 仍指向旧 low_reuse IR 路径。仅提供问题定位、类型/shape 与 producer-consumer 自检提示，不给修复代码。尚未编译、运行或核验 Git tracked kernel；本轮未改 learner-owned source，S04 active。

## 2026-11-28 · S04 第三版静态 Review

- Learner 自报部分错误为笔误，实际第三版修正 L117–118 next V token 地址及 L159–160 K/blk 同步更新，K carried state 已静态闭合；尚未独立编译或实测。L119 next V mask 仍误用 token IDs（类型/广播与 tail/causal 保护风险），L122 current V 地址仍误用二维 mask。L184 已改用 v_tile_cur，但 prologue 未初始化该值，稳态 L151 仍消费 L124 的另行加载 V，不能证明全轮 KV 预取。Coach 用已正确的 K def-use 链对照 V 的初始化/稳态消费者/尾部路径，未提供目标修复代码；区分自报笔误与实际源码可观察问题。若完成 KV 预取，派生 mask 是否仍有跨轮消费者需复核。Low-Reuse ownership 与旧 IR 输出路径仍待机械恢复/隔离。无 learner-owned 源码修改、编译、GPU 运行或性能结论，S04 active。

## 2026-11-28 · S04 第四版静态 Review：KV 状态闭合

- Learner 自我复盘：从 K-only 到 KV Prefetch 的转换不够清晰，两版设计混用。第四版粘贴源码 L101–109、151、159–161、183 已形成 V 的首块初始化、稳态消费、跨轮更新与尾部消费完整链；去掉稳态重复 V load 与无消费者的 carried mask，K/blk/V 三者逻辑上对应同一未消费块。count=1 的变量定义路径闭合，N−1 次稳态加一次尾部的结构正确；仍须修复 L102 首块 V 地址误用 mask、L124 next V load mask 误用 token IDs，故尚非正确性 PASS。High-Reuse ownership（L55–65/88/204/232）及旧 IR 输出路径仍待恢复/隔离。Coach 仅提供定位及自检提示，无目标修复代码。可迁移自检：结构修改先明确新 carried state 集合，再按初始化、消费、更新、退出四条路径逐一核对，并分开检查整数地址与布尔 mask。经前轮提示修复，尚无独立编译/实测；无源码改动、代跑或后续阶段激活。

## 2026-11-28 · S04 learner KV 初稿收敛及匹配对照准备

- Learner 自我诊断：起初未明确 K-only→KV 的状态合同，为减少重复代码临时转向 KV，造成两版 def-use 混杂；非新流水线机制缺失。Learner 最终源码已推送至 c8a6ecbb806e6086f23d0c737270025fdd1f5b49，文件 sparse_main_gluon_k_prefetch.py 实为 KV/Low-Reuse，blob e0f8074207fda883b709b1a4050aa1071fa2bd8b。静态复核首块 V 地址、next V mask、K/V/blk 跨轮及 count=1 路径均已修正；仍须 High ownership 恢复。核心 KV 由 learner 完成、经逐轮 coach 提示，不记独立无辅助正确性或性能。
- Learner 明确委托 coach 基于本人代码派生 K-only 与 KV matched pair，不另写算法。交付本地 patch 和两份完整文件（未向远端修改 learner 源码）：K-only blob 308000211477708641f64c41fae72b11d351c5e4，KV blob b4251a104f250c99cb5850781d53cecc6547d4fd；两版共同恢复冻结 Q Hoisted High 的 pid/head/mask/grid，保留 learner 计算体、layout、接口、N−1 稳态及尾块；K-only 取消 V 跨轮，稳态及尾块按 blk_cur 恢复 token/valid mask 并加载当前 V；KV 保留 learner 的 V 预取及更新。隔离两版 IR 路径、修订过时说明，保留原 kernel symbol 兼容现有入口。K-only 额外 metadata 重算是必要设计取舍；两版间的物理差异须实测；原 High 基线 Softmax 更新源码顺序略不同，是基线对照的额外可能混杂。实际仅通过 Python AST 及临时树 git apply --check/round-trip，未做 Gluon 编译/GPU；交付尚待 learner 本地应用与提交。S04 active，S05/Gate/C06 不激活。

## 2026-11-28 · S04 编译证据前的资源反转假设

- Learner 在阅读新 IR 前提出：K-only 的 mask 可能一直存活到 V convert_layout，且 n256 V 变大使 KV 额外状态压倒 metadata 重算成本。Coach 区分全局 Tensor 与 CTA Tile：三个 fixture N/Hq/Hkv/Ksel 分别 34/4/2/2、256/32/4/2、130/32/4/8，均 M16/N16/D64，单块 V/K 与 mask 的逻辑 shape 恒为 16×64；G 与 N 不直接增加单 Tile 的存储，Ksel 也不等于并存 Tile 数。源码 mask 最后消费者为对应 gl.load，而非 convert_layout；物理 predicate/address liveness 与调度仍待证。K-only 的 current V metadata 临时值与 KV 的额外 next V live range 是合理竞争机制，但不能直接解释跨 fixture 反转。n256/n130k8 同 G 且反转，优先核对 stride/参数特化及 lowering（仅候选，不宣称原因）。Learner 首读 TTGIR 仍待完成，未修改 Kernel 或代跑。

## 2026-11-29 · S04 nvdisasm 工具补学（尚待 learner 首读峰值）

- 从昨日已归档 final_20261128T151530Z 的 N128 K-only SASS 开头实际行讲解 Cubin→nvdisasm→SASS（静态，不需 GPU）与 NCU runtime counters 的区别。CUDA 12.8 官方工具说明：https://docs.nvidia.com/cuda/archive/12.8.2/cuda-binary-utilities/index.html 。`-g` 依赖实际 line info；当前文件抽查未见 Python 源码行关联，不能依靠 `-g` 保证定位。`-lrm count` 的 GPR/PRED/UGPR/UPRED 分列不可相加当 num_regs；真实 `.sectioninfo SHI_REGISTERS=128` 与逐 PC GPR live count 是不同量。Peak live 为静态 CFG 相关分析，不是 runtime sample；allocated 决定驻留资源需求（还受分配粒度与其他资源约束），不会随指令位置动态归还 CTA 寄存器。分配与 peak 的差不能直接归因为浪费，需考虑操作数/控制流/调度等约束。
- 首读动作：在四个既有 SASS 中按右侧第一列 GPR # 找峰值与 PC/指令，查看峰值附近指令；对比 N128/N130 两个变体的 peak 与 allocated 方向。此轮只教学工具/最小读取命令，未先提取目标峰值或宣称 learner 掌握，未执行 GPU、未修改 Kernel。S04 active，专题收口后回归实际预取指令验证。

- 2026-11-29 工具阅读支架：learner 反馈 SASS 全文阅读负担较重，改为问题驱动的局部窗口。实际 N128 K-only PC 0810–0880：IADD3/LEA/LEA.HI.X 构造地址，@P4 LDG.E.64 R6,[R4.64] 读取 R4/R5 地址、写 R6/R7 数据，另一次 @P0 LDG.E.64 R12,[R10.64]；GPR live count 13/14/15/15/16/15/13/11。只说明 def-use 与地址临时值死亡的可能关系，不从总数断言具体寄存器死亡，也未确认属于 Q/K/V 哪一项。教学后用现有四份 SASS 的第一列 GPR count 定位首次峰值并取局部指令窗口，learner 首读峰值方向及指令类别；不要求通读全文、不新增 GPU 实验。昨日 nvdisasm 安装为 ~/.local/cuda-nvdisasm-12.8/bin/nvdisasm，直接命令需 PATH 或绝对路径；之前示例 kernel.cubin 不是实际文件名。

- 2026-11-29 S04 静态峰值首读：learner 执行只读 awk 并贴四份真实 SASS 的峰值窗口，提出 NCU GUI 阅读更清晰。Coach 从已推送原始 .sass 独立核验：N128 K-only allocated/peak=128/111（PC 2790/27a0/27b0/27c0）；KV=161/141（26f0）；N130 K-only=157/132（2870/2880）；KV=154/130（26c0/26d0/26e0/26f0/2730/2740）。N128→N130 K-only allocated +29、peak +21，KV −7、−11；两种序列长度下相对顺序在静态 peak 上也反转，不能仅归因于物理编号/分配策略，亦不能将 allocated−peak 直接视为浪费。窗口混合 HMMA、LDS、PRMT、FMUL/FFMA、predicate 等，不能据此单独确定对应 QK/PV 或证明哪个 tensor 是根因；不同 cubin PC 不可直接对齐。Learner 的工具选择建议有效：nvdisasm 做离线批量/静态定位，NCU Source 用于有行信息时的交互式 SASS/PTX/源码映射及动态计数；NCU 的 Live Registers 仍是静态分析，并不因 GUI 而变成运行时采样。当前无新 NCU report；不为此支线重复采集。静态寄存器专题可收口，回到 S04 真实 next/current load def-use、loop backedge 和边界验证；不宣称 S04 已验收，不激活 S05，不代跑或改源码。

## 2026-11-29 · 性能调查工具选择反馈：NCU GUI 优先

- Learner 再次指出即使已缩小到局部 SASS，纯文本人工 def-use 阅读负担仍然过高，提出后续默认使用 NCU。Coach 调整支架：面向人工 Kernel 性能调查优先 NCU GUI Source（源码关联、SASS Register Dependencies、输入/输出 producer-consumer、Live Registers、动态 Source Counters 与 PC Sampling）；原始 SASS/nvdisasm 保留给离线二进制核验、缺失报告或源码关联、CFG 与脚本批量统计等确有必要的情况。以理解物理依赖、证据判断及优化设计为目标，而非人工遍历汇编。此为教学工具选择反馈，不是 learner 机制能力缺口，也不是修改课程范围。
- 当前 S04 优先准备 matched High/K-only/KV 的定向 NCU 报告，先核对实际编译身份和源码关联；用 GUI 由 learner 首读 Load→直接 consumer，静态依赖与动态 stall 分开，正式性能归因仍留 S05。现有四份 SASS 继续保留，不重复 liveness 实验。尚未采集新 NCU、未完成 load 身份/first consumer 核验、未修改 Kernel；count=0 防御路径仍未完成，S04 active，S05/Gate/C06 未激活。


## 2026-11-29 · S04 NCU Source 预取机制与三版等待首读

- 原始报告：`runs/p3_c05_s04_prefetch_ncu/run_20261129T014733Z/{high,k_only,kv}.ncu-rep`，远端原始提交 a8d6bde965686a04dc6a002db75370b2c489a372。Learner 亲自采集并在新版 Windows NCU GUI 首读。匹配 Cubin 与输入的既有核验保留；本次 coach 没有运行实验或独立打开二进制 Report。GUI 工作习惯：五个按问题划分的 Source Profile（01_Dependency、02_Stall、03_Memory、04_Registers、05_Instruction），左右保留源码/指令与定位列，按需开启少数指标及底部依赖分析器，不全选所有 Stall；GUI 优先，nvdisasm 补充。
- Learner 追问 gl.load 为什么两条 LDG、Predicate、地址偏移，理解 BlockedLayout [1,4]×[4,8]×[4,1] 的 CTA 基础覆盖 16×32，而实际 FP16 Tile 16×64，每 Lane 两组各4元素；第二 LDG 偏移 0x40 bytes（32 FP16）。Predicate 控制实际有效加载，两个 predicate 编号不证明逻辑不同。Coach 讲解 PRMT 线程内字节重排、STS/LDS 跨线程 layout 转换，以及 RAW 与地址寄存器 WAR 的区别。Learner 要求证据而非定性猜测，随后明确应追踪输出寄存器直至下一轮使用；此为经支架恢复的证据方法，不记独立完整调查。
- 真实归档 `runs/p3_c05_s04_liveness/final_20261128T151530Z/n128_g8_k2_c2_k_only.sass`：Next K GUI 对应 0x1ac0/1ad0 LDG 写 R52–55；0x2aa0/2ac0/2ad0/2c80 PRMT 读这些寄存器，写 R44–47；0x2cb0 BRA 回 .L_x_3，下一轮 0x1b10/1b30/1b60/1b70 PRMT 读取 R44–47。该静态证据支持部分跨轮数据准备；0x1b10 覆盖 LDG 地址 R40，存在 WAR 关系，但实际 scoreboard 等待类型/归因仍需 GUI 核验。Coach 先前把 758/762 分类为 loop/epilogue 与把可能的编译器调度说成事实，后纠正；不能凭 source correlation/行号确定真实 CFG 或具体 compiler pass。
- Learner GUI 首读 Attributed Stalls（Long/Short Scoreboard not-issued 归因采样，非 cycles）：High loop K=206、V=30；K-only prefix K=14、loop K=6、loop V=18、epilogue V=2；KV prefix K=7、prefix V=40、loop K=130、loop V=32。按所报告 Load 位置合计 K/V/总：High 206/30/236，K-only 20/20/40，KV 137/72/209；需复核是否仅相应 LDG 而非源码行混入其他 producer，以及全局采样口径。High loop K 两条 LDG 各25600次；K-only loop K 各21504次；预计 prefix 各4096，尚未复核。报告 allocated registers/thread 118/128/161。Learner 自行提出 V 虽未显式跨轮预取，可能因更多独立任务覆盖而减少暴露等待；真实源码还支持 blk_cur 跨轮携带令 V 地址链与 blk_next 分离，均未证为 V 采样变化根因。KV 样本相较 K-only 反增，是新调查现象，不是 KV 性能退化或 occupancy 根因已证。正式 timing/全局 stall/occupancy/因果归因留 S05，经授权才启动；当前只做必要结构诊断，count=0 防御仍未完成。未改 learner-owned 源码，未代跑，未激活 S05/Gate/C06。

- 同轮 learner 主动纠正 coach 将 KV 局部 Attributed Stalls 反增过快推演为综合性能变差及 ILP/TLP 归因：该质疑正确，属导师证据层级错误而非 learner 缺口。回读 resources.csv、profile_one.py、stdout_stderr.log、ncu_sections.txt 及 runs 目录：N256/G8/K8/cap8 输入及 cubin 身份匹配，三版 118/128/161 regs、0 spills、4096 B shared；本次明确只采 SourceCounters，clock-control none/cache-control all，各 5 passes，未发现三版正式匹配热计时或可读全局 scheduler/occupancy/warp-state 数据，不能从 raw 局部采样数推断整体性能、实际等待周期或唯一机制。N130/G8/K8/cap8 资源为121/157/154 regs，K-only/KV 顺序反转，亦不可将单个 specialization 资源排序推广。后续遵循 S04/S05 合同：当前保留结构与定向诊断证据，先完成 count=0 防御；经明确授权进入 S05 后 Delay-first matched timing，再按实际现象选最窄全局及局部 counter，允许 K-only/KV 任一胜出。未代跑或改源码。

- Learner 在收到局部归因数据后自主明确评价逻辑：先核对结构修改是否实现预期局部机制，再检查该变化能否带来全局优势、优势如何随工作负载维度变化，以及额外资源/工作量代价在哪些范围可接受。Coach 认可其与 TASK S05/G05–G07 和 CUDA investigation playbook 一致，补充：局部样本下降不直接等于局部真实等待时间下降；全局以 matched timing 为目标证据，按实际差异选择竞争解释；资源代价需考虑驻留阶跃、约束与跨配置稳健性，不预设任意百分比为可接受，也不要求所有 counter 同时改善。后续拟从代表性 N/有效 count 与已知 N%16 specialization 两轴开始，必要时才扩 G 等，保留不确定/回退区间；具体实验矩阵和阈值由 learner 在 S05 授权后提出并审查，本条不是实验结果或新单元激活。

## 2026-11-29 · Prefetch 首轮匹配热计时：局部收益未转化为普适加速

- Learner 确认优化评价方法，coach 更新 CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK §6（3bb6a5f），并按明确委托新增机械 benchmark/runner（1dac91e），未修改核心 Kernel。Learner 亲自执行并推送 run `runs/p3_c05_s05_prefetch_performance/run_20261129T065506Z_yOJSDxqK/`，原始提交 f9ca8bfdf85ebad6a3637d1b10f4e7dd0917f96e，exit=0/tee=0。Coach 回读 summary、六组 manifest/cycles/blocks/correctness；三轮平衡顺序、每组360 Event样本（全2160）、single-call Graph 同址热 replay、16MiB eviction attempt 后 warmup。每 block 前后 SM/memory 快照1200/6500 MHz，温度51–79 C，最大轮内 block median 漂移0.543%；非连续锁频证明或独立跨日复测。N<=256 双 Oracle，N4096 selected-query-group all-head spot Oracle；所有六组 direct/graph 检查通过，K-only/KV vs High 全量 O/LSE exact parity。合法 count>=1，非空支持防御验收。
- High/K-only/KV 跨轮 mean of block medians (us)：N256 cap1 25.799/24.845/27.313；cap2 34.799/34.608/39.125；cap8 77.860/78.642/89.023；N130 cap8 37.190/40.797/39.694；N4096 cap2 521.803/510.652/593.731；cap8 1412.215/1412.075/1648.613。K-only 相对时延变化 -3.70/-0.55/+1.00/+9.70/-2.14/-0.01%；KV +5.87/+12.43/+14.34/+6.73/+13.78/+16.74%。每轮 KV 均退化，K-only N4096 cap8 三轮相对差跨0；N256 cap1 无跨轮预取仍更快，不能归因于跨轮预取，K-only 收益随 cap 增大反而减弱。Learner 初判“全面落败”，coach 纠正为 KV 全面退化、K-only 小幅场景收益但无普适优势；需 learner 再提出机制解释，不把 coach 的统计复核算独立掌握。
- N256 cap8 五个输入 hash 与此前 SourceCounters report 一致，三个 Cubin SHA 也一致；K-only K归因采样206→20、K/V合计236→40但热时延+1.00%，有力反证局部 sample 改善即可推断全局收益；不能将两个不同采集口径的量直接作耗时分解。N256/N4096 regs=118/128/161；N130=121/157/154；全0spill/shared4096。N130 与 N256 同时有规模、support分布和特化差异，排序反转不证明寄存器为唯一原因。下一步按实际时延选择全局动态工作与 scheduler/occupancy 等最窄对照，先由 learner 提出竞争假设；无需重扫全部 SASS。现有证据是探索性合法输入 benchmark，S04 count=0 仍待，未激活 S05/Gate/C06，边界修复后须核验 Cubin/重测必要配置。

- Learner 明确要求将 N130 非整除/尾块特化从当前 Prefetch 失败归因主调查排除（保留原始证据，后续必要时独立回访），聚焦 N256/N4096 整除配置；要求 coach 先私下预审证据可解释性，但不提前公开根因、候选排序、目标 counter 组合或完整调查答案。下一独立对话从真实计时总表出发，由 learner 自主选择第一项调查问题、提出竞争解释与验证预期；coach 教工具操作、指标口径及未知机制，必要时才提供逐级支架，不以预审路线约束 learner。导师已回读三版源代码、N256 cap8 PTX 与既有热计时/局部采样，具备进一步诊断条件，但当前缺匹配全局动态工作/调度等实测，不能声称完整根因已证。预审假设不写入 learner 可见答案；不新增章节/改变 Gate/激活 S05，count=0 防御仍待完成。

- Learner 明确授权先准备中性补采执行器并亲自运行归档，以便 coach 在学习对话前做不泄露答案的证据预审。新增 `runs/p3_c05_s05_prefetch_performance/collect_prefetch_ncu.sh`（c84ae4f），五组整除配置×三版，复用既有 S03 standard 12 sections 和本轮 benchmark fixture/launcher；核对输入、source、Cubin、资源与 grid，保留 ncu-rep、raw CSV、SASS、命令、环境和失败日志，不生成候选排序/归因摘要。NCU replay/cache-control all 与 hot timing 口径不同，不能直接等价。尚未实际运行或获取新数据；不承诺单次采集足以证明唯一根因。待 learner 推送后先审查数据完整性及预审充分性，仅反馈是否可开展自主调查、必要补采范围，不披露推断；正式阶段状态不变。

- 2026-11-29 中性 NCU 补采 run `runs/p3_c05_s05_prefetch_performance/ncu_20261129T074105Z_pC02eWCS/`，原始提交 d44154b67e29953f1abbd2d12d65778da18e7d13，整体 exit=1、tee=0。N256 cap1/2/8 三版与 N4096 cap2 High/K-only 共11份 report+raw CSV，日志11个完成标记；N256九份输入和 Cubin hash 已逐一对照 benchmark manifest/resources 验证。N4096 cap2 KV 在 NCU 采集前报 application error code 11，未证根因，cap8 三版尚未执行。Coach 已首读11份 raw CSV，确认 N256 足以开展主体自主调查，有待补全规模验证；不归档或公开导师假设排序及归因结果。新增 collector `--remaining`（4a6eca2），仅补缺四份到新 run，首错停止，保留原始现场，不重扫既有11份；若同一故障再次出现先诊断环境而不自动重试。未运行 GPU、改 Kernel 或改变课程状态。

- 2026-11-29 剩余四份 NCU 补采成功：`runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/`，原始提交 fb84093dc5b99577298265249b1f976a32a69c13，exit=0/tee=0，COLLECTION_COMPLETE=4。与前一批合计15/15报告、raw CSV、SASS；两批 NCU 2025.1.1、12 sections，kernel replay、cache-control all、clock-control none、launch-skip10/count1；新批各37 passes。Coach 交叉检查五组十五版的输入 hash 与 Cubin、读取全部 raw CSV；核对计时单位及统计范围，完成跨规模定量预审。现有证据足以启动 learner 主导失败归因，不要求预先补采或改 Kernel；完整机制及唯一根因仍需按 learner 实际调查/必要反证判定，NCU replay 与 hot timing 不混用。为保留自主调查，不记录/公开预审的具体指标变化、候选解释或路线；新对话应按原始 CSV/报告独立复核而非假定能恢复隐含答案。前次 code11 已成功补采，根因未知，不开展无关故障支线。N130 排除，当前 S04 active/count=0 防御待完成，S05/Gate/C06 未激活。Learner 首读、假设、选工具及指标和归因由本人主导，coach 只补必要知识和工具、审查证据，收口后再对比预审；不把预审作为已掌握证据。


- 2026-11-29 · Prefetch Failure Investigation（learner 主导，H1 首轮）：Learner 从热计时自行识别 K-only 小 cap 收益随 cap 增大减弱、KV 普遍退化，提出寄存器压力、流水线调度自由度、编译结果三种竞争解释，自主优先选择 N4096/cap8 的 Launch Statistics/Occupancy 验证 H1，并指出 High/K-only 驻留不变而 KV 下降。Coach 纠正：原始 NCU CSV achieved occupancy 分别 32.8312%、32.8452%、24.6022%，KV 相对下降约25%而非一半。SM86 每 SM 65536 个32-bit registers、48 warp，当前 CTA=4 warp/128 thread；按 256 registers/warp 分配粒度，118/128/161 regs/thread 等效 120/128/168，15360/16384/21504 regs/CTA，理论寄存器限制 4/4/3 CTA、16/16/12 warp，理论 occupancy 33.33/33.33/25%；128 是四 CTA 的上界。Learner 主动提出阈值计算需求；具体公式与实际数值由 coach 补充，不能计为独立推导。H1 的资源→驻留损失链得到支持，尚未证明它对热时延的贡献或排除其他解释；此前 4→3 需单 CTA 速率提升 4/3 仅为独立线性吞吐模型，不是 GPU 性能定律。原始证据 ncu_20261129T074808Z_fyf2xZgy/n4096_c8_{high,k_only,kv}_raw.csv；未运行新实验、未修改 Kernel，S04/count=0/S05/Gate/C06 状态不变。

- 2026-11-29 · H1 后续：learner 自主选择每周期发射效率作为驻留损失是否影响执行效率的证据，并首读 N4096/cap8 三版，正确给出 KV 约−12.5%、K-only 约+7%。Coach 原始 CSV 核验 smsp__issue_active.avg.pct_of_peak_sustained_active=61.156802/65.475088/53.512507%，相对 High +7.06%/−12.50%；分母为 scheduler active cycles，不是有效数学吞吐率。KV 驻留下降伴随发射效率下降支持 H1，尚不能证明寄存器压力是全部发射损失的原因。K-only 发射改善但热时延基本不变是待 learner 自主解释的现象；不预给下一调查指标或归因。无新实验、源码或阶段状态变化。

- 2026-11-29 · Learner 自主提出按时延变化构造反事实发射率基线，再质疑此前只观察局部 LD stall sample 降低、尚未核算其全局收益与代价。Coach 按本人委托计算 N4096/cap8 同一 NCU 报告 Duration 1410.688/1411.616/1648.384 us，在总发射工作量、频率、active 占比不变假设下期望 issue rate=61.1568/61.1166/52.3380%；用 SM active cycles 作近似代理为61.1568/61.1342/52.3032%。实际值高于反事实不等于净加速；固定已观察时延时亦可能反映动态发射工作量不同，模型须核对计量分母。此前 N256/cap8 SourceCounters 的局部 attributed stall samples 不是实际等待周期、内存服务时延或 wall-time 贡献，也不能直接移植至 N4096。Learner 主动质疑证据层级与优化的副作用属有效研究判断；定量归因尚未完成，未预给后续结论，无新实验、源码或状态变化。

- 2026-11-29 · Learner 自主观察 N4096/cap8 Warp State：Wait/Short SB/Dispatch 增加而多项下降；结合 Instruction Stats 识别 K-only 总动态指令约+7%、KV约+2.3%，提出 layout/整数 MA/逻辑运算的额外工作假设，报告综合解释卡点。Coach 回读三份 raw CSV，确认 executed warp instructions=198045696/212179456/202614784，issued=198121451/212254180/202688665；active warps/SMSP=3.939587/3.937876/2.950553，average warp cycles per issued instruction=6.441780/6.014312/5.513763。教学补位：同一统计范围下 I≈A/L，解释单 warp 平均发射间隔减少不等于 scheduler 吞吐增加；T≈W/(S·f·I) 在 active/elapsed 接近、同硬件时可作工作量/速率近似账本，不能证明单一 stall 的因果贡献。Long SB per-issued 分别0.843898/0.357561/0.435727，说明全局归一化等待也降低，非单纯局部样本现象；不是 LD 服务时延或 wall-time 分解。指令类别变化的具体源码归属仍待 learner 核验，不能直接把整数 MA 等同 layout conversion。新版 GUI 通过 Profile > Metric Details 打开原始指标说明（NVIDIA Nsight Compute User Guide §4.6.4），Copilot 非必需。此次综合模型有 coach 支架，不记独立完整归因；保留 learner 的证据选择及假设所有权。无新实验、Kernel 或阶段变化。

- 2026-11-29 · Issue rate 机制补学：learner 连续两次将 Cycle 误述为 Instruction（不是多少 inst 后发射 warp，而是每个 warp 平均经历多少 cycle 发射一条 warp instruction；I 的单位是 warp instructions/scheduler/cycle）。经教学后 learner 正确自主提出 4→3 active warps 时保持 issue rate 需要 L 缩至 75%（减少25%）；这是全部平均发射间隔而非某一 stall，且只保证发射率，未计额外动态指令。Coach 用独立教学例恢复 W/R 模型，接续 N4096/cap8 的 W、L、A 相对成本账，由 learner 解释。单位口误/概念区分仍待独立复核，不记为稳定掌握；无新实验、源码或状态变化。

- 2026-11-29 · 宏观成本账 learner 初判：在 coach 讲解 I=A/L 与 T≈WL/(SfA) 后，learner 正确解释 N4096/cap8 K-only 的 W+7.13%、L−6.64%、A基本不变使净加速消失；KV 的 A−25.11% 是主要观测代价、L 改善不足以补偿，提出避免驻留损失的设计方向。Learner 自主选择继续调查 K-only 的瓶颈是否转移、为何 L 改善有限；提出 KV 共享地址/Mask 可能减少额外指令，尚为假设。Coach 校准：相对倍率非加法增量；W 增加与 L 改善有限是不同研究问题，不需要瓶颈转移也可出现收益抵消；更大 Tile 不保证驻留能力，可能增加每 CTA 资源需求；额外动态指令不证明编译器优化不足。H1 资源→驻留损失已证，H2 调度约束/H3 编译效率仍待机制证据；宏观账本并非独立因果分解。本人解释是在已讲授模型及归一化表支架下完成，不记完整无辅助归因。后续先沿 learner 的瓶颈转移假设选择可区分证据，保留 W 来源调查，不预给根因。未新增实验、修改 Kernel 或改变课程状态。

- 2026-11-29 · Warp State 变化账本与机制补学：learner 澄清增大 Tile 是希望 matched High/KV 落在相同资源阶梯，隔离新增寄存器的驻留代价，而非声称增大 Tile 提升驻留；仍需比较绝对性能与匹配语义。Coach 按委托机械汇总 N4096/cap8 K-only vs High 每 issued instruction 的状态差：Long SB −0.486337、MIO Throttle −0.230047、Barrier −0.049351、Math Pipe Throttle −0.046602，Not Selected +0.073300、Dispatch +0.079678、Wait +0.086845、Short SB +0.144273；全部下降项 −0.813086，上升项 +0.389145，净 −0.423941；报告 L 差 −0.427468，残差约0.003527，未强行归因。Learner 正确识别 Not Selected 是 eligible 未被选，询问 Dispatch/Wait/Short SB 的机制与优化手段，指出缺少指标到设计选择的映射。Coach 据 NVIDIA Nsight Compute Profiling Guide（https://docs.nvidia.com/nsight-compute/ProfilingGuide/）补学：Not Selected 不宜单独最小化；Dispatch 为 ready 指令派发受阻，counter 不指明具体冲突；Wait 为固定延迟执行依赖，可查依赖链与独立指令覆盖；Short SB 为非 L1TEX MIO scoreboard 依赖，常见 Shared Memory、特殊数学或动态分支，区别于 MIO Throttle 的队列容量压力。可能手段是条件化教学示例，不代表本案根因；先定位 producer/consumer、实际动态工作及等待暴露，再决定是否值得优化，不由导师预设路线。无新实验、源码或课程状态变化。

- 2026-11-29 · Learner 自主决定下一调查方向：将 Long SB、Short SB、Wait 统一理解为 Producer→Consumer 未就绪的依赖问题，优先整理实际依赖关系；MIO Throttle/Dispatch 作为伴随观察，不单独开启优化支线。Coach 校准：三类依赖共享提前 producer/延后 consumer/穿插必要独立工作的思想，但硬件路径、延迟和调度约束不同；先在 N4096/cap8 High/K-only 的 Source 页定位热点及真实 producer/consumer，区分 consumer PC samples、scoreboard producer attribution 和静态 register dependency，不能把采样直接作周期或按跨 cubin PC 对齐。具体依赖及优化选择待 learner 原始首读，未追加实验、未修改 Kernel 或改变阶段状态。

- 2026-11-29 · Wait 首读与依赖图补学：learner 自主在 NCU Source 定位 scores/PV 的多条 MMA、NOP 及 l 更新的浮点运算 Wait 热点，提出计算依赖假设，询问是否可逐层分析完整依赖图，并要求 coach 在达到有效深度时主动切换 Short SB。Coach 实读 N4096/cap8 K-only 的 n4096_c8_k_only_sass.txt：0x1100ce7f30/7f70/7ff0/8060（省略共同地址前缀）四条 HMMA.16816.F32 的 R40 累加链，7f60 NOP 实际执行451584次，80d0 FMUL 读取 R40；80a0/8150/8170/81c0 为另一 R44 累加链。说明数学归约依赖与结果延迟、吞吐、专门转发、固定延迟调度区别；NOP 不是已证的一周期等待或编译器失误，具体控制编码/依赖仍待核验。静态 DAG 可用于自动化分层分析，但需结合 CFG/loop-carried、隐式多寄存器 operand、predicate、内存别名/同步和资源时序，不能仅由 DAG 推出实际 stall 或根因。当前热点来自 learner 首读，示例 SASS 由 coach 辅助提取，不记独立定位具体 producer；下一步用 GUI 核对代表 HMMA 的输入依赖及 High/K-only 同语义对照，避免把两版共有的正常 MMA 等待误判为新增退化，然后及时切换 Short SB；不要求人工扫完整 SASS，不追加实验或改 Kernel，状态不变。

- 2026-11-29 · Wait 支线阶段收口：learner 对照 High/K-only 后报告 MMA 等待为两版共有，K-only 整体 Wait 较高，怀疑非主动改变的 MMA 调度受编译行为影响。全局 per-issued Wait 1.182686→1.269531（+7.34%）；没有成对 PC 采样或控制编码的定量证据，不能据此认定编译器退化。Coach 保留竞争解释：其他等待减少改变了计算依赖的暴露程度；局部数学操作未变不保证物理执行环境不变。按 learner 要求与当前边际学习收益，暂收 Wait（机制已讲、微观增量根因未证），进入同一 N4096/cap8 High/K-only 的 Short Scoreboard 代表热点/依赖首读，MIO Throttle 作为伴随观察。不新增实验、修改 Kernel 或改变课程状态。

- 2026-11-29 · Short SB 首读：learner 自主找到 High SASS 行542 FADD（无源码映射）、max、score operand MOV、清零；K-only 的 score operand MOV、K dot、max、LSE 热点，指出不同 SASS 结构难逐行比较。Coach 实读原始 N4096/cap8 high/k_only_sass.txt：High 行532 SHFL.BFLY 写 R65→542 FADD R64,R64,R65（502 all samples/316 not-issued）；行348 LDS.64 R50→359 IMAD.MOV R64←R50（253 all）；K-only 443 LDS.64 R70→447 IMAD.MOV R40←R70（617 all/274 not-issued），444 LDS R72→448 MOV类、445 LDS R44→450 MOV。四个明确匹配的 SHFL→FMNMX max-reduction consumers High 425/427/429/432:480+353+470+299=1602，K-only 531/534/536/540:392+298+389+169=1248；全 Source 导出 Short SB all samples 4484/6595，all state samples 79113/79145。此为局部模式配对、采样份额，不能当硬件周期或完整阶段分解，也未核实所有 source mapping 或 producer attribution；无 source mapping 不等于无依赖，库 reduction lowering 仍在 Kernel 内执行。采用语义/producer 类型聚合而非跨 cubin 行号、PC、寄存器号配对，下一步 learner 用 Attributed Stalls 验证代表 LDS/SHFL producer 并决定是否需进一步全量分组。无新实验/源码/状态变更。

- 2026-11-29 · Learner 主动要求澄清 Stall 在当前指令还是前序指令的语义。Coach 区分 Warp Stall Sampling（等待发生的 PC）与 Attributed Stalls（Long/Short Scoreboard not-issued samples 的 producer attribution），及依赖未满足 vs 当前指令需要的资源不可用/调度未选中；两类采样不可相加或直接当周期。独立短预测：A=LDS R1,[R8]，B=MOV R2,R1，C=FADD R3,R2,R4，若 A 未返回且 B 等待，learner 正确回答 B/A（采样位置/归因来源）。随后恢复 Short SB 调查，优先比较 High/K-only 的 LDS/SHFL/MUFU producer 类别；若 GUI 手工聚合困难可由 coach 辅助机械统计，learner 主导解释。未追加实验、修改 Kernel 或改变课程状态。

- 2026-11-30 · Short SB learner 重看（按其要求重新观察，不回滚实际状态）：High 自主定位行542 FADD←532 sum reduction、FMNMX max reduction、score operand preparation、循环清零等；K-only 定位 score operand/MIO 数据准备、kdot layout、max、lse、PV，提出 FADD/FMNMX 下降但总 Short SB 增加的矛盾。Producer GUI 首读报告 High ktile/blk load、kdot/qtile layout，K-only kdot STS/sync、blk/blk_0、qtile/qsmem；尚无列截图/归因数值，可能存在 Long/Short 列混淆或源码聚合歧义，不认定 producer 增减。Coach 按授权读取同一 run 两版 *_sass.txt 全量按 consumer opcode 聚合 All Short SB samples：4484→6595 (+2111)，PRMT 89→1028(+939)，MOV/IMAD.MOV 782→1497(+715)，HMMA 54→338(+284)，UIMAD 22→236(+214)，IADD3 109→312(+203)，FMUL451→577(+126)，LDS0→82，UIADD3 156→229，IMAD8→53，LOP3 173→68，FADD748→572，FMNMX1602→1395，其他290→208。PRMT/MOV合计增1654（净增的78.35%，非因果贡献）；全状态采样规模近似相同，非周期/服务时延。现有两份 SASS 导出仅含 consumer all/not-issued stall metrics，无 producer attributed columns，目录接口亦不支持直接列出全部文件；未伪造 producer 全量账。下一步需要已保存报告 GUI 导出 Attributed Stalls — Short Scoreboard 的 SASS-level CSV/表格（确认列名，保留 opcode 和数值），或对代表热点核实依赖；不需重跑 kernel。Learner 保留解释和优化决策；未新增实验、源码或阶段状态变更。

- 2026-11-30 · 授权离线 Producer 提取审计：远端 37de0d2 已核验，新增 extraction report、audit JSON、consumer PC CSV、脚本/测试及 planning；NCU 2025.1.1 的 CLI/Python 未暴露归因字段，真实 Producer 数值仍 N/A，非零。官方 2025.2/2025.3 release notes 分别确认 SASS scoreboard dependency 与 dependency table；官方 Source 文档确认 Attributed Stalls 是 Long/Short not-issued 样本的 producer 归因，且 scoreboard 可涉及 RAW、WAR、ordering；不假设所有归因是单纯寄存器 RAW。learner 已用 GUI 观察归因，优先从现有 GUI 导出，不安装/重采集；需验证是否能区分 short-only（混合 Long/Short 不可直接作为 Short），实际表头/版本尚待确认。Codex 脚本 delta 方向为 High−K-only，与本对话 K-only−High 相反，后续统一口径再解释。若一次导出仍不可行，则保留 Producer 全量未证，按已有 Consumer 与局部依赖证据暂收 Short SB，继续 W 调查，不将工具限制变为学习硬阻塞。未重跑、未修改 Kernel、未推进课程状态；本轮仅远端文档/审计核验，未独立重跑 Codex 测试。

- 2026-11-30 · Learner 提供 High/K-only GUI Source CSV，coach 机械全量聚合成功。输入 high.csv SHA256 ebc08e799afedafb6e56fd8492d425221d4917e9e461aa4005ed93432ff8ea7e；konly.csv SHA256 56793811df7f990b1754d6a0790bb4b29d6e54c8019d93a27a724808d5aa26c1；原 CSV 当前为会话附件，尚未入 Git，需保留原样。分别从双表头 CSV 的 SASS 部分取864/1272行，不重复加高级源码；All sampling 79113/79145，executed 198045696/212179456，not-issued Long 4889/1836、Short2526/3071 与原证据一致。GUI 列名 Attributed Stalls 未区分 Long/Short；NVIDIA 官方 Source 文档 https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#source-page 确认合并归因及 scoreboard 包括 RAW/WAR/ordering。按 producer opcode 合并归因 High→K-only：LDG7427→2373，SHFL1340→943，STS1087→3244，LDS954→1883，BAR800→1688，LDSM538→865，MUFU280→341，其他390→473，总12816→11810；总量大于 consumer Long+Short not-issued 7415/4907，不能按唯一采样或时间加减、不能把非LDG全部认作 Short。两版逐opcode动态执行数完全相同：LDG2782208,LDS12574720,LDSM262144,STS3823616,BAR2396160,SHFL4136960,MUFU5498880；计数含 warp execution 而非有效线程访存。与归因增长并列交 learner 解释；不认定具体等待根因、银行冲突或编译器退化。原始附件未推送，派生摘要已归档；无新实验、kernel 修改或状态推进。

- 2026-11-30 · Short SB 初步收口：learner 自主从合并 Producer attribution 识别 STS 为最大增长、LDS/LDSM 等搬运相关增长，质疑是否仅为瓶颈转移，并优先考虑搬运与计算组织；coach 纠正 LDG 实际下降，补学 LDS 普通 shared load 与 LDSM/ldmatrix warp-collective matrix fragment load（https://docs.nvidia.com/cuda/cuda-binary-utilities/；https://docs.nvidia.com/cuda/archive/11.2.0/parallel-thread-execution/index.html）。重新直接读两份会话原 CSV，SHA256、864/1272行、主要 opcode attribution 与动态执行计数均与前条一致。区分依赖等待暴露/时序变化与实际服务延迟或资源吞吐瓶颈：Long SB per-issued 0.843898→0.357561，Short 0.366831→0.511104，合计1.210729→0.868665；MIO throttle 0.496192→0.266145，Barrier 0.691787→0.642436；不能由 STS/BAR 合并归因增长推出 shared 饱和或 barrier stall 增长；同指令计数不保证相同访问模式/冲突/时序，尚不能唯一判定根因。搬运与计算组织是当前证据支持的调查方向，不排除 layout/减少不必要搬运。按已约定止损线结束 Short SB 第一轮机制调查，保留微观根因与 short-only attribution 未证，进入 K-only 额外动态指令 W 的调查（先按类别定量分解，learner 主导语义判断）。未修改 Kernel、未重采集、未推进 S05/Gate/C06。

- 2026-11-30 · Learner 反馈指令级调查主线逐渐散乱，要求重新梳理整体研究逻辑。Coach 综合回顾（非 learner 独立归因）：Hot benchmark K-only 小幅收益随配置消失，KV 各测点负优化，cap1 无跨轮预取不能归因于 prefetch；N4096/cap8 宏观账 W/L/A 区分 K-only（1.0713/0.9336/0.9996，净约1）与 KV（1.0231/0.8559/0.7489，净约1.17），驻留压力是 KV 主要已证代价而非独立单因果证明。K-only 的 L 改善已由 Long SB/MIO throttle 下降及 Short SB/Wait/Dispatch/Not Selected 增加的状态账解释；局部依赖与合并 producer attribution 仅支持等待分布改变，不证明 shared 服务恶化或 compiler regression。回到总问题：预取机制确有局部收益但整体不够；剩余高信息增量任务是按动态 opcode 定量分解 W 增长，再由 learner 判断语义必要性、是否值得改结构，最终工程取舍。无需继续深挖已暂收 stall 支线，不预设新 kernel 方案；S04 active、count=0 defensive 待处理、S05/Gate/C06 未激活。无新增实验或源码修改。

- 2026-11-30 · W 调查启动：learner 质疑前面的 Stall 调查尚未给出明确可实施优化空间；coach 区分宏观核算、微观根因、合法可控优化动作及收益预测。按既有授权重新读取 N4096/cap8 三版 *_sass.txt，以固定列宽 Instructions Executed 及剥离 predicate 后的 opcode 聚合，核对 raw 总量 High198045696/K-only212179456/KV202614784 完全闭合。K-only−High: IMAD +3947264、PRMT +3873792、ISETP +2840576、NOP +2257920、UIMAD +1485056、ULDC +1033472、UIADD3 +967424、R2UR +903168、MOV/IMAD.MOV −1428480、其他 −1746432，净 +14133760；其他两版分别148848640/147102208。核心 HMMA/FFMA/FADD/FMUL/FMNMX/SHFL/LDG/LDS/STS 动态次数相同，不代表所有操作语义/访问完全相同。PRMT/IMAD 增量合计占净增55.34%，是候选定位优先级而非可消除工作；下一步 learner 选择代表新增操作，依据高级源码/IR/SASS 确定其具体语义、必要性、可控性与代价，不直接承诺优化收益。固定 L/A 的反事实只作为预算，不作为真实预测。无新增实验、源码或状态变更。

- 2026-11-30 · 重要教学复盘（learner 明确纠偏）：刚建立初步 Gluon 编程能力，尚不知道 score 等源码操作为何展开成多组底层计算，也无法判断哪组必要/可控制；导师连续从 NCU→SASS 热点/分类→要求判断冗余及优化，跳过源码语义→分布/物理数据流→lowering 的必要桥接，且回复冗长、范围止损不及时。这是教学设计缺口，不是 learner 不会已教内容。远端 f23751f 核验；回查总纲 §1、P3 C05 TASK G01–G07、S04 Start Card、COACHING_PROTOCOL、learner profile（11-01 曾有相似 IR 教学摩擦）、实际 High 与 K-only 源码。建议本轮暂停 W 微观归因与新优化设计，保留全部实测，改为沿实际 kernel 的一个小语义区间主动讲授：K tile 的 blocked 布局、permute/convert_layout→dot_b、mma_v2 及 scale；先说清元素/线程 ownership、逻辑 vs 物理移动、MMA tile/fragment 组织，再以真实 TTGIR/PTX 对应到必要 SASS，最后用 NCU 核对。后续自然迁移至 mask/reduction/online state 等，不要求穷举全部指令或编译器实现；导师完成机械统计和首次陌生 lowering 的示范，learner 理解后再做有限独立迁移与工程取舍。以上为教学顺序修正建议，不改变课程范围/Gate、未宣称补课完成；无新实验/源码修改/状态推进，count=0 defensive 仍待完成。

- 2026-11-30 · 教学深度校准（接续 cf97992，learner 追问最终要求）：不要求脑内精确生成 SASS、完整 kernel 逐指令 DAG、精确预测 ptxas 调度或手工穷举；C05 必要能力是从 Gluon 语义/布局预测物理操作类别，借真实编译产物核对局部指令组及关键依赖，借 profiler 判定重要性，最后判断源码可控性及证据边界。单条指令识别已初步建立，宏观 W/L/A 与部分局部依赖已实践，但 instruction group→source operation 双向对应尚未系统建立；不把后者未教内容作为自主题。教学建议：选真实 High 的小操作区间，导师先完整示范源码语义/shape/layout→必要物理动作→TTGIR/PTX→局部 SASS 寄存器及依赖→NCU 证据，再共同读第二个同类区间，之后 learner 借资料独立迁移到陌生小区间。先形成计算、搬运/重排、归约、寻址/mask 等指令组模型，按必要性逐组扩展，非全量汇编课；局部 DAG 只为关键假设服务，区分语义 DAG、实际寄存器依赖与动态调度。达到能解释、核对、提出可证伪且可控的局部判断后回归 Prefetch 现有证据，若无可信改动则允许不再优化。此为教学执行校准，不新增 Gate、不改变 CURRENT_STATE、不回滚真实学习进度；尚未实际完成桥接讲授，无新实验或源码修改。

- 2026-11-30 · 实际桥接教学纠偏：learner 要求固定正在调查的 N4096/C8/High，指出导师先讲过长的抽象 Layout、后又直接跳到 SASS 指令组/寄存器语义，且未说明如何建立源码对应；明确不希望成为 instruction 专家。以该 case 真实 NCU GUI 行号和 PC 为锚（导出文本行号多10）；NCU/benchmark cubin SHA256 同为 1f993cfd4cb7474514b1a5937064905f5b86ef1c17a6a42efe7912b266867bea。示范 K load：源码 96–102、high.ptx 365–393 与 SASS GUI 312–320；Layout 每线程两组4个 FP16，对应两条 predicated LDG.E.64、间隔0x40、清零实现 other=0。R106/R104 的来源示范可追溯 GUI 45/54/57/60，但不要求 learner 日常逐寄存器远距离回溯；c[0x0][0x1a4] 的 head_dim 语义由 PTX 参数及比较数据流交叉推断，未单独读取 cubin 参数元数据。NCU source correlation 不是严格逐指令语义映射。后续优先以源码→PTX→SASS 局部指令组组织教学，仅对关键依赖按需回溯；先教陌生指令的必要语义，再讲组合与可控性，不穷举位级实现。此为导师教学校准与示范，未验 learner 独立掌握；无新实验、Kernel 修改、状态推进或 Gate 变更。

- 2026-11-30 · 第二次实际教学纠偏（learner 明确反馈痛苦、绝望，要求重新审查培养目标与推进方式）：此前调整到 Gluon→PTX→SASS 仍把工具细节当作学习主线，追溯 R106、常量 bank offset 等成本远超当前目标；导师虽声明无需 instruction 专家，却实际把逐指令解释/双层 IR 阅读作为连续课堂任务，属于教学范围/粒度设计偏差，不是 learner 能力不足的证据。重新核对 AI_INFRA_CURRICULUM §1/§4 P3/§5、Learner Profile 2026-11-18、C05 TASK G01–G07、S04 Start Card：目标是研究型 Infra/Co-design 所需的 GPU 计算组织、显式 layout/data movement、资源/生命周期、可证伪结构优化与证据审查；compiler/IR 属于真实读用的研究工具，不是完整编译器或逐指令逆向必修。建议将课堂主线改为 Gluon 源码→物理执行模型（谁持有、哪里搬运、怎样协作、多少工作、哪些依赖）→少量真实编译证据核对→可控性和取舍。TTGIR/PTX/SASS 按问题选用，不强制逐层贯穿；导师负责定位及必要语义解码，learner 学会选证据、审查关键局部映射，必要才追寄存器；不要求陌生指令逐条翻译、常量 bank 参数逆向或完整 SASS 顺序 walkthrough。优先用已知 K tile→dot_b shared bridge→MMA 和 reduction 形成可迁移的物理模型；地址/mask/control 只补与当前机制有关的知识，保留真实编译证据的有限独立迁移，不额外造考试；之后回到已有 Prefetch 数据和工程取舍，允许停止微观归因、不强求加速。以上为导师提出的教学修订建议与真实反馈归档，待 learner 确认后再调整 Start Card 教案；未降低正式 Gate、未宣布学习完成、未改 CURRENT_STATE/Kernel，count=0 defensive 仍待处理，S05/C05 Gate/C06 未激活。

- 2026-11-30 · 全面学习设计复审：learner 要求先整理、落盘并深入研究先修知识、学习路径与深度，再决定是否更新正式计划。完整研究备忘已在 [C05 findings / 教学深度、先修与路线再审查](../../course_context/courses/phase3/C05/findings.md)（db5a742）归档；本次复核 C02 Handoff、C05 S01–S03 Review、正式总纲及公开资料，确认主线不需重排。建议深度区分 D1 认识、D2 机制理解、D3 借工具独立应用、D4 自主设计/实现/验证；以计算/数据/执行组织、成本、实验、取舍为核心，编译工具按需服务。先独立小例隔离数据交换、warp MMA、layout conversion、reduction 与生命周期，再回真实 High；B/C 依先修灵活安排，若不理解目标 fragment 先教最小 MMA，不按源代码顺序强行推进。已有 C02 reduction/tail mask 等实践可复用，不重新考试。每个机制以能解释物理过程、预测可控改变、核对适当证据并说明局限为停点；独立迁移不要求背指令或寄存器逆向。当前仅研究建议与反馈归档，待 learner 审议；不改正式 Start Card、TASK、CURRENT_STATE、协议、总纲或 Kernel，不启动新单元，无新增 GPU 实验或独立掌握证据。


### 2026-11-30 · SliceLayout 与 expand_dims：区分逻辑轴和显式布局约束

Learner 已正确判断 A→C 仅改变 warp 内 lane 顺序（本例 warp 覆盖不变）；随后反复追问相同 arange 值为何不能共用、既然后续 `[:, None]` / `[None, :]` 已声明轴为何还要 SliceLayout。此为合理的编译器设计问题，不是 broadcasting 不会。Coach 前几轮重复解释物理分布却未回答为何需要显式声明，且错误声称 Gluon arange 必须指定 layout。实读 Triton v3.6.0 `python/triton/experimental/gluon/language/_core.py` / `_semantic.py`：arange(layout=None) 默认 AutoLayout；expand_dims 接受 SliceLayout/AutoLayout/CoalescedLayout，具体 SliceLayout 必须与插入轴匹配；`set_auto_layout` 可将 AutoLayout 约束为具体布局。对显式 Layout A，r/c 数值及 shape 一致但各线程生成值不同；expand_dims 声明逻辑轴并恢复匹配 parent，而非将任意已有分布自动重排。AutoLayout 允许延后布局约束；可用独立 r/c auto arange，broadcast 后 set_auto_layout(offsets, layout_a) 表达最终物理目标（源码级教学示例，未编译）。不将同一个 AutoLayout SSA 值同时沿不同轴扩展且要求不同物理分布的写法保证可编译。此处没有数据搬运的必然性；规则索引可由线程编号生成。下一步回到小型正向练习，不展开 AutoLayout solver 或 SASS。未核验独立实践、未改 Kernel 或运行 GPU。


### 2026-11-30 · Transpose 正向桥接：协同设计及编译阻塞

32×32 FP32 / 4 warps / 1 CTA。Learner 能区分逻辑地址配对与物理持有者，明确直接 scatter 式写入正确但可能低效，主动提出线程内批量写及 Global 中转并判断中转成本偏高，正确指出转换后 Store 地址数值不变但布局必须匹配。Coach 提供 input BlockedLayout([1,1],[1,32],[4,1],[1,0])、output BlockedLayout([1,1],[32,1],[1,4],[0,1]) 及完整示例；learner 明确要求本轮代写/编译，不将协同设计视为独立实现。A 直接 load(r*32+c)→store(c*32+r)；B 在同样逻辑坐标下 convert_layout(value, output layout)，用 output SliceLayout 重建地址，再 store。无需 permute。理论上 A store 相邻 lane 跨步 32 FP32，B 连续；B 的跨 Warp 交换需真实编译核对。独立沙箱生成 gluon_transpose_probe.py，Python 语法检查通过，实际编译尝试因 ModuleNotFoundError: triton 失败；环境 PyTorch 2.10.0+cpu、无 GPU/CUDA 工具链，未安装依赖。提供 learner 在原 checkout 的 .venv 运行的脚本，默认执行 exact transpose 检查和导出 TTGIR/PTX/cubin、资源、静态 PTX 分类；--offline 是编译专用备选（未验证，不同指针对齐特化可能产生不同二进制）。无 GPU 正确性/编译/性能实证；不将静态预测算实测、不重跑旧 Attention、不修改既有 Kernel、不关闭 S04 或激活 S05/Gate/C06。待真实产物后只核对通信路径、资源及地址分布；尚无独立 Gluon 小变式实施证据，后续按自然消费者有限补足，不另设 Gate。

### 2026-11-30 · Transpose 桥接真实编译证据

Learner 本地执行并提交 `2e545ecd7137ebe03d2323b0473d54a1f89a2549`，证据目录 `runs/p3_c05_transpose_bridge/run_20261130T112925Z/`，源版本 `56a05e3c5c8adbad30935d3babf84913918d10ed`。A4000 / SM86 / Triton 3.6.0，A/B exact transpose correctness true。实际资源 A/B 22/24 regs/thread、0/4096 shared bytes/CTA、0/0 spills；静态 PTX 两者 8 ld.global.b32、8 st.global.b32，B 额外 8 st.shared.b32、1 bar.sync 0、8 ld.shared.b32、无 shuffle。B TTGIR 保留 32x32 logical shape 的 blocked→blocked1 convert；完整 PTX 证实 A store lane stride 128 bytes、B store lane stride 4 bytes，同为 8 scalar stores；B shared 地址用 XOR swizzle。理论 aligned scalar warp-store sector 32→4，非实测 transaction、DRAM bytes 或 latency；未测 benchmark/NCU，不宣称加速。原始日志/文本已回读，未独立复算 cubin SHA256。脚本为 learner 授权的导师辅助实现，不计独立实现；不关闭 S04，下一步待 learner 理解证据后迁移 High 的真实 operand consumer，保持 count=0 待办和后续阶段冻结。

### 2026-11-30 · High Operand 数据流迁移与 Prefetch 取舍

Learner 理解 BlockedLayout 基础覆盖 [16,32] 对 K[16,64] 的重复，明确每 Thread 两组 4 FP16；理解 MMA B fragment 的 intra-/inter-warp 交换、B operand replication、普通 v2.b32 搬运宽度、RAW/WAR 同步。High N4096/C8 实际 PTX 102/108/111 源码映射：2 predicated LDG.v2.b32 → 2 ST.shared.v2.b32 → barrier → 8 LD.shared.v2.b32 → MMA，B operand 每 Thread 8→32 FP16，逻辑载荷非 DRAM 或寄存器活跃峰值。前置 barrier 精确依赖未归因。Learner 主动指出不应只关注 LDG，Shared preparation/sync 亦可能进入流水线，并提出以瓶颈判断 Global vs Shared；理解实际 K-only/KV 仅提前原始 tile，主动准确指出 K-only 128 regs/thread 临界值，提前完成 operand conversion 若提高实际寄存器数可能降低 resident warps 进而反而减速。High/K-only/KV 实测 1412.22/1412.08/1648.61 us，118/128/161 regs/thread，NCU register limit 4/4/3 CTA/SM，shared 4096B 一致。下一块 K 8→32 FP16 相当于 4→16 b32 载荷寄存器，额外 12 仅是假定完整同时存活的账，不预测实际编译数。未新增实验或设计实施授权，不将新流水线假设当作已验证。S04 仍 active，count=0 defensive 待收口，未激活 S05/Gate/C06。

### 2026-11-30 · count=0 合同边界修订

Learner 明确认为合法输入不应有 count=0，并同意以 Host 拒绝校验替代 GPU defensive 分支。实际回读 C04 `validate_sparse_main_inputs`，检查每 row 1 <= count <= Ksel、有效前缀一致、local block 存在；C05 High/K-only/KV `forward` 在 launch 前均调用该 validator。源码证据成立，尚未执行本轮非法输入负例，不宣称动态验证 PASS。按批准修改 S04 Start Card / CURRENT_STATE / task_plan 的现行边界，不修改 TASK/Gate、历史记录或 Kernel；不关闭 S04，不激活后续。Learner 询问是否仍需优化，需明确 Prefetch 阶段取舍不等于 Kernel 已最优；新增实验方向需先获同意。

### 2026-11-30 · 正向 Kernel 设计方法的教学复盘

Learner 明确要求学习正规的设计逻辑，并要求反思此前为何没有先做该分析。观察：在固定 High M16/N16/D64、mma m16n8k16、warps_per_cta=[4,1] 的共同分析中，learner 从 Q/K/V ownership、M/N 独立输出、K partial sum/归约、Softmax 跨 warp 代价及完整 operand 数据量逐步理解物理分工；主动提出 split-K 与横切，主动要求逐项量化而非凭直觉选方案，并最终总结先 tile/指令粒度、再计算与数据分工、搬运、寄存器及维度失配成本。导师之前直接提供 Gluon baseline，未先教并审查 MMA tile 与 warp 覆盖匹配；此前过早围绕现有代码的 stall/prefetch 做逆向调查，不能以工程结果替代正向设计能力。现有理论成本账是带引导的共同推导，尚未独立设计或新编译验证。

建议将现有 COACHING_PROTOCOL 的 Architecture-to-Code Design Rehearsal 内核专属细化为可检查的前置设计账：数学 tile/有效工作→硬件指令粒度→CTA/warp 计算 ownership（padding/replication/重复/reduction）→各 producer/consumer 数据 ownership、访问与转换→dtype/同时 live 的资源及 occupancy→实现/证据反证。不是另一套通用流程或新增 Gate；实际针对显式物理控制的非平凡 Kernel，用有限 ledger 支撑 design review，不能仅列术语。新领域先示范独立小例，真实目标由 learner 自己算及选，导师不先给答案。区分逻辑 replication、静态/动态 MMA、理论 payload 与真实 allocation；已有 High 为冻结基线，1W/2W/4W 候选未实测，不能预宣称加速。此为反思与建议归档；正式协议/Start Card 未改，新增实验具体范围待确认，Host count=0 负例仍待运行，S04 active，S05/Gate/C06 未激活。

### 2026-11-30 · 通用设计方法教学正式确认

Learner 要求提升到跨领域能力培养，并批准落盘，强调设计出来必须有人实际使用。正式调整归入现有总纲贯穿能力、COACHING_PROTOCOL 高优先级执行入口/备课/原 design review、S04 Start Card 当前实际停点及状态指针，不另建模板/流程。设计方法先教、目标设计由 learner、实现前审查可比方案与代价、事后核对预测与迁移证据；不要求所有局部任务走重流程。现有共同推导非独立设计证据，尚未验证新规则的实际教学效果。S04 继续通信/SM 驻留账及自主应用，实际新增变体需具体确认；Host 负例待实测，不改 TASK/Gate/Kernel，不激活后续。

### 2026-12-01 · 设计成本账独立练习停点与题设纠偏

Learner E1 指令工作量主要正确，PV 分块轴误写；E2 多次混淆理想数学切分与 MMA 实际输出分布、P producer/consumer、FP16/FP32 与统计层级。题设未逐题重申 MMA 粒度/计算口径是导师材料缺陷，不可直接算 learner 错误；后续带支架完成部分载荷换算。E3 前两行正确，完整 Tile 分摊/载荷/指令数经详细讲解；learner 确认第一张表填完，E3 第1问通信量已讲解尚未独立复算，明确休息。已提供独立阅读的逐题导引 PDF（对话附件，未入 Git），E3-E6 每小题先讲题意、统计对象与层级、所有已知条件、单位和计算方法，再给适当非目标例子，不要求回查聊天或猜题。后续按真实停点续学；不重复已完成练习，不将提示后的结果视作独立掌握，不扩大 Gate。
