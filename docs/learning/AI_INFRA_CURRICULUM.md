# AI Infra 课程总纲：Algorithm–Infra Co-design（2026-11-18 修订）

> 本文是正式跨 Phase 课程范围、顺序、阶段交付、知识依赖与验收范围的唯一 authority。动态状态只读 [CURRENT_STATE](../course_context/CURRENT_STATE.md)，教学执行规则只读 [COACHING_PROTOCOL](COACHING_PROTOCOL.md)，导航见 [LONG_TERM_ROADMAP](LONG_TERM_ROADMAP.md)。本次改的是未执行路线，不重开已通过 Gate，也不授权自动启动章节。历史课程设计可从 Git 基准 [dbe2d49](https://github.com/yza-thu-eiri/msa-lab/blob/dbe2d49d87bc86fd48020b17492c581b9c638a3c/docs/learning/AI_INFRA_CURRICULUM.md) 恢复。旧 P4/P5 编号不得用于新版 task 激活；映射见 §7。

## 1. 目标、深度与学习原则

培养能够主导 Infra 侧技术设计、与算法研究者协同工作的研究者。核心竞争力是研究、分析、架构设计与技术判断；通用工程能力使这些优势能够落地。不是专职 Kernel Engineer 培训，也不是仅阅读技术体系。最终应能参与算法形式设计，建立语义 Oracle，设计与实现 Forward/Backward、训练与推理路径，组织动态状态、任务、资源和通信，联合评价模型质量与系统成本，并审查、接管 AI 生成的实现。课程提供能力底座，不宣称单凭结课即具备成熟生产或原创研究领导能力。

- **基础能力**：缺少它便无法独立判断工程问题；代表性核心亲手实现、调试和验证。GPU 硬件、Tensor-to-Code、Triton/CUDA、数值、训练/推理、通信属于此类。
- **自主设计能力（贯穿基础）**：面对陌生技术领域，能从语义与约束建立模型，掌握该领域的专业设计方法，比较可行的分解、ownership、依赖、资源与代价，提出可证伪预测，再实现、验证、修正并迁移。设计方法本身是教学对象，不假定由 API 熟悉或逆向诊断自然获得。执行见 COACHING_PROTOCOL，不另设课程或 Gate。
- **研究工具**：实验设计、反事实、性能测量、compiler/IR、成本模型等，在不同场景反复自主应用。
- **战略纵深**：KV Cache、压缩/检索、长期信息保留、实时多模态执行、跨模型状态、Algorithm–Infra Co-design；结合真实研究持续深入，不把尚无定论的研究结果当通用课程 gate。
- **局部专项**：特定硬件的极限优化、完整通用编译器、生产框架/通信库重造、全面 persistent megakernel 等按真实消费者和研究价值深入，不自动纳入必修。

Learner 主导问题分析、系统设计、任务拆解、核心实现、原始实验运行和初判；Coach 补足新知识、质疑审查、提供最小 API 支撑；Codex 可处理机械脚手架及归档。允许可修正的错误，不能将 learner 降格为填写代码者。自己曾经掌握且能独立恢复核心逻辑、审查并修复，才具备可靠委托 AI 的基础。以目标、证据和学习价值控制深度，不设刚性小时预算；实际耗时可记录，不作为通过或收口条件。

## 2. 已完成资产及不重复学习原则

| 阶段 | 已经建立的基础 | 边界与消费者 |
|---|---|---|
| P1 | GQA、raw selection→effective support、masked/gathered Oracle、fixed-support manual backward、FLOPs/bytes/AI、Event/Profiler 边界 | 保持冻结 Oracle；Tensor 轴、LSE 与梯度写回在新任务恢复；低精度、生产优化不由历史证据自动证明 |
| P2 | Index→BlockMax→Selection→Main，Routing-KL/detach、mode/resume、单层真实切换、两层 FF/SF/FS/SS 与 population audit | 不再重做全部 Router 实验；保留四层/公平 no-warmup 正式回访；模型级质量与中间指标分开 |
| P3-C01 | GPU 执行、Work/Span、warp/SM、访存与同步、连续/跨步实测 | 无需重开硬件课；在新的算子任务自然调用 |
| P3-C02 | learner-owned reduction、dense FA2 forward、mask/online m/l/acc、4W/8W IR 与性能对照 | 历史正确性不等于任意形状或 production FA；独立迁移仍需训练 |
| P3-C03 | tiled Index BlockMax、canonical Selection、真实成本测量与配置对照 | 同 Midx selection parity 不等于不同 producer support bitwise 一致；保留小 margin 边界 |
| P3-C04 | learner-owned group-fused Sparse Main，fixed/dynamic/full-support 测试，完整基准及指令级调查 | GQA group ownership 已提前覆盖旧 C05 的主要实现；尚缺明确的复用配对与结构性优化闭环 |

证据：[P1 Summary](../course_context/PHASE1_SUMMARY.md)、[P1 Retrospective](../course_context/PHASE1_LEARNING_RETROSPECTIVE.md)、[P2 Gate](../course_context/courses/phase2/GATE_P2/HANDOFF.md)、[C01](../course_context/courses/phase3/C01/HANDOFF.md)、[C02](../course_context/courses/phase3/C02/HANDOFF.md)、[C03](../course_context/courses/phase3/C03/HANDOFF.md)、[C04](../course_context/courses/phase3/C04/HANDOFF.md)。历史 Gate 通过不等于跨周独立熟练、全形状正确或生产级性能。C04 的物理性能归因存在证据边界，优化收益未被预先证明。

## 3. 唯一正式执行顺序

Phase 是内聚工程主题，Chapter 是可以独立收口的能力单元；交错体现在主题的组织和真实研究消费者，而不是任意切换课程。默认完成当章 Gate 后进入表中下一章；Phase 最后一章结束后先完成 Phase Gate/Summary。任何实际改变顺序需明确原因、依赖与未完成事项的承接，并经 learner 确认更新本总纲及状态；不能由历史文档或临时研究自动改变。专项研究和独立训练工程可以并行消费已有能力，不视为主线自动激活。

| 顺序 | 正式 ID / Chapter | 主要产物 |
|---:|---|---|
| 01 | P3-C05 Kernel Design & Physical Optimization | 自主结构性优化、GQA 复用对照 |
| 02 | P3-C06 Custom Operator & Hybrid Autograd | GPU forward + 可信 reference backward 接入训练 |
| — | P3 Gate / Summary | 完整算子工程能力 |
| 03 | P4-C01 Incremental Inference | Cached Prefill/Decode |
| 04 | P4-C02 KV Memory Management | 最小 Paged KV manager |
| 05 | P4-C03 Stateful Attention Kernel | 直接消费非连续 KV |
| — | P4 Gate / Summary | Mini KV Inference Backend |
| 06 | P5-C01 Irregular Metadata & Worklist | Reverse map / packed worklist |
| 07 | P5-C02 Sparse GPU Backward | GPU dQ/dK/dV |
| 08 | P5-C03 Full Training Backend | 完整 GPU 前后向训练与回访 |
| 09 | P5-C04 Training System Engineering | 单卡完整训练与诊断 |
| — | P5 Gate / Summary | Trainable Sparse Attention Backend |
| 10 | P6-C01 Request Scheduling | 多请求/continuous batching |
| 11 | P6-C02 Streaming Execution | 持续输入、队列、取消、背压 |
| 12 | P6-C03 Execution Graph & Compiler | Task DAG 与执行计划 |
| 13 | P6-C04 Fusion & Runtime | 实际 region 执行优化 |
| — | P6 Gate / Summary | Mini Streaming Inference Runtime |
| 14 | P7-C01 Distributed Training | DDP/FSDP/通信工程证据 |
| 15 | P7-C02 Distributed Inference | TP/分片与通信 |
| 16 | P7-C03 State Movement & Offloading | KV 状态搬运/恢复 |
| 17 | P7-C04 System Architecture & Co-design | 真实框架扩展与联合设计 |
| — | P7 Gate / Summary | 分布式案例与跨层联合设计 |

单一主线当前不在 P3-C05 与 C06 之间插课。P4 在 P3 Gate 后优先进入；P4→P5 是合理的教学迁移顺序，不虚构 KV Cache 为 Sparse Backward 的技术硬前置。P6 消费 P4 的推理状态和 P5 的不规则任务资产；P7 消费单设备执行与状态经验。独立项目已完成的对应实践经实际证据审查后可抵扣，不要求重复，但不得从项目存在推定个人掌握。

## 4. Chapter 合同与阶段交付

下列确定的是新增能力、必做核心实践及验收点，不提前锁定远期题目、数值阈值、具体源码、实现方案或 Study Unit 数量。到章前按实际消费者准备 TASK/Start Card，Learner 先拆解；验收前用实际学习证据细化检查条件。

### P3 · GPU Kernel Engineering

始于 P2 Gate，C01–C04 已完成；历史任务入口见上文。C01 的 [CS149 S01–S09 教学索引](phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md) 保留实际学习粒度。

| Chapter / 前置 | 核心问题与新增能力 | Learner 核心实践与证据边界 |
|---|---|---|
| C05；C04 | 如何控制 GQA 物理复用、布局、数据生命周期与资源？ | 以冻结 C04 group-fused baseline 为载体，补非复用或明确较低复用配对；主动提出并实现非平凡计算/数据组织 patch，预判物理变化、校验 O/LSE、测延迟和资源、读编译/Profiler 证据并决定取舍；尽量共用实验，不要求全部候选或速度收益，理论 bytes 不冒充实测流量。普通 Triton 起步，不重复 GPU 理论，不提前给官方实现答案。 |
| C06；C05 | 自定义 GPU forward 如何进入训练？saved state/recompute、梯度与 fallback ownership | 亲手设计 hybrid autograd 并接冻结可信 backward；验证梯度、短更新轨迹、冻结模型 NLL/分布、训练状态/恢复、fallback；分别记 forward 与完整 step 成本。用实际模型路径的正/负 dispatch 证据核 GPU forward 消费、不支持路径显式 fallback/拒绝与 rollback；以非目标 worked example 引入 autograd ctx/save/recompute/gradcheck，与 trainer checkpoint 区分。实际启用 CUDA FP16 前修复 [completed-step 合同 Bug](../course_context/courses/phase2/C05/findings.md)。不提前实现生产 GPU backward。 |

**P3 Gate 验收范围**：算法→Tensor→Tile/CTA ownership 与地址/mask；核心 Triton 设计、拆解、实现和调试；compiler/物理执行与资源取舍；自主结构性优化的原始证据和归因；独立 Oracle、数值合同、公平高效 dense baseline（报告 support/shape 与边界）；Custom Operator/Autograd 与训练集成。工程产物为可信的 Sparse GPU Forward、优化案例及 Hybrid Training Backend。C04 已是第一份可积累的算子案例；C06 后才能宣称 hybrid 训练，不冒称高速 backward。

### P4 · Inference & State Management

从计算扩展到动态状态，使用最小 dense Transformer 作为隔离语义的载体，随后迁移所学不规则 Attention；不必改造全部 MSA 才能学推理。

| Chapter / 前置 | 核心问题与新增能力 | Learner 核心实践与证据边界 |
|---|---|---|
| C01；P3 | 增量计算为何等价？Prefill/Decode、RoPE/position、cache append、shape/cost | 自主设计 cache 接口，逐层实现 cached prefill/decode，验证 chunk/逐步 logits，与 uncached oracle 对照；明确 Nq/Nk、logical q/k position 与 RoPE offset，位置不由物理 slot 推断；区分 prefill/decode 时间、显存、带宽及计算。 |
| C02；C01 | 动态 KV 如何分配、寻址、共享、增长、释放？logical/physical mapping、page table、allocator、ownership | 实现最小 pool、block table、allocate/append/free 与状态不变量；交错请求、容量不足和回收测试；了解 prefix sharing/refcount/COW，代表性共享机制按消费者深化。 |
| C03；C02+P3 | Kernel 如何直接消费非连续物理页？ | 自主设计并实现 paged/stateful attention，不能靠全量连续 KV 物化冒充直接消费；随机 page 映射、位置/mask 与独立 oracle；明确 Dqk/Dv 独立轴及支持范围，若支持不同 Dv 则独立验收；报告容量/实际流量/时延及资源。对照主流推理框架实际调用链，按实际扩展点实践。 |

**P4 Gate 验收范围**：增量数学与执行、position/mask；动态分配/寻址/增长/复用/释放；状态所有权、共享与生命周期；非连续状态直接消费及核心实现；推理性能/内存账本；自主组织完整状态系统与诊断。交付 Mini KV Inference Backend，作为 KV 压缩/检索、长期信息评价与 P6 调度的实验基础。不能宣称完整 serving 或跨模型 KV 已解决。

### P5 · Full Algorithm Execution & Training

保留完整训练作为硬基础：不仅写 forward，还应能主导可学习新算法的 gradient、ownership、训练成本与模型行为设计。

| Chapter / 前置 | 核心问题与新增能力 | Learner 核心实践与证据边界 |
|---|---|---|
| C01；P3，P4 数据组织经验 | 谁消费 K/V？reverse metadata、count/scan/scatter、packed worklist、irregular load | 设计并实现 reverse map 与确定性边覆盖；uniform/hot-block、工作量分布。以代表性实际消费者实现 reverse → worklist → chunked partial O/LSE → stable combine 的完整 forward 链，验证有效 support exact cover 与独立 O/LSE Oracle 等价，计构建、复用、执行及 workspace 成本；等价实证可复用。为实际 forward/backward 消费者服务，非通用 allocator。 |
| C02；C01+P1 backward+P3 hybrid | 梯度并发如何获得写入 ownership？recompute、atomics、partial/slot/combine | 自主拆解并实现可信 GPU dQ/dK/dV；固定 support 梯度与 GQA accumulation、竞争热点、support 外梯度、临时内存；至少有代表性 ownership 对照，判断完整 step 影响；验证含 grad_lse 的稳定 split/unsplit 梯度等价，区分 partial combine 反传与 dKV 并发写回归约。不要求最优 kernel。 |
| C03；C02 | 怎样从 hybrid 迁移到完整 GPU backend？ | 接入真实模型/训练框架，验证 forward/backward、梯度归属、数值精度、训练状态/恢复及模型行为；计完整 train/eval 成本、fallback 与适用边界；完成正式模型回访 R（若已完成则复用）。同有效 support 下用 Main per-head 与 Index selected-support 的 score/LSE 精确重建概率；teacher 逐 head softmax 后平均，Index selected LSE 可由各块 LSE 稳定合并（BlockMax 非 LSE）；明确 valid row/group/layer reduction 与梯度归属；专用 KL kernel/persistent 仅在真实瓶颈与适配硬件时深化。 |
| C04；C03 或独立证据 | 真实训练系统如何运行、测量与诊断？ | 使用现有框架完成或核验单卡训练、精度/显存/activation、梯度累积、checkpoint/resume、性能和故障调查；不重造已有 trainer/DDP。独立训练项目抵扣要求源码/命令/实测和 learner 实际贡献，缺失部分补齐。 |

P5 必修机制的历史原件按需恢复：[V1.5 历史归档索引](../archive/chatgpt-project/2026-07-26/README.md) 中 `02_PHASE_PACKETS_P4.zip` 的 P4-C01–C06 与 `11_PHASE4_SUPPORT_BUNDLE.md`；以本总纲为准，不恢复旧 Gate；研究变体另见 R02/R05。

**P5 Gate 验收范围**：不规则 metadata 与负载；梯度数学→执行依赖；并发写入 ownership、归约/原子与状态重算；完整可信 GPU 前后向；训练接口、梯度/精度/状态和模型行为；完整 step 成本；实际模型回访和研究结论。交付 Trainable Sparse Attention Backend 及实际训练工程证据。

**正式模型回访 R（来自 P2，不取消）**：P3-C06 后先测完整 train/eval 成本，可承受即完成四层传播、FULL/SPARSE 续训与公平 no-warmup；否则 P5-C02 GPU backward 可用后于 P5-C03 完成。严格沿用 [P2 交接](P2_TRAINING_TO_P3_PLAN.md) 的六模式、同 anchor/数据/token 预算、warmup 成本、逐层统计等合同；不声称 forward 加速即训练加速。若真实环境阻塞，记录阻塞和恢复条件，不能将未执行标为通过或无声延期。

### P6 · Execution Systems & Runtime

从单计算/状态扩展到多任务执行。P4 状态 backend 与 P5 worklist/训练 backend 提供真实消费者，先请求/模型层再 GPU 层。

| Chapter / 前置 | 核心问题与新增能力 | Learner 核心实践与证据边界 |
|---|---|---|
| C01；P4/P5 | 不同请求如何分配资源？continuous batching、prefill/decode、request lifecycle | 自主实现最小 scheduler，用同请求轨迹比较 static/dynamic batching；完成、取消、长短请求与吞吐/TTFT/TPOT/tail/goodput；理解 graph 捕获边界。 |
| C02；C01 | 输入持续到达或积压如何处理？producer-consumer、queue、backpressure、cancellation | 实现最小持续输入执行路径及 cleanup；真实或合成的受控到达轨迹、过载/积压、取消和资源回收；状态与请求寿命区分。 |
| C03；C02 | 计算如何降低为可执行任务图？read/write sets、tiling、依赖、liveness、静态计划 | 自主表达一个固定 DAG，包含多 producer/归约/consumer；实现静态执行和 parity，验证非法依赖；对照普通 launch、CUDA Graphs；结合真实 compiler/runtime 调查，不重造通用编译器。 |
| C04；C03 | Fusion、重叠、调度成本与同步的边界在哪？ | 从实际 MSA 或 streaming 区段选择代表性执行优化，对照常规 kernel、graph、静态融合等公平基线；学习 memory ordering、forward progress、终止与资源约束。GPU persistent queue 仅有真实动态调度问题时从 bounded single-CTA 扩到有驻留保证的 producer/consumer；不假设跨 CTA 同时驻留，不要求完整 megakernel 或一定更快。 |

**P6 Gate 验收范围**：请求生命周期与 batching；持续输入、背压和取消；任务抽象、依赖与静态/动态执行；并发正确性（memory visibility/ownership/forward progress）；代表性 fusion/重叠/粒度优化；系统吞吐、延迟、资源与故障/清理证据。交付 Mini Streaming Inference Runtime 和实际执行机制对照；GPU persistent 专项实现不自动成为硬门槛。

### P7 · Distributed Systems & Co-design

从单设备扩展到参数、计算、状态和通信的联合组织；实际训练学习可提前发生并证据抵扣。

| Chapter / 前置 | 核心问题与新增能力 | Learner 核心实践与证据边界 |
|---|---|---|
| C01；P5/P6 | DP/分片与 collective 为何有收益或代价？ | 使用实际 DDP、FSDP 等框架实践 global batch、梯度、参数/optimizer state、通信/计算、显存、checkpoint 和 failure；明确 rank ownership、全局有效分母下的 metrics reduction、per-rank RNG/data cursor 与恢复，区分全局/本地 batch；查拓扑与实际设备，已独立完成者做证据抵扣。不自造 NCCL/FSDP。 |
| C02；C01+P4 | TP/分片如何影响推理？ | 手推并实现或验证代表性双卡 TP 分解、数值同步和延迟/通信；理解 PP/CP、模型/KV 划分与适用场景；不要求全方案集群复刻。 |
| C03；C02 | 状态何时、怎样跨设备移动？ | 代表性 KV offload/transfer 实践，区分序列化、传输、恢复和后续计算；检查逻辑位置、数值、生命周期、失败/恢复和通信成本。跨模型语义兼容不是普通 transfer。 |
| C04；C03 | 如何从 Infra 约束参与算法设计与系统整合？ | 从真实研究问题出发，learner 主导 Infra 侧设计、比较算法形式/计算状态通信代价、完成代表性实现与质量/性能联合实验；结合实际框架扩展点及前序成果。不要求原创突破或生产上线。 |

**P7 Gate 验收范围**：分布式训练的数据/参数/梯度/optimizer ownership；分布式推理与 TP/state 分布；collective、P2P、同步和成本；状态迁移/恢复；计算/存储/通信/调度资源协同；跨层分析；自主 Co-design 与代表性真实实现、质量/性能联合验证。交付分布式工程案例、真实框架集成和综合设计验证。硬件不足须区分未验证与已完成，不用理论冒充实测。

## 5. 贯穿能力、研究与成果

| 能力 | 深度与实践消费者 |
|---|---|
| CUDA C++ / toolchain | 至少一次代表性亲手 CUDA C++ 实现，显式 thread/block、shared/sync、atomic/reduction 中适合的机制，以及编译调试、memory/stream/event；一次 PyTorch extension/custom operator 真实接入。优先 C05/P5 实际任务，具体位置随备课锁定，不重写整套 MSA。 |
| compiler / runtime | Triton/TTGIR/PTX/SASS 真实读用、layout/tiling/fusion/liveness、P6 task graph 与同步；通用 MLIR/LLVM pass 或 GPU OS 按需。 |
| 真实框架 | 从零原型建立机制、再调查真实框架调用链和扩展点，整套路线至少有代表性真实修改/集成（非只有源码阅读）。P3/P5 训练、P4/P6 推理、P7 分布式均有自然消费者。 |
| 系统可靠性 | 从数值正确性扩展到 invariant、状态机、非法访问/泄漏、并发/死锁、取消/资源回收、通信失败/恢复；按实际模块做边界/故障验证。 |
| 跨硬件 | 区分算法不变量、通用执行与架构专属机制；A4000/SM86 为现有证据范围，A6000/H100/其他加速卡不假设等价。有资源时做代表性跨硬件验证；不要求在 Ampere 实现 Hopper/Blackwell 特性。 |
| 专业设计方法与迁移 | P3 计算/数据组织与资源账；P4 状态/容量/映射；P5 梯度与训练资源；P6 workload/依赖/队列/关键路径；P7 拓扑/分片/通信/一致性；Co-design 联合质量与系统代价。各章按实际设计决策教授方法，以既有自主设计、实现和证据验收，不新增题目或独立 Gate。 |
| 性能与研究 | 独立设计假设、控制变量、真实 raw evidence、数值/质量与系统成本账；不以 profiler replay 代替热计时，不将理论 IO 当 DRAM 实测。负优化结果可通过有效调查。 |

专项研究与主线相互消费，不另设基础毕业门槛：KV Cache Compression & Information Retention（未来 query 不可知的状态保留、检索、量化/变换与联合评价）；Realtime Multimodal Execution（持续输入、多模态 encoder/prefill/decode、过载与生命周期）；Cross-model State Transfer（直接 KV、学习映射、latent、prefix、历史重放等比较，不能预设兼容）；Algorithm–Infra Co-design（贯穿各研究对象的设计方法）。研究发现只有产生实质能力缺口或真实路线偏差时才正式修改主线。MSA 已有研究候选按 [MSA_RESEARCH_CANDIDATES](MSA_RESEARCH_CANDIDATES.md) 保留，不自动晋升必修。

成果随章累积，不额外制造 Demo/作品集 Gate。P3 Sparse Forward & Optimization；P4 KV Inference Backend；P5 Trainable Sparse Backend 与训练案例；P6 Streaming Runtime；P7 Distributed & Co-design Case。各成果保存问题、设计、learner 贡献、源码版本、可复现入口、正确性和真实性能/质量边界、失败/取舍及局限。复用的是组件、机制、实验工具和验证方法，不强制合入同一 repo。外部作品集按需整理，区分内部证据、合作保密/知识产权与可公开材料。

## 6. 验收、总结与路线治理

- Phase/Chapter 规划先明确必须覆盖的能力点与工程产物；不提前穷举远期题目、shape、阈值或答案。实际 Gate 前根据任务合同、真实产物及 learner notes 暴露的卡点制定具体任务、输入、允许辅助、可检查通过条件和未证边界，验收开始前确认，不因结果临时降低标准。允许不同正确设计。
- 工程与个人能力分别核验：真实实现/Oracle/性能与复现证据；learner 的分析、拆解、核心实现、诊断与审查行为。足够的已有证据直接复用，不重复考试；不足则以真实消费者或陌生变体检验，不能仅靠定性印象或 AI 成品宣布 PASS。Phase Gate 集中检验能力之间的连接，不重考全部 Chapter。
- Study Unit → 自然 Milestone（仅有独立设计/实验闭环时）→ Chapter Gate/Review/Handoff → Phase Gate/技术 Summary/Learner Retrospective。及时归档、精炼复习，自然提取；下一章明确但不自动激活。每个 Study Unit 通常独立对话，过大时按自然 Milestone 分割，沿用既有 task_plan/findings/progress、Learner Notes 和恢复入口，不新建 SESSION_HANDOFF。
- 原始实验由 learner 执行、先读 raw 再分析；成功/失败均保留，证据含命令、源码/dirty patch、环境、配置、exit status、原始样本、相应 compiler/profiler 产物；端到端范围与等价性需明确。当前 GPU 环境与拓扑先 preflight；资源不可用记录真实 blocker，不伪造。
- 课程无刚性学习小时数或百分比进度触发。Coach 主动在当前问题已回答、额外调查无法改变决策或超出核心价值时建议收口/延期，保留问题、价值、前置、证据与承接消费者。实际学习时间可记录。
- 历史证据/已验收合同保留；明确错误可修正并保留语境。未来范围可合并、删除、迁移或重构，必须明确新增/删除原因、能力是否仍覆盖、承接关系和影响文件；重大偏差果断修订，不为编号维护错误路线。

## 7. 旧→新编号映射（2026-11-18 以前历史引用按旧版解释）

| 旧版 | 新版承接 |
|---|---|
| P3-C01–C04 | 不变；已完成证据保留 |
| P3-C05 GQA reuse | P3-C05 Kernel Design & Physical Optimization（补配对+主动优化） |
| P3-C06 hybrid | P3-C06 Custom Operator & Hybrid Autograd |
| 原 P4-C01 reverse metadata | P5-C01 |
| 原 P4-C02 sparse backward | P5-C02，完整训练集成 P5-C03 |
| 原 P4-C03 task graph | P6-C03 |
| 原 P4-C04 persistent runtime / P4-C05 fusion | P6-C04（按实际瓶颈；persistent 专项条件性） |
| 原 P5-C01 KV/prefill/decode | P4-C01–C03 |
| 原 P5-C02 request scheduling | P6-C01–C02 |
| 原 P5-C03 dual GPU | P7-C01–C03，独立训练工程证据复用 |
| 原 P5-C04 systems papers | 贯穿真实消费者，P7-C04 综合收口 |
| 原 P3 后独立训练实践 | P5-C04/P7-C01，对独立项目可提前实施并抵扣 |
| 模型回访 R | P3-C06 先测成本，可承受即做，否则 P5-C03（P5-C02 后） |

2026-07-26 V1.5 原始五阶段与上表前代路线不是同一版本；三代语义对照及原件路径见 [历史归档索引](../archive/chatgpt-project/2026-07-26/README.md)。历史 TASK/Gate/Handoff 是当时事实，不是新版执行 authority。旧编号不用于新目录/激活；只修改实际未来消费者引用或附版本映射，不重写 raw evidence，并保持已有 task/source 路径可追溯。

## 8. 长期公开技术对照材料（历史研究来源继续保留）

以真实问题选择源码和论文对照；不把论文数字套到本机。以下原有资料定位随新编号更新，不构成额外阶段：

- LithOS (SOSP 2025)：TPC 组织、资源共享与隔离；P6/P7 系统对照，[作者页](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25_abs.shtml)。不同于算子融合。
- MPK (OSDI 2026)：task/event graph 与 GPU resident 调度；P6-C03/C04，[USENIX](https://www.usenix.org/conference/osdi26/presentation/cheng)、[Mirage](https://github.com/mirage-project/mirage)；不把 A4000 当论文已验证平台。
- Event Tensor：动态任务依赖，P6-C03/C04 对照，[arXiv](https://arxiv.org/abs/2604.13327)。与 MPK 不能合称同一系统。
- lithos-metal：Apple Metal 推理与 GPU-resident generation，P6/P7 跨硬件对照，[repository](https://github.com/lithos-ai/lithos-metal)，不是 LithOS 的 NVIDIA 实现。
- MiniMax 官方 [MSA](https://github.com/MiniMax-AI/MSA)（公开 SM100 路径、MIT 主仓库许可，第三方许可另计）：[CuTe](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/README.md)、[FP4 Indexer](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/src/sm100/fp4_indexer.py)、[Top-k](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/csrc/include/sparse_topk_select.cuh)。实际消费者出现、learner 自主设计冻结后才对照；不预先给出官方答案，不要求移植或复刻性能。官方公开实现不等于全部未公开生产系统。Index/Main 的 fusion、Midx materialization、KV-outer、pair packing、local/combine 等尚未验证的候选继续按研究价值处理。

## 9. 硬件与文档职责

A4000/SM86 保留为现有实测基线；共享双 A6000 曾验证登录/设备，但占用、环境、拓扑、NVLink/P2P 每次核验，两张卡不等于透明统一显存。独立训练与 P7 实践按真实可用资源进行，H100/其他设备证据需独立记录。P2/P3 使用既有数据、support、checkpoint；kernel 大 N 不证明长上下文语言能力。未激活章节不预建空 planning，不提前确定接口或实现。

状态以 CURRENT_STATE 为唯一真源；总纲定义课程顺序与合同；ROADMAP 仅导航；Ownership Plan 维护权限；Knowledge Matrix 维护保持/复用；Learner Profile 维护真实学习观察；具体 task/card 在章前准备，旧证据留在原位置。课程修订不授权修改 learner-owned 源码、替 learner 跑实验、自动开始 C05 或变更分支。
