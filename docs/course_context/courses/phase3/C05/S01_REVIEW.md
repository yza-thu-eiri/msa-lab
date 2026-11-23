# P3-C05 · S01 Review / Handoff

2026-11-23。**S01 教学与纸面设计阶段收口，转入 S02 实践。** 本页不是 Chapter Gate/PASS，也不是新编译或性能证据。

## 目标与实际覆盖

- A 任务组织：CTA/Grid Ownership、完整归约与拆分工作的依赖、独立 CTA 与组内数据复用的取舍。
- B 显式数据分布：Gluon 3.6.0 BlockedLayout、SliceLayout、SharedLayout、DotOperandLayout、NVMMADistributedLayout、mma_v2；Global Address/Stride 与 Distributed Ownership 是不同映射。
- C 生命周期：Shared Descriptor、Store/Load、Ampere async-copy 的 Producer/Consumer 依赖、Fill/Steady/Drain；同一 SSA Value 跨循环被重复消费，不保证固定物理寄存器或无 Spill。
- D 性能成本：访存合并、Cache 命中与 DRAM 区分；寄存器、Spill、驻留 CTA/Warp、无效 MMA、同步/调度和实际时延必须分开归因。
- 理解证据：learner 主动解释 Consumer-driven Layout、识别 Spill 与 Occupancy 反作用、对不充分证据拒绝猜瓶颈、主动发现单 Head CTA 与 M16 MMA 的 Padding 混杂。这不是独立 Gluon 编译能力的证据。

## 已有真实锚点与证据边界

- C04 learner-owned Sparse Main 位于 runs/p3_c04_sparse_main_learner/sparse_main_experiment.py；每 CTA 拥有 (b,qtoken,hkv)，名义 M16/N16/D64、4 warps，组内 K/V 与 selected support 共享，O/LSE 每 Query Head 独立。
- C04 代表性 TTGIR 中 Q 的 Global Load + Shared local_alloc 位于 selected-block 循环外，但 Q 的 local_load -> DotOperand 位于循环内、再用于 QK dot。**仅说明该编译结果中存在重复 Operand 准备路径**，没有新 Gluon 编译/运行。
- 所有数值合同、selected-only、causal/tail mask、有效前缀、独立 Online Softmax/O/LSE、原 Reference Oracle 保持不变。冻结 C04 基线、原 runs、Reference。

## S01 实际形成的设计和最小对照

**A. Q Fragment 生命周期——learner 当前优先方向。**

在同一套完整、正确的 Gluon Sparse Main 路径内，构造 Q Fragment 循环内 Shared->DotOperand Load 与循环外 Load 的两个版本；其余 CTA Ownership、Tile、K/V、Online State、输入/输出和数值合同尽量完全相同。旧 C04 Triton 仅为外部基线，不直接用于隔离 Gluon 内 Q 复用因果。

预期可证伪变化：尝试消除 Q 循环内 local_load/LDSM；反证包括编译器重新引入加载、Spill/Registers per Thread 上升、驻留数下降、额外 Layout/Barrier 与性能退化。先验证语义和 IR，再看资源与计时；本设计不预言加速。

**B. GQA 组内高/低复用——learner 已提出候选，具体实现未冻结。**

- 高复用 C04：CTA owner = (b,qtoken,hkv)；每 CTA 处理完整 Query Group，K/V 与 support 在组内共享。
- 低复用候选：CTA owner = (b,qtoken,hq)；通过 hkv = floor(hq/G) 访问同一个逻辑 KV Head，输出仍按每 hq 独立。Grid 数量理论上增加 G 倍；K/V Global Load 请求可能重复、并行机会增加。
- 公平比较的最小输入合同：同 B/N/Hq/Hkv/D/Ksel、block_size、canonical support、dtype、精度/数值容限、O/LSE 语义、环境与计时方法，并由独立 Oracle 检查 parity。
- **未解决但已清楚标注的混杂**：M16 MMA 对真实 G<16 的 Padding；单 Head CTA 的名义 MMA/CTA 成本；不同 CTA 的 Cache 命中与实际 DRAM；每 CTA vs 全体 CTA 的 Shared/寄存器资源。S02 在实际代码分解时确定 Tile 和实施边界，S03 依据真实编译计数解释，不能把混杂的总时延差解释成单纯 K/V 复用收益。

## 收口判断和保留事项

- S01 的必要新机制已讲授，learner 已明确优先级和 Q 生命周期比较路径；**学习/设计教学可以关闭**，独立目标实现能力留到 S02 验证。
- S01 的 GQA 低复用已经有 owner、访问与成本预测，以及明确的公平合同；**还没有冻结最优 Tile 或实现方案**，自然带入 S02 而不是为纸面讨论无限停留。
- S01 未运行新的 Gluon import/compile/GPU/NCU，没有修改 learner-owned Kernel、没有新性能结论。不宣称 C05 Gate PASS。
- 课程体验复盘：导师曾反复解释已懂内容、在 Q/GQA/Stall 之间频繁切换、制造不具备证据的性能选择题；后续按一个明确问题推进，减少复述与冗余关卡。详细个人反馈见 docs/learning/phase3/C05_LEARNER_NOTES.md。

## 下一入口

进入 S02_START_CARD.md：learner 亲自将 C04 功能迁移到独立 Gluon 路径，先取得完整 O/LSE parity；随后比较 Q Fragment 循环内/外，再处理 GQA 对照。Stall/同步专项留作后续 S04/S05 候选，不和 Q 比较同时修改。S02 不自动代跑或修改 learner-owned 源码。


## 2026-11-23 · S01 对原始 11-19 教案的追溯审核补充

此段为原始教案 vs 修订教案 vs 实际收口的追溯核对；**不推翻已获 learner 授权的 S02 active 状态**，但纠正完成度表达。

1. **课程范围的真实变化**：11-19 S01 原教案主线是「普通 Triton 源码控制与 compiler lowering 的边界 → learner 自主 GQA 高/低复用任务组织 → 最小公平对照及预测」。11-22 在 learner 反馈后引入明确的 Gluon 3.6.0 Layout/Shared/MMA/async_copy、A–D 教学主线，属于获反馈支持的教学深化，但显著增大知识范围；不能当作原始计划一开始就要求完整 Gluon 课程。
2. **已完成/未完成的准确区分**：核心机制已讲授，learner 在 Layout/Owner、Consumer、Spill、Padding、Cache/DRAM 与证据不足判断上有实质推理；然而没有独立的 Gluon 编译/代码迁移证据，GQA lower-reuse 仅提出 CTA=(b,qtoken,hq) 候选与混杂，**没有完成原 S01 约定的具体最小公平对照、实施 Tile/接口/fixture/反证计划的全部冻结**。
3. **Q Fragment 研究属于额外主动优化候选**：C04 TTGIR 循环内 Q local_load 是可信锚点，但此观察不证明实际性能瓶颈、固定的 LDSM 削减量或会加速。它与 GQA 高低复用是不同物理变量；同 Gluon 路径中 Q 循环内/外的比较只能证明 Operand 生命周期相关差异，不能替代 C05 的 GQA matched lower-reuse 交付。
4. **实现路径不是逻辑必然性**：Gluon 能在 DSL 层显式表达 DotOperand 与跨循环 SSA 复用，但不保证物理寄存器常驻；为分析该机制可先用独立最小 Gluon QK/Operand 演示校准编译工具，再推进真实完整 Main 正确性。完整 Gluon Main 是当前选择的工程路线，不是证明 Q local_load 问题的唯一可能手段，不能把迁移成本当作必然轻量。
5. **收口性质**：依据 learner 的明确请求，为避免 S01 理论不断延长，允许将实施层需实码才能确定的 GQA Tile/比较细节带入 S02；但原定 S01 设计产物只**部分完成并显式延期**，不得写成“全部达标”。C05 Gate G04/G05/G06 仍需真实后续证据。
