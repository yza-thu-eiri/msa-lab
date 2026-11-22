# P3-C05 · Kernel Design & Physical Optimization

2026-11-19，S00 方案经 learner 确认。章节合同，不是动态状态；状态以 [CURRENT_STATE](../../../CURRENT_STATE.md) 为准。正式路线见 [AI_INFRA_CURRICULUM](../../../../learning/AI_INFRA_CURRICULUM.md)，教学以 [COACHING_PROTOCOL](../../../../learning/COACHING_PROTOCOL.md) 为准。

## 1. Chapter question

**在保持 Sparse Attention 语义的前提下，怎样针对真实物理执行问题自主改变计算组织，预测并验证复用、资源与性能的变化？**

C04 已经实现 group-fused Q-outer Main，并完成正确性、真实 routing 接入和代表性性能调查。C05 不重做 C04，不把实现 group fusion 当作新成果。原 GQA 复用合同尚缺少 matched lower-reuse 对照；本章同时补齐这一证据和主动结构优化闭环，为 C06 Hybrid Autograd 提供可信 Forward 路径。

前置：[C04 HANDOFF](../C04/HANDOFF.md)、[C04 Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)。只读基线：[learner-owned Sparse Main](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py)、[原六配置基准协议](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)、[理论成本账](../C04/S05_THEORETICAL_WORK_AND_HEADROOM.md)。冻结 Oracle：[gathered](../../../../../src/msa_lab/reference/gathered_sparse.py)、[masked-dense](../../../../../src/msa_lab/reference/masked_dense.py)、[support](../../../../../src/msa_lab/contracts/support.py)。

## 2. 语义与工程边界

- Q [B,N,Hq,D]，K/V [B,N,Hkv,D]；Hq/Hkv=G；canonical block_ids [B,N,Hkv,Ksel]、valid_count [B,N,Hkv]。同一 (b,q,hkv) 的 query heads 共享 support，不同 query/group 不假设共享。O [B,N,Hq,D]、LSE [B,N,Hq]。
- 维持原 selected-only、causal/tail、有效前缀、每 head 独立 softmax 与合法输出写入的合同。优化不能改变选择规则、暗中扩张 support 或忽略 LSE；相同输入、有效支持和数值合同下与独立 Oracle 比较。
- C04 当前基线：一个 CTA 拥有 (b,q,hkv)，M 为组内 Query Head，K/V tile 共享；FP16 Q/K/V，FP32 online state/LSE，FP16 P→PV/O；名义 M16/N16/D64/4 warps。数学 block_size 与物理 N tile 目前重合，改变 tile 时必须审查 token 映射和覆盖，不能悄悄改变数学 block。
- 在独立 C05 learner-owned 路径实践；具体源码位置、Host 接口、测试脚手架在 S01/S02 由 learner 设计后确认。不得改写冻结 C04 baseline、Reference、C03 producer 或原始 runs；不预建核心实现。
- 控制抽象按目标选择，不把“普通 Triton 起步”误解为必须用间接写法模拟显式控制。用 Triton 表达 Program/Grid/CTA ownership、逻辑 Shape/Tile 与算法依赖；当问题需要显式规定元素到 register/lane/warp/CTA 的分布、Shared Memory Layout、MMA Operand Layout 或 Ampere async copy 时，使用仓库锁定的 Triton 3.6.0 `triton.experimental.gluon` 直接表达。以 A4000/SM86 为本章目标，聚焦该版本可用的 `BlockedLayout` / `SliceLayout` / `convert_layout`、Shared Memory descriptor、`DotOperandLayout` / `NVMMADistributedLayout` / `mma_v2` 和 Ampere `async_copy`；不扩成完整 Gluon API 课程。区分显式 DSL 约束与最终物理结果：寄存器分配、spill、指令调度及实际性能仍需 TTGIR/PTX/SASS、资源报告和测量确认。
- Coach 先按 [S01 Start Card](S01_START_CARD.md) 的 Teaching Progression 建立新增机制与可用控制手段，再由 learner 主导核心分析、设计、拆解、实现和调试；审查预测、按实际 blocker 补知识，不先代写目标架构/函数树。原始 GPU/Profiler 实验默认 learner 执行并先读、先解释，随后共同归因。

## 3. Study Units

| Unit | 新增学习问题 | 收口产物 |
|---|---|---|
| S01 Kernel Control & Reuse Design | 先学习普通 Triton 主动物理控制的新增机制（非 C04 重讲）；建立必要知识后自主提出相同问题下的高/低复用对照、owner、数据流、物理预测及反证 | 设计与预测、最小比较方案；不写 Kernel、不跑 GPU |
| S02 Learner-owned Reuse Implementation | 自己将新组织映射为 shape/stride/mask/状态/写回，调试与正确性核验 | 独立 C05 实现及独立 Oracle 证据 |
| S03 Reuse Performance Investigation | 对照 CTA 数量、有效/名义工作量、访问、编译布局/资源与真实性能；不把混杂变化误认为单一因果 | GQA physical reuse 对照案例（Milestone A） |
| S04 Structural Optimization Design & Implementation | 由 learner 选择一个真实现象，独立提出结构性修改及可证伪预测，亲手实现并验证 | 结构性变体和正确性证据 |
| S05 Optimization Evidence & Decision | 检查预期物理变化、资源反作用、实测收益/代价和适用范围；基于证据接受、修订或拒绝方案 | 优化案例及 C06 消费选择（Milestone B） |

五个 S 是建议粒度，不是五套后端。若 A 中的自主设计本身已完成真正非平凡的任务组织/计算结构/数据生命周期优化及预测验证，足够证据可抵扣 B；不得仅为凑次数再实现一套，也不得把单纯参数扫描认定为已完成结构优化。每次 S 收口及时整理 Learner Notes、findings/progress 和下一独立对话提示词。

## 4. Chapter Gate：固定验收范围，动态制定具体验收

| ID | 必须验收的点 |
|---|---|
| G01 Physical Control | 能判断普通 Triton 对任务、布局、资源和生命周期的直接/间接控制边界，并以真实编译证据核对 |
| G02 Independent Design | 自主分析、架构设计、分解、接口与 ownership，而非复述 coach 方案 |
| G03 Core Implementation | 亲手完成非平凡核心修改及调试；语义、地址、数值、边界与输出所有权有可信 Oracle/回归证据 |
| G04 GQA Reuse | 同一问题的较低/较高组内复用公平对照，明确 CTA、工作量、物理访问、资源与性能代价和混杂变量 |
| G05 Active Optimization | 从真实现象提出可证伪假设，实施至少一个实质结构改变，验证预期及反证；不要求一定加速 |
| G06 Evidence & Diagnosis | 真实编译、资源、计时和正确性证据的自主调查、测量合同与归因边界 |
| G07 Engineering Decision | 据证据选择保留/放弃或修订，明确失败、适用范围及 C06 消费接口 |

必须交付可复现复用对照、learner-owned 结构性变体、完整优化证据与取舍、可信 Forward 供 C06 消费（可继续使用 C04 baseline）。性能比较保持输入、数学 support、dtype、输出、环境和测量范围一致；把 cache、预热、CTA/名义 MMA 数和资源等混杂因素说清，必要时同轮检查基线漂移，不重跑整个历史 C04 矩阵。延续 C04 合理高效 dense baseline 及独立 Joint 总账边界；只在需要判断系统收益时追加对照，不以单 Main 延迟冒充 Joint/训练收益。原始数据、失败、代码版本/dirty patch、命令与环境均可追溯。

实际 Gate 前依据本章真实学习、产物和卡点制定具体任务、允许辅助、测试/误差与可检查通过条件，验收前确认；不提前锁远期题目或数值，不根据结果降低标准。工程结果和 learner 个人掌握分别核验，足够的历史证据可复用。learner 确认后才能关闭 Gate，并先完成复盘与 Handoff 再准备 C06；不自动激活。

## 5. 明确后置

C06：Hybrid Autograd/训练接入；P4：KV 状态、Paged/Decode；P5-C01/C02：reverse worklist、复杂 KV-outer、GPU backward；P6：跨 CTA task graph/runtime；复杂 packing/local+combine 按实际研究。Gluon 的 SM86 相关显式控制纳入 C05 的有限范围（见 §2），不做完整 Gluon 课程；CuTe/CUTLASS 和编译器改写不默认展开。CUDA C++ 代表性实践仅在真实问题需要更低层控制时进入 C05，否则在 P5 承接。官方 MSA 实现仅待 learner 自主设计冻结且另行同意后对照。不因发现新候选自动扩张 Gate。

启动入口：[S01_START_CARD](S01_START_CARD.md)；执行计划：[task_plan](task_plan.md)。
