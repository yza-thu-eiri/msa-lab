# P3-C05 · S02 Start Card — Learner-owned Reuse Implementation

**状态**：2026-11-23 learner 提出尽快完成 S01 并进入 S02，S01 Review 已准备。动态状态仅以 CURRENT_STATE.md 为准。本卡不改变 C05 TASK/Gate，也不授权导师改核心源码或代跑 GPU。

## 本单元唯一问题

**由 learner 自主实现正确的 Gluon Sparse Main，在尽量相同的物理路径中比较 Q Fragment 循环内/外准备；随后补齐 GQA 低复用对照的可实现版本。** 先建立计算正确性、可复现编译和真实物理变化，再按合同进入 S03 性能调查。

## 真实起点与边界

- 先读 C05/S01_REVIEW.md、C04 learner-owned sparse_main_experiment.py 和 frozen C04 Handoff。C04 已完成数学和 Online Softmax，不从公式重讲。
- Triton 3.6.0 Gluon、A4000/SM86；支持 Blocked/Slice/Shared/DotOperand/NVMMADistributedLayout、Ampere mma_v2 与 async_copy。API 仅在实际需要时补最小例子。
- 冻结原 C04、Reference 与已归档 runs；在单独 C05 learner-owned 路径编写，具体路径由 learner 在本地确认。修改核心源码前遵守 AGENTS 的本地 checkout/branch/dirty-state 预检。
- 保持 Q [B,N,Hq,D]、K/V [B,N,Hkv,D]、canonical block_ids [B,N,Hkv,Ksel]、valid_count [B,N,Hkv]，selected-only、causal/tail、每 head 独立 m/l/acc、O [B,N,Hq,D]、LSE [B,N,Hq]、dtype 和数值 Oracle 合同。

## Teaching Progression / learner 工作

1. **Gluon 可运行骨架与最小控制手段。** Learner 自己决定模块/接口、Grid/CTA 与地址/Mask 的表达；使用官方 v3.6.0 最小示例解决陌生 API，不提供完整目标 Kernel。先分清逻辑 Tensor 的 Layout、Shared Descriptor 与 MMA Operand。
2. **正确的完整 Gluon Main。** 按 learner 的组织拆解 Q、selected-block K/V、QK、Online Softmax、PV、O/LSE。每步以真实 shape、数值、数据依赖和必要同步为依据；尽早完成与 C04/独立 Reference 的 O/LSE parity，记录运行/失败原始证据。不得提前宣称等价。
3. **Q Fragment 双变体。** 在同一套 Gluon 实现上，只有 Q Shared->DotOperand 的循环内/外生命周期不同；优先检查新 TTGIR/指令是否真改变 Q local_load/LDSM，随后保留 registers/thread、spill、shared、同步与可用并行度报告。涉及更大物理 lowering 差异必须标注。
4. **GQA 复用对照补齐。** 复用 S01 提出的 CTA=(b,qtoken,hq) 低复用候选，具体 Tile、Padding 与公平实施方式由 learner 基于编译可行性再确定；不能拿增加的名义 MMA 计算混称 K/V 复用收益。若产生真实阻塞再补必要机制，不因单 Head CTA 的不合理变体无限扩展。

## S02 范围与收口证据

- 首要收口：learner-owned 完整实现、独立 Oracle 正确性及重复 Q Operand 的编译前后证据；高低 GQA 复用对照是否可归入同一 S02 实施路径，依据实际代码和工作量按 C05 TASK 明示，不默许省略。
- 保存代码版本、命令/配置、shape/stride/mask、失败及成功原始输出、TTGIR/PTX/SASS 路径和编译资源摘要。性能系统比较归 S03，结构优化进一步归 S04–S05；不在 S02 抢做完整 NCU 诊断。
- learner 亲自运行、先分析报错和证据；导师审查关键不变量、补最小 API/Lowering 知识，不提前生成核心算法实现。需代跑或改 learner-owned 源码须本轮明确授权。

## 独立恢复入口

> 从 learn/phase3 最新 CURRENT_STATE、AGENTS、COACHING_PROTOCOL、C05 TASK、S01_REVIEW 和本 Start Card 继续 P3-C05-S02。S01 理论已讲够，不重讲；先恢复 C04 冻结实现与 learner 已选定的 Q Fragment 双变体目标。由我亲自确定 C05 独立代码组织并逐步实现，导师按真实 blocker 给最小 API 支撑、审查 shape/ownership/dataflow；未经本轮授权不改核心源码、不运行 GPU，不启动 S03。
