# P3-C05 · Findings

## S00 备课依据与已确认决定（2026-11-19）

- 原 C05 的 group-fused Main 核心设计已经在 C04 完成；未完成的是 matched lower-reuse 对照。C05 增加自主结构性优化闭环，不重复学 C04。
- C04 现有观察（见 [Handoff](../C04/HANDOFF.md)）：N8192/K8 Main 1.839 ms；64 regs/thread、10752 B dynamic shared、No Eligible 42.32%；循环中存在 Q LDSM 重复、跨 warp Max/Sum、布局转换以及 buffer/scratch 同步。不同证据统计口径不可混为时间，H1/H2 未因果区分；这些是候选入口，不是指定优化答案。
- 保留同一数学输入、support、head 语义与输出，先普通 Triton。复用对照可与结构优化共用证据；单纯配置扫描不足。具体 ownership、设计、假设、实现路径及测量细节尚未确定，由 learner 在 S01 以后主导。
- Gate 只先固定覆盖范围，在真实学习后细化任务与通过条件；C06 可选择原 C04 baseline，性能提升不是通过的必要条件。

后续仅写实际设计选择、发现、反证与未决问题；S00 无新实测。

## 2026-11-19 · 教学入口复核

Learner 确认原 S01 提示未有效引导学习，认可区分教学推进与工程设计。修订后受控模拟显示可以直接进入机制讲授，但首轮仍有旧知识重复、冷启动与续学停点混用的风险；本轮以同一二维 reduction 串联控制权和 layout，增加实际 C04 TTGIR 定位与具体可用表达，分开从头和续学入口。项目旧 ZIP/README/manifest 属 2026-07-26 历史版本，与当前路线/代跑合同冲突；按 [Workspace Bootstrap](../../../WORKSPACE_BOOTSTRAP.md) 明确 Git 真源，项目附件是否人工替换须单独确认。记录的是导师教学设计审查，不是 learner 学习进度或 Gate 证据；未新增 GPU/编译实验，不改学习状态。


## 2026-11-22 · 控制抽象选择：Triton 与 Gluon

- **教学纠偏**：此前多轮把“普通 Triton 源码如何间接影响 lowering”讲成主线，导致围绕不能保证的行为反复讨论，未回答工程上如何直接表达执行约束。后续不再用间接源码技巧替代显式 DSL 能力。
- **版本事实**：仓库 `uv.lock` 锁定 `triton==3.6.0`（Torch `2.11.0+cu128` 依赖）；本章目标设备为 A4000/SM86。Triton v3.6.0 源码导出 `triton.experimental.gluon`，其 `BlockedLayout` 显式描述 per-thread/per-warp/per-CTA 分布；Ampere 模块提供 `mma_v2`，要求 `NVMMADistributedLayout(version=[2,0])` 与左右 `DotOperandLayout`；同版本 Gluon 有 Ampere `async_copy`。
- **证据来源**：[v3.6.0 Gluon intro](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/01-intro.py)、[layouts tutorial](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/02-layouts.py)、[`mma_v2` implementation](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/experimental/gluon/language/nvidia/ampere/__init__.py)、[`mma_v2` Ampere-gated test](https://github.com/triton-lang/triton/blob/v3.6.0/python/test/gluon/test_core.py#L1423-L1455)、[async-copy tutorial](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/03-async-copy.py)。
- **可表达/不可保证边界**：Gluon 可显式表达 Thread/Warp/CTA 元素映射、MMA Operand layout、Shared Memory descriptor/layout 与 Ampere async copy；它仍不提供固定物理寄存器编号或无 spill/固定 SASS/固定性能保证。`DotOperandLayout` 是 operand 的分布/类型约束，不是寄存器分配承诺。实际 lowering 和资源仍需编译证据核验。
- **本轮未验证**：未在 learner 本机环境 import Gluon、编译 Gluon kernel 或运行 GPU；API 可用性来自 v3.6.0 锁定依赖及该 tag 源码，不写成本机运行证据。未提出 GQA owner/Tile/Kernel 方案。
