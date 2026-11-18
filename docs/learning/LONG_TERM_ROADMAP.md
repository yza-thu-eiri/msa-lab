# AI Systems 长期学习路线（2026-11-18 修订）

正式课程、固定执行顺序、Chapter ID、验收范围和旧编号映射以 [AI_INFRA_CURRICULUM](AI_INFRA_CURRICULUM.md) 为准。动态进度只读 [CURRENT_STATE](../course_context/CURRENT_STATE.md)。本文仅提供导航，不独立定义课表/验收条件。

目标：主导 Infra 技术设计，与算法研究者共同完成 Algorithm–Infra Co-design；通用工程基础服务研究分析、真实训练/推理和落地，沿途形成可复用成果。

| 顺序 | 主题 | 资产出口 |
|---|---|---|
| P1（历史） | Attention 数学与语义 | 透明 forward/backward Oracle |
| P2（历史） | Learned routing / 模型行为 | 训练与反事实证据 |
| P3 | GPU Kernel Engineering | Sparse Forward & Optimization、Hybrid Training |
| P4 | Inference & State Management | Mini KV Inference Backend |
| P5 | Full Algorithm Execution & Training | Trainable Sparse Backend、训练工程 |
| P6 | Execution Systems & Runtime | Mini Streaming Inference Runtime |
| P7 | Distributed Systems & Co-design | 分布式案例、协同设计验证 |

执行路径：P3 C05→C06→P3 Gate；P4 C01→C02→C03→Gate；P5 C01→C02→C03→C04→Gate；P6 C01→C02→C03→C04→Gate；P7 C01→C02→C03→C04→Gate。每章与 Phase 及时总结、验收；不把 P4→P5 当作技术硬前置，但主线不临时跳章。详细名称见总纲 §3，不在此重复。

沿途专项研究：KV 压缩与信息保留、Realtime 多模态执行、跨模型状态、算法–Infra 协同设计。利用已掌握的能力提前研究，并将实际问题反馈课程。独立训练工程实践可提前开展，经证据核对抵扣对应任务。

模型回访 R 不取消：P3-C06 后测完整训练/评估成本，可承受即做，否则 P5-C02 后 P5-C03 正式执行；见 [P2 交接合同](P2_TRAINING_TO_P3_PLAN.md)。作品集外部包装按需，不成为 Gate。资源及真实框架、硬件迁移、延迟设计具体验收的规则见总纲。

历史旧 P4/P5 引用按当时版本解释，新的 task/激活使用新版 ID。已完成历史证据不重跑、不自动促进源码。后续每章准备单独 TASK 和 Start Card，课程批准不自动激活。
