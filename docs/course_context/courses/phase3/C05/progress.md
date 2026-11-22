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
