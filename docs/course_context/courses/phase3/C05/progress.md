# P3-C05 · Progress

## 2026-11-19 · S00

learner 已确认 C05 备课方案并要求在新窗口正式启动。准备 TASK、S01 Start Card、task_plan/findings/progress；C04 Gate 与 baseline 保持冻结。未激活 S01，未生成/修改核心代码、未运行 GPU/Profiler、未开展官方实现对照。实际启动与后续进度以 CURRENT_STATE 和真实学习证据为准。

## 2026-11-19 · S01 正式启动

learner 在独立网页对话明确授权激活 S01；启动前核对 learn/phase3 与备课提交 c0928d53bac38d73f98d4e85ca59cb1f4666b1ab 一致，CURRENT_STATE 已更新。恢复 C04 冻结基线与教学合同；进入普通 Triton 物理控制机制教学。尚未形成 learner 复用设计、未修改核心源码、未运行 GPU 或编译实验，S02 未启动。


## 2026-11-22 · S01 教学路线修订

- 重新核对 `learn/phase3` 最新正式合同、`uv.lock` 与 Triton v3.6.0 官方源码。确认本仓库版本含 Gluon 的显式 Layout、Ampere `mma_v2` 和 Ampere `async_copy` 接口；A4000/SM86 与该 Ampere 路径匹配。
- 根据 learner 反馈修订 C05 TASK 与 S01 Start Card：Triton 负责高层任务/Shape/CTA 表达；需要显式布局、MMA Operand、Shared Memory/异步数据移动时使用 Gluon；不把普通 Triton 间接影响当成替代方案；CUDA/CuTe 延后到 Gluon 表达能力不足的真实需求。
- 同步 CURRENT_STATE、task_plan、findings。本次只修改教学合同与记录；未修改 learner-owned Kernel、未本机 import/compile Gluon、未运行 GPU/Profiler，未形成 GQA 设计，S01 仍 active，S02 未启动。
