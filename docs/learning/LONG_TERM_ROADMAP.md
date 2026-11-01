# AI Systems 长期学习路线

2026-10-29 更新：learner 已确认路线，Gate P2 已通过；P3 尚未自动激活。以 MSA 为载体，优先建立跨层系统判断能力，
不以穷尽 MSA 训练研究或重造完整生产框架为前提。

详细章节、前置条件、最小实验、验收、工作量与取舍统一见
[正式课程](AI_INFRA_CURRICULUM.md)。动态进度只看
[CURRENT_STATE](../course_context/CURRENT_STATE.md)。

| 阶段 | 核心问题 | 完成边界 |
|---|---|---|
| P1 已冻结 | support 与 Main 的数学是否可信？ | 透明 forward/backward Oracle、性能反例 |
| P2 已完成 | Router 如何学习并影响模型？ | C06 单层诊断/实际切换，C07 两层交互、短续训与 population audit |
| P3 | 算法怎样成为高效 GPU 执行？ | 硬件/测量、Triton/IR、Index/Main、GQA reuse、hybrid autograd |
| P4（深耕路线） | 不规则工作如何获得依赖与执行所有权？ | metadata、backward、task graph；persistent runtime 按瓶颈深入 |
| P5（系统拓展路线） | 执行如何进入推理与双卡系统？ | KV cache、prefill/decode、请求调度、通信/TP、系统论文对照 |

## P3 之后的成果出口与选修顺序

- **C04 检查点 A**：一个正确、可测量、有故障/性能归因证据的 fixed-support GPU Sparse Forward，作为首份算子作品；不是整个 MSA 完成。
- **C06 检查点 B**：GPU Forward + Hybrid Autograd 的短训练闭环，报告梯度、checkpoint、kernel 与端到端成本；不冒称高性能 Sparse Backward。
- **P3 后训练系统窗口**：优先单卡完整训练性能闭环；共享双卡可用时用标准 PyTorch DDP 测量、对照与排障。原 P5 双卡内容重点保留 TP，避免重复造框架。
- **后续二选一先推进**：P4 的 sparse backward/metadata 深耕，或 P5 的 KV Cache/Serving；P5-C01/C02 不以完成整个 P4 为前置。P4-C04 persistent runtime 有明确调度瓶颈再深入。
- 上述检查点是阶段性工程作品与市场检验出口，不替代既有技术 Gate；**不改变当前 P3-C02 的任务与进度**。就业准备不是新必修课，创业任务如有更直接的工程需求可优先。

## 必须保留的模型回访窗口 R

四层传播、FULL/SPARSE 续训与公平 no-warmup 是正式回访任务，不是取消或无限延期。
P3-C06 后先测完整训练/评估成本；可承受即做，否则在 P4-C02 backward 后做。
不把 forward 加速当作完整训练加速。公平性与实验细节见
[P2 交接计划](P2_TRAINING_TO_P3_PLAN.md)。

## 数据与硬件

P2 使用现有小型真实文本；P3/P4 优先复用冻结数据、support 和 checkpoint。
kernel 大 N 测量不证明长上下文语言能力。
P5 引入请求轨迹与通信测量，不自动启动大规模语料工程。

当前 A4000 可继续推进；已验证登录的共享双卡 A6000 先作独立实验资源，再作通信/并行实验。
项目软件、拓扑与 NVLink/P2P 须逐次验证，不假设透明合并显存。

## 后续项目出口

根据实际兴趣选择：小规模真实训练/CPT、长上下文 MSA、compiler/runtime、
推测解码/量化或 GPU 共享。非必修平台工程不反向阻塞主线。

本版在 `learn/phase2` 落地，未来随文档合并进入 `main`；不直接推送学习工作到 `main`。
