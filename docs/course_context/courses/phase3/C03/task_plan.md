# P3-C03 Task Plan

## 当前检查点
S01：Index score → causal BlockMax → canonical Selection 的 architecture-to-code design。当前只设计，没有 C03 Kernel、GPU 数值/性能证据。

## 本章后续（待 S01 learner 确认再细化）
1. [in progress] 复用 P2 已冻结 Oracle，确认 producer / consumer、Tensor 语义和接口边界。
2. [pending] 讨论 tile ownership、causal BlockMax、partial block 和时序；手算小 fixture。
3. [pending] learner-owned Triton Index BlockMax + narrow parity。
4. [pending] Selection tie/local/canonical parity 与全路径成本。
5. [pending] 证据归档、学习 Review、C03 Gate。

约束：不编辑 P1/P2 frozen References，不抢跑 C04/C05/C06，不自动运行 GPU，不默认 commit/push learner work。
