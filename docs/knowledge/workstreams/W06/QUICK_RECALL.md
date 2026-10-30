# W06 · 90 秒恢复卡｜双层 MSA 与切换决策

> 与 [五章机制深读版](INTEGRATED_STUDY_GUIDE.md) 配套。这里只保留能在下次学习 P3/P4 时快速恢复的结构；原始数字/实验范围请查 [CLAIMS](CLAIMS.md) 和 [QA](QA.md)。

## 一条因果链

**Checkpoint Authority** → 双层 FF/FS/SF/SS 同权重执行 → 上游输入及下游 support 变化 → 切换后的训练恢复 → 同一目标质量下累计成本 → Gate 的限域结论。

![双层迁移](figures/ownership.svg)

## 五个必须能够无提示讲清的问题

| 概念 | 90 秒答案 | 常见误区 |
|---|---|---|
| 四态 | 两层都是 MSA，每层 FULL/SPARSE 组合；**同一权重、不同 Main execution** | 把 FF/FS/SF/SS 当四模型 |
| State owner | 以 layer1 run 管 Main/Adam/step/RNG/data；layer0 只移植 **Index weights**，不给旧 Adam moments | 同 step≈同 optimizer trajectory |
| 层间因果 | FF→SF 上游效应；FF→FS 下游局部效应；SF→SS 扰动后下游效应；四态 non-additivity | support 不变就认为输出不变 |
| 切换策略 | 比 `FF→SS`、`FF→SF→SS`、`FF→FS→SS`；FF→FF 是对照。逐层等待的计算成本也算进去 | 只看第二次 loss jump |
| 证据等级 | 28/28 population 是**冻结横截面**；100步 paired train 是短轨迹；缺完整 held-out 同 cadence convergence | Gate PASS≈长期/生产级最佳策略 |

![切换时间轴](figures/schedule.svg)

## 两句研究结论

**当前 tiny 双层：**最终 population 没观察到广泛 support 级联，四态 interaction 非零；逐层 schedule 的微小质量差未显示足够抵消其额外成本，同步切换可作为当前默认。**不是**“同步全局最优”或“深层没有级联”。

**工程迁移：**模型权重相同、执行控制不同、训练状态所有权明确是不同的合同。进入 P3/P4，要重新核验 Parity、状态映射、数据/精度对齐和真实 GPU 开销。

## 三道主动提取问题

1. 为什么不能将两个 step20000 checkpoints 的 Main/Adam 直接拼在一起？要保留什么、扔掉什么？
2. layer1 support 没翻转，为何 layer1 logits 仍可能变化？`I = L_SS−L_SF−L_FS+L_FF` 衡量什么？
3. 为什么 FS→SS 的第二次跳变更小却不一定更省？请写出 `Cost_FS(Q)` 与 `Cost_sync(Q)`，列出需要一致的起点、horizon、eval dtype 和预算口径。

**证据边界**：历史记录报告 P2 Gate PASS/77 tests、C07 28/28；这张卡没有独立重跑 GPU。更详细的事实、反例和可用性限制见原始 C07/Gate 文档与 [五章版](INTEGRATED_STUDY_GUIDE.md)。
