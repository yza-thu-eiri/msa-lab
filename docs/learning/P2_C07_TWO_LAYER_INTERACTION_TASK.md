# P2-C07 — 最小两层稀疏交互

> Active on `learn/phase2` from 2026-10-23. C06 single-layer evidence is closed; do not reopen its
> optional diagnostics unless a trigger recorded in the C06 plan is observed.

## Chapter question

当前层从 FULL 变为 SPARSE 时，它如何改变后层的输入、Router support 和任务 loss？两层同时
SPARSE 的联合路径能否保持可解释的 forward、gradient ownership、KL aggregation 和保存恢复？
在此基础上，同步切换与逐层切换各自需要多少额外训练计算，逐层过渡是否换来足以抵偿成本的
稳定性/适应收益？

## Scope

第一阶段只设计并验证最小两层系统：**两层都构造成 MSA attention，并且每层始终同时拥有
FULL Main 与 SPARSE Main 两条 execution path**。层间差别不在“是不是 MSA”，而在当前 step
选择 FULL 还是 SPARSE，以及各自何时从 FULL 切到 SPARSE。固定同一权重和 held-out 输入，
重放四个 execution state：

| 名称 | layer0 | layer1 |
|---|---|---|
| FF | FULL | FULL |
| SF | SPARSE | FULL |
| FS | FULL | SPARSE |
| SS | SPARSE | SPARSE |

之后只做一段两层 SS 短续训，检查 mode、梯度、KL aggregation、checkpoint/resume。四层、完整
no-warmup、schedule sweep、不同 didx/top_k、长上下文与性能优化均不属于 C07 gate。

两层实验只保留四条必要路径，不展开组合搜索：

| path | 起点 | 中间状态 | 终态 |
|---|---|---|---|
| control | FF | FF | FF |
| synchronous | FF | SS | SS |
| upstream-first | FF | SF | SS |
| downstream-first | FF | FS | SS |

三者从共同 checkpoint、相同 batch/RNG/optimizer state 开始。主问题不是某个 step 省多少，
而是到达最终 SS 稳定状态的总收敛成本：optimizer steps/tokens、wall time 和累计计算。逐层方案
的中间态也计入总成本，不能只比较最后一次切换后的恢复时间。

```text
synchronous:       FF -> SS -> final-SS convergence
upstream-first:    FF -> SF -> intermediate convergence -> SS -> final-SS convergence
downstream-first:  FF -> FS -> intermediate convergence -> SS -> final-SS convergence
```

是否必须等中间态完整收敛、以及“收敛”的数值判据，须在启动正式比较前冻结。

逐层 schedule 分成两个层级：

1. **Offline hindsight estimate：**允许查看完整 SF/FS 未来轨迹，为每个顺序选一个大致进入持久
   稳定区间的 checkpoint，再各自只启动一次 SS continuation。它粗估完美稳定判断可能带来的收益，
   不搜索全局最优 timing，也不声称可在线部署。
2. **Online policy：**只有 hindsight 粗估显示收益值得追求时才设计。它在 step `t` 只能读取
   `<=t` 的历史，测可实现收益以及相对 hindsight estimate 的差距。

未来信息只用于选择 hindsight-stable switch point。双层 pilot 前不伪造精确的稳定阈值或最长
窗口：C06 单层 `+100` 适应轨迹只提供首个观察窗口/cadence 的先验尺度。看到真实 SF/FS 轨迹后
再记录粗略稳定判断及不确定性；只有结果接近、切换点敏感性会改变判断时，才补邻近 checkpoint。

## Design gate — learner 必须共同确认

实现前先回答：

1. 模型如何接收每层当前 mode，实验 orchestration 如何拥有 `FF→...` 路径；现有单层配置和
   checkpoint 如何显式迁移。
2. 两个 Index 的参数、逐层 Routing-KL、Main/Index optimizer group 如何拥有和命名。
3. 逐层 KL 如何记录，以及选定的 reduction 与 `lambda` 如何共同定义有效系数；固定层数下
   `sum`/`mean` 只差常数缩放，不把它伪装成独立研究问题。
4. 哪些 Tensor 只在离线 audit 中暂存，哪些状态必须进入 checkpoint。
5. layer1 的局部误差与从 layer0 累积而来的输入扰动如何分开测量。

设计未共同确认前，不修改 learner-owned 核心计算，不启动两层训练。

## Evidence contract

固定同一模型权重和 held-out population：

- 报告 `L_FF/L_SF/L_FS/L_SS`，以及非加性交互
  `I = L_SS - L_SF - L_FS + L_FF`；符号本身不自动解释为补偿或破坏。
- layer0 与 layer1 分别报告 support/Coverage、局部 attention-output error。
- layer1 同时区分：当前实际输入上的 local FULL/SPARSE error，以及相对 FF 路径的 cumulative
  node error。
- 比较 FF 与 SF 到达 layer1 的输入，以及由此引起的 layer1 support 变化；这才是本章新增机制。
- 两层 SS 短续训只验证训练路径与状态可信，不要求优于单层或 FULL。
- schedule 的 primary readout 是从共同切换起点到 final SS convergence 的总 steps/tokens、wall
  time 与累计计算；相同 horizon 的 loss 只是辅助曲线，不用单个 endpoint 替代 convergence。
- 将 per-mode 单步成本与各 mode 驻留步数相乘，得到 cumulative compute-to-convergence：
  `C_sync=N_SS*C_SS`，`C_layer0=N_SF*C_SF+N_SS*C_SS`，
  `C_layer1=N_FS*C_FS+N_SS*C_SS`。这才联合表达 per-step savings 与 T2C。
- 同时报告相对“相同步数始终 FF”的 execution savings，用于解释 sparse execution 贡献；最终
  schedule 决策仍以达到可比 final-SS quality 的累计成本为准。
- 对每个顺序只选择一个 hindsight-stable `t_hat`，计算 `C_order(t_hat,Q)`；这里 `Q` 是共同
  final-SS quality/convergence target。它是低成本的方向性估计，不是 `min_t C_order(t,Q)`。
- 保留一条不切换的 FF continuation 作为自然训练/过拟合 control，但它不是第四种候选 schedule。
- 当前 transparent sparse Reference 的 wall time 只代表当前实现，可能比 FULL 更慢；算法工作量
  与未来 kernel 收益必须单独报告，不能由 Reference wall time 外推 production speedup。

## Starting anchor boundary

候选主线沿用既有课程设计：从一套现有两层 Main 权重出发，把 layer0 也构造成 MSA，复用其
Dense GQA 的 Q/K/V/O 作为完全相同的 FULL Main，并只新增 layer0 Index；layer1 保留已有
Main+Index。此时两层都有 FULL/SPARSE 能力。先冻结 Main，在共同 FULL teacher 上获得可评估的
layer0 Index。这个准备阶段不是 no-warmup 公平比较，也不得把 independently trained layer0
Router 直接拼接成匹配证据。

逐层 hindsight 切换点事先未知，因此 C07 不要求一个 run 预先编码完整 switch schedule。每个
训练 segment 使用固定 execution state（FF/FS/SF/SS）；从 hindsight checkpoint 进入下一 segment
时，用显式 intervention 只改变 mode contract，并 exact 保留 model/optimizer/scheduler/scaler/
trainer/RNG/data-cursor state。具体迁移字段须在实现前共同冻结。

## Exit

- 四组合能在同权重、同 held-out 数据上重放并解释；交互接近零也是有效结论。
- 能区分 layer1 local error、上游输入效应与 cumulative error。
- 两层 SS 短续训的 mode、gradient/KL ownership、checkpoint/resume 有真实 evidence。
- 保存冻结模型、样本身份、support 和精度敏感案例给 P3。

不要求四层验证、长期收敛、最优 schedule、Router 完美拟合或 GPU 性能结论。
