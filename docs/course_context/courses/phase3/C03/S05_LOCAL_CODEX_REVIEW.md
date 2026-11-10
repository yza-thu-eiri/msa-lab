# P3-C03 S05 Local Codex Review

## 结论

S05 的工程证据合同已经具备：S03、S04、Joint 与冻结 P2 Reference 有独立计时，三组几何
均先做 correctness，Tile/Warp 对比有受控 Event 数据，代表配置有 NCU 资源、指令、occupancy、
stall 与 cache/DRAM 指标。S03/S04 Kernel 和冻结 Reference 均未修改。

这份证据可以进入 C03 Gate 讨论，但不能自动关闭 Gate，也不证明 learner 已经能独立完成
性能测量与归因。S04 与 S05 的顺序、完成状态及 Gate 边界已在 S05 分支同步到
`CURRENT_STATE.md`；C03 仍保持 `in_progress`，等待 learner 明确确认。

## 主要答案

1. **S03、S04、Joint 有多快？** 主场景正常 Event 中位数分别为 `16.990 us`、
   `15.578 us`、`31.458 us`；N=2048 为 `58.324 us`、`15.891 us`、`69.701 us`。
   fast-only 为 `15.019 us`、`15.408 us`、`31.221 us`。
2. **主要成本在哪里？** 主场景正常路径的两个 launch 都重要；Graph 摊薄后 Index
   `17.033 us`、Selection `2.699 us`、Joint `19.351 us`，表明 Selection 的正常 Event
   很大部分是 launch/timeline 边界。N=2048 时 Index 明显主导。
3. **哪些有 GPU 证据？** BK128 的 Program、指令更少且 Event/NCU 更快；Selection
   8-Warp 的 occupancy 更高但指令、等待和 NCU duration 更高。具体“减少的是哪段 source
   指令”及设备状态漂移的唯一根因仍是推测。
4. **Midx materialization 是否值得优化？** 主场景逻辑写 256 KiB、S04 逻辑读 128 KiB，
   NCU 未显示 DRAM 饱和。将来融合值得评估，主要动机是避免 launch 和中间边界；当前证据
   不支持在 C03 重写 Kernel。
5. **S05 是否满足课程合同？** 工程 evidence 满足。Gate 还需要 learner 自己读取证据、解释
   测量边界与成本因果，并由 learner/课程流程明确确认。

## Correctness 与数值边界

正式 Benchmark 的每个 case 均验证：

- `BLOCK_K=64/128` 的 S03 Midx 与 P2 Index 在既有 `rtol=atol=2e-2` 内，无 NaN；最大有限
  误差 fast/main/N2048 为 `0.0002380 / 0.0008118 / 0.0008150`。
- Selection 4/8-Warp 在同一份 Triton Midx 上均与冻结 P2 Selection 精确一致。
- fast-only 的跨 producer support 差异为 0/18；本轮 main seed `20261105` 为 14/4096，
  N=2048 seed `20261109` 为 42/8192。

S04 已验证 seed `20261108` 的事实仍保留：S03 FP32 与 P2 FP16 producer 在主场景有
10/4096 行支持集合不同，而每份 Midx 单独输入 Selection 时精确一致。本轮 14/4096 使用
不同 seed，不覆盖或矛盾于 S04。性能结论与跨 producer 离散差异分开；没有修改 dtype、
Oracle 或容差。

## 测量失败与修复记录

1. `20261110_114706_HeHI2c`：单 launch Event 出现粗量化和与 Host wall 不相容的中位数。
2. `20261110_114843_9Diopg`：每 sample 改为 20 launch 后主场景收敛，但顺序采样的
   fast-only/N2048 在采集期间切换延迟平台。
3. `20261110_115009_IFw7IG`：增加到 1000 次顺序 warmup 仍未消除平台漂移，说明 warmup
   数量本身不是充分控制。
4. `20261110_115137_bxfT0t`：六个 Triton 对象交错采样并轮换首对象，每 sample 200 launch；
   得到用于正式比较的分布。前三轮没有删除或改写。

实际证据只说明当前采集期间存在设备/WSL timing 状态漂移；没有 profiler 证据证明唯一原因
是 DVFS、温度或 Event 实现。

## 变体决定

- Index 保留 `BLOCK_K=128` 作为当前主配置：main 和 N=2048 分别比 BK64 快 1.131×、
  1.289×；NCU 显示 Grid 减半、物理指令减少 30.6%，而 occupancy 基本不变。
- Selection 保留 4-Warp：正常 Event 无可区分的 8-Warp 收益；NCU 中 8-Warp 指令增加
  97.3%、replay duration 增加 33.5%。没有修改现有 S04 Host/Kernel。

## C03 Gate 尚需 learner 完成

1. 从 raw Event、Graph 和 NCU 中解释三种时间边界，不把 NCU replay duration 混进正常延迟。
2. 解释 `BLOCK_K=128` 为何在相同数学工作量下减少物理指令，以及更大 shared Tile 的代价。
3. 解释 8-Warp 为什么 occupancy 更高仍没有更快。
4. 用逻辑字节账说明 Midx 边界节省了什么、没有证明什么。
5. 明确确认 S03/S04 semantics、性能证据与数值差异边界后，再由课程流程决定 C03 Gate；
   本 Review 不更新 C03 complete，也不启动 C04。

## 原始证据入口

- 计划：[S05_BENCHMARK_PLAN.md](S05_BENCHMARK_PLAN.md)
- 成本账本：[S05_COST_LEDGER.md](S05_COST_LEDGER.md)
- NCU 结论：[S05_PROFILER_FINDINGS.md](S05_PROFILER_FINDINGS.md)
- 正式 Event：`runs/p3_c03_s05_performance/20261110_115137_bxfT0t/`
- 失败诊断：同目录下 `20261110_114706_HeHI2c`、`20261110_114843_9Diopg`、
  `20261110_115009_IFw7IG`
- NCU：`runs/p3_c03_s05_performance/ncu_20261110_115241_9mdSIj/`
- 可复算账本：`runs/p3_c03_s05_performance/S05_DERIVED_SUMMARY.json`
