# P3-C03 Findings

## 已确认的输入（来自冻结 P2 合同）

- Index Q `[B,N,Hkv,didx]`，共享 Index K `[B,N,1,didx]`。
- causal BlockMax `[B,N,Hkv,Nb]`，future-only block 为 `-inf`；块内可见 token 最大 score，最后块可为 partial。
- Selection 输出 canonical `block_ids[B,N,Hkv,k_sel]` 与 `valid_count[B,N,Hkv]`；forced-local、tie、valid-prefix 和 `-1` padding 必须保持。
- C03 的新问题是 GPU execution 和整个 Index→Selection 的成本；**数学语义已由 P2 Reference 定义**。

## 尚未决定

- Program 输出所有权、跨 Tile 是否需要合并同一 BlockMax；Midx 的生产/消费物理边界。
- Selection 是否先复用透明 Reference 作为消费者，再按实测瓶颈优化；S01 应与 learner 共同确定。

## S01 架构讨论记录（2026-11-05；尚未实测）

- 初步基线候选：`Qidx/Kidx -> tiled score + causal BlockMax -> Midx -> existing Selection -> block_ids/valid_count`。保留 `Midx` 为清晰的跨阶段语义/物理边界，便于分别做 P2-C01 与 P2-C02 parity 及整路径成本归因；**这是待 S02 细化的优先候选，不是实测最优结论**。
- 已识别的实际设计风险：单 CTA 顺序遍历 Key Tiles 会随 Query causal 位置产生变长工作量，且可能形成较长的 CTA 内串行路径；过度拆 CTA 又会增加跨 CTA 汇集、Midx 写读和 Launch 成本。无法仅凭工作量或 HBM 字节数确定哪一种更快。
- 延后决策：是否采用 MMA、最合适的 Query/Key Tile、causal 工作裁剪/compact schedule、Midx 全量保存还是融合/在线/分层 Top-k，需在 S02 建立最小候选、S05 获取设备实际证据后按收益判断，不作为 S01 阻塞。
- 长期外部工程对照：[MiniMax-AI/MSA 官方公开代码](https://github.com/MiniMax-AI/MSA)；直接入口：[FP4 Indexer](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/src/sm100/fp4_indexer.py)、[Top-k Selection](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/csrc/include/sparse_topk_select.cuh)。仅作为成熟实现参考，不视为当前 P3-C03 必须复刻的方案，不把公开代码宣称为全部线上生产部署。

## S02 本地接口与环境核对（2026-11-05；未运行 C03 Kernel）

- 本地真实环境：Python 3.12.13、torch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8；设备为 RTX A4000 / SM86，driver 572.16，显存查询值 16,376 MiB。
- 主场景 contiguous layout 的元素 stride 应为：`Qidx [1,1024,4,32] -> (131072,128,32,1)`、`Kidx [1,1024,1,32] -> (32768,32,32,1)`、`Midx [1,1024,4,16] -> (65536,64,16,1)`。Kernel 接口仍显式接收 stride，不把 contiguous 当成地址公式中的隐藏常量。
- Triton 3.6.0 本机 `tl.dot` 合同允许 2D/3D compatible block，FP16 为支持输入类型，默认输出/累加路径为 FP32。公开 API 不承诺“某个任意小 shape 必然降低为 MMA”；本章起点只采用与 SM86/C02 实践相容的 `16x32 @ 32x64`，实际 lowering 仍须以后由 learner 的 TTGIR/PTX 证据确认。
- 当时的 `R=1` 脚手架设想：`block_size=4`、`BLOCK_K=16` 时，通过 mask 让一个 Program 只负责一个数学 Block。该设想已被后续 learner 参与的 Tile 设计取代，见下文。
- P2-C01 Oracle 的返回 dtype 跟随 FP16 输入，而候选 Triton 路径输出 FP32 Midx；Host 应比较 `reference.float()`、显式报告 finite 误差/不匹配位置并用容差断言，不能宣称 bitwise parity。

## S03 实际 Tile / Block 合同（2026-11-08）

- Grid 为 `(ceil(N/BLOCK_M), ceil(N/BLOCK_K), B*Hkv)`；Key Tile 编号决定取数范围，`Nb=ceil(N/block_size)` 决定输出列数。两种编号及数量不可混同。
- 当前实现要求 `block_size` 和 `BLOCK_K` 为正的 2 的幂，且 `BLOCK_K >= block_size`、`BLOCK_K % block_size == 0`。Host 在启动前检查；不支持跨 Tile 合并数学 Block。
- 当 `BLOCK_K=128, block_size=64`，一个 Program 分别归约两个数学 Block 并写两个独立 Midx 列，不跨 Block 求同一个 max。未来 Tile 裁剪与性能仍需实测。

## S04 独立 Review 静态发现（2026-11-08）

- Review 基线 `c542a8df7da8223cb324f14fb69299e8efa41c2f`，使用独立 checkout；与原目录 learner 实现只读比较后，未复制覆盖任何源文件。
- M1 以 Q 行/候选 K 列/输出 S 槽位区分两张二维表。M4 显式使用 Midx 四个元素 stride；M6 分别按输出 stride 写 IDs/count，并以 Q<N、S<k_sel 保护实际输出。
- M5 的 `slot < visible_block_counts` 在“所有可见 Block 分数有限、future-only 为 -inf”的上游合同下与 Oracle 的获胜值有效性一致；不能据此推广到可见分数含 -inf/NaN 的任意外部 Midx。保留 handoff 指定策略，未增加 tile/block 对齐限制。
- 无效 Q 行可能在 M2 参与快速条件、M4 临时 Local 提升；M6 mask 排除它们的读写副作用。可能额外选择常规路径，但未从静态检查发现其污染真实 Query 的机制。
- Reference 使用 stable descending relevance sort，Kernel 沿 K 用 left-tie argmax，再沿 S 升序；Nb sentinel 在合法 ID 之后，额外物理 S 槽位不写回。

## S04 真实数值边界与运行结论（2026-11-08）

- 同一 Midx 的 Selection 在指定五个 fixture、all回归、S03联合路径和非连续stride诊断中均与 P2 精确一致，无需改Kernel。
- 跨 producer 不能沿用该精确结论：S03 FP32 与 P2 FP16 Index 在4096行有10行改变支持集合，全部变化行已保存于定向诊断。例(0,602,2)：S03 block4分数0.4688901305高于block3的0.4687492847；P2均为0.468994140625，stable tie改选较小block3。
- 这是两条Index数值路径的离散后果，不是 Selection tie错误；不能仅靠前序BlockMax容差通过推断支持集合相同，也未隔离为仅最后一次cast导致。

## S05 正式性能证据（2026-11-10）

- 正式 raw run `20261110_115137_bxfT0t` 使用六个 Triton 对象交错采样，每个 Event raw
  sample 为 200 次正常 launch 平均，50 samples；Host wall 30 samples。前三轮由于单 launch
  量化和顺序采样状态漂移只作为失败诊断，不用于 Tile/Warp 结论。
- 主场景 BK128 Index/Selection4/Joint Event 中位数为 16.990/15.578/31.458 us；
  N=2048 为 58.324/15.891/69.701 us；fast-only 为 15.019/15.408/31.221 us。
- 主场景 Graph 摊薄后 Index/Selection/Joint 为 17.033/2.699/19.351 us。Selection 的
  正常 Event 很大部分属于第二次短 Kernel launch/timeline 边界；Graph 是交叉边界，不替代
  正常 Event。
- BK128 相比 BK64 的 Index Event 在 main/N2048 加速 1.131×/1.289×。NCU 中 Grid 减半、
  Warp-level instructions 减少30.6%，动态 shared 从5120增至9216B，寄存器与occupancy近似不变；
  支持“大 Tile 用片上容量换更少Program/物理指令”，未做逐 source 指令唯一归因。
- Selection 8-Warp 的 Event 与4-Warp分布重叠；NCU achieved occupancy 27.64%→52.73%，
  但指令增加97.3%、duration 8.51→11.36us，short-scoreboard/MIO/barrier等待增加。因此保持
  4-Warp，没有修改 learner Kernel。
- 主场景 Midx 逻辑容量/写为256KiB；因一半 Query Tile 走 fast path，S04 逻辑读128KiB；
  完整 Token Score 理论容量为 FP16 8MiB/FP32 16MiB。Index NCU L2 hit约98%、DRAM throughput
  不到4%，不能把逻辑字节直接当实测HBM流量或宣称Midx是DRAM瓶颈。
- 本轮 main 使用 seed20261105，跨 producer support 差异14/4096；S04 seed20261108 的
  10/4096事实仍保留。每份Midx单独输入Selection均精确一致，性能和数值结论分开。

## S05 Gate 准备边界

- 工程 evidence 已满足 S05 合同：分段/Joint/P2、逻辑成本账、受控变体、NCU 与失败记录齐全。
- 仍需 learner 解释 Event/Graph/Host/NCU 边界、Tile 资源交换、occupancy 反例与
  materialization 判断，再明确确认 C03 Gate；Codex 代采集不等于 learner 已独立掌握。
- 不启动融合 Kernel、不重写 Selection、不更新 C03 complete、不进入 C04。
