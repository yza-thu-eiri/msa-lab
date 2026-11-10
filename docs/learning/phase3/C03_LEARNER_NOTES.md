# P3-C03 Learner Notes

本页记录 C03 S02–S05 的实际学习卡点、可恢复的推导和证据边界，不替代章节合同或动态状态。S03 实现和原有三次运行见提交 `f7480c6`；当前进度以 `CURRENT_STATE.md` 为准。S02→S03 handoff 保留旧脚手架设计，其 R=1 设想不代表 S03 实际实现。

## S02/S03 · 从 Q/K 多维地址到 Tile 内 BlockMax

### 真实卡点：为什么四维输入可以用二维 Tile

输入是 `Qidx[B,N,Hkv,didx]` 和 `Kidx[B,N,1,didx]`。一个 Program 固定一个 batch 和一个 Q group 后，Q 中仍变化的是 Query 与 feature 两个坐标；K 中仍变化的是 Key 与 feature，K 的 singleton group 坐标固定为 0。因此局部可以是 `Q[BLOCK_M,BLOCK_D]` 和 `Kᵀ[BLOCK_D,BLOCK_K]`，并不改变全局四维 Tensor 的存储形状。batch/group 由 Program 外部编号选择；Query/Key/feature 是当前局部计算的坐标轴。

以主场景为锚点：`Qidx[1,1024,4,32]`、`Kidx[1,1024,1,32]`，当前 Tile 是 `Q[16,32] @ Kᵀ[32,128] → Score[16,128]`。每行是一个 Query，每列是一个 Key；点积消去 feature 轴。

二维 offset 的构造不是建立新的全局二维存储：把 Query 坐标 `[16]` 变为 `[16,1]`、feature 坐标 `[32]` 变为 `[1,32]`，各自乘对应 stride 后广播相加，得到 `[16,32]` 地址偏移。每个位置都对应原始 `Qidx[b,q,g,d]` 的四维坐标；K 同理，但排列成 `[feature,key]`，且 K group 为 0。load mask 防止访问无效 Query/Key 和 feature padding。learner 的实际 blocker 是多维坐标如何广播成局部地址矩阵，并非不理解 attention 点积。

### 关键纠正：计算 Tile 与数学 Block 是两个对象

- `BLOCK_K`：一个 Key 计算 Tile 的槽位数，决定 `key_tile_id` 对应的 Key 起点和取数范围。
- `block_size`：一个 Midx 数学 Block 包含多少个连续 Key，决定归约分组。
- `ceil(N/BLOCK_K)`：Key Tile 数，用于当前 Key Grid 轴。
- `Nb=ceil(N/block_size)`：数学 Block 数，用于 Midx 的最后一轴。

本次 learner 明确要求 `BLOCK_K % block_size == 0`。每个 Tile 包含 `R=BLOCK_K//block_size` 个完整数学 Block；最后一个 Tile 可因序列结束而不满。主场景 `BLOCK_K=128`、`block_size=64`，每个 Tile 有 2 个 Block；`N=1024` 时分别有 8 个 Key Tile 和 16 个数学 Block。Tile `t` 取全局 Key `t*BLOCK_K ... (t+1)*BLOCK_K-1`，其局部 Block `r` 对应全局 Block `t*R+r`。

教学失误：助手起初把“一个计算 Tile 恰好对应一个数学 Block”的旧 `R=1` 特化当作一般规则，坚持把 `block_size` 引入 learner 所说的 Tile 编号取数，并反复改变解释。`64==64` 掩盖了不同对象及 Grid/输出数量的差别。learner 指出例如一个宽 64 的计算 Tile 可以包含四个宽 16 的数学 Block；最终改为独立的 Tile 宽度、Tile Grid 和 BlockMax 分组。旧 handoff 的 `R=1` 与 `Grid` Key 轴为 `Nb` 是历史设计，不描述本次新实现。

以后先说明编号指向的对象和单位，再写公式；使用不同但合法的数值暴露容易互换的符号。不要把“任何数字相同”或一般 layout 问题都当成 learner 所问的符号混用问题。当前 `BLOCK_K % block_size == 0` 是设计前提，Host 已在启动前检查；未宣称支持不整除的配置。

### 从 Score 到 Midx：分组、因果、写回各自做什么

主场景中 `Score[16,128]` 按 Key 列顺序 reshape 为 `[16,2,64]`：三个轴分别是当前 Query、Tile 内数学 Block、Block 内 Key；沿最后一轴 max 得到 `Midx_tile[16,2]`，两个 Block 分别独立归约，不能对 128 列求一次 max。

Score 的 causal 条件是 `key_position <= query_position`，不合法 score 设为 `-inf`。写回 mask 判断的是全局 Query 和数学 Block 坐标是否存在，而不是结果是否为 `-inf`：一个 future-only Block 的输出坐标合法，值为 `-inf`，仍须写入；越界坐标则不能写。对有效 Query，`key <= query < N` 已排除超出序列的 Key；无效 Query 行由 store mask 排除。

尾部数值例子：`N=130`、`BLOCK_M=16`、`BLOCK_K=128`、`block_size=64`。最后 Query Tile 的全局位置是 `128..143`，只有 `128,129` 有效；最后 Key Tile 的位置是 `128..255`。它产生局部 `[16,2]`，两列对应全局 Block `2,3`；但 `Nb=3`，只有 Block `0..2` 存在，所以该 Tile 仅写回 Query `128,129` 与 Block `2` 的两个位置。

learner 自己写了 Q/K 取数、Score、causal mask、reshape 和 max；助手按明确请求补写了全局 Block 坐标、Midx 地址与 store mask，随后 learner 调整了局部代码。不能把助手编写的写回当成 learner 独立实现证据。教学上应先给当前真实参数和坐标含义；learner 请求带着分析时，先共同推导，不直接贴出目标实现或用缺少背景的题目测试。

## 原始运行与证据边界

三个 case 在 RTX A4000、Triton 3.6.0 上完成；FP16 输入，候选 Midx 为 FP32，P2 Reference 输出为 FP16。比较按实验代码的 `rtol=atol=2e-2`，不是 bitwise parity。

| 原始 run | 执行者 | 几何与目的 | 结果 |
|---|---|---|---|
| [20261107_200420](../../../runs/p3_c03_index_blockmax_learner/20261107_200420/stdout_stderr.log) | learner | `N=9,didx=30,BLOCK_D=32,block_size=4,BLOCK_K=16`；padding、causal 和 future-only | exit 0，108 元素 mismatch 0；最大有限绝对误差 0.00027961 |
| [20261108_101050](../../../runs/p3_c03_index_blockmax_learner/20261108_101050/stdout_stderr.log) | learner | `N=1024,BLOCK_K=128,block_size=64`；多个 Query/Key Tile、全局输出 | exit 0，65,536 元素 mismatch 0；最大有限绝对误差 0.00081182 |
| [20261108_101240](../../../runs/p3_c03_index_blockmax_learner/20261108_101240/stdout_stderr.log) | Codex（learner 授权代跑） | `B=2,N=130`；batch 和 Query/Key tail | exit 0，3,120 元素 mismatch 0；最大有限绝对误差 0.00056261 |

以上证明这三个输入在既定容差下与 P2-C01 Reference 对齐，且检查中没有 NaN 漏写。它们不证明任意 shape、非整除 Block 配置、bitwise 等价、Selection 语义或性能；这三次 S03 run 本身并不提供 profiler/benchmark 或整章 Gate 证据；后续 S04/S05 的独立原始证据与 Gate 关闭结论见 [C03 HANDOFF](../../course_context/courses/phase3/C03/HANDOFF.md)。learner 对 Block/Tile 的区分有真实主动纠错证据；跨时间独立恢复和写回独立实现仍未验证。

## S05 · 真实性能调查的学习成果与未稳固能力（2026-11-10）

本节只记录 learner 在此次对话中表现出的判断，不把助手或 Codex 机械收集/提取指标的工作标记为 learner 独立完成。详细数据与不同测量边界见 [C03 HANDOFF](../../course_context/courses/phase3/C03/HANDOFF.md) 以及正式 [Timing Validation](../../course_context/courses/phase3/C03/S05_TIMING_VALIDATION.md)、[Timing Round 2](../../course_context/courses/phase3/C03/S05_TIMING_ROUND2.md)、[Profiler](../../course_context/courses/phase3/C03/S05_PROFILER_FINDINGS.md)。

**已表现出的独立推理：**

- Index BK64→128：能够从每 CTA 更多逻辑工作、CTA 总量减少、片上资源上升与总耗时下降建立复合成本模型，并明确不能线性外推 BK256。证据补充是总 warp-level instructions 减少约 30.6%；「每个 CTA 用时更长」未经逐 CTA 计时，不能当成已测事实。
- Selection W4/W8：提出跨 Warp reduction/协作会触发 shared/barrier 的机制假设，并从 NCU 中查找 stall、barrier 与 shared 指标。现有证据支持协作成本增加，但未追踪到特定 `tl.argmax` / `tl.sort` 或准确 PTX/SASS 指令源。
- Joint：主动发现分段耗时中位数之和与联合测量不相等，提出缓存复用假设，并在两次正式 Graph 复测里坚持区分可重复现象与因果归因。独立对象 Graph 并非 Joint 内逐 Kernel 同场计时，尚不能定性为 L1/L2 缓存收益。
- Midx：认识到中间物化可以作为 Fusion 优化对象，但当前逻辑字节账不能证明 DRAM 瓶颈；融合改变了 CTA ownership、并行供给、片上资源与依赖链，真实收益需设计加实验。
- 测量边界：能指出 Python 逐次提交的 Normal Event 不宜当纯 Kernel 算力瓶颈指标，Graph 摊销说明短 Selection 执行成本更小；同时保留真实部署使用 Normal/API 路径时它们确实构成端到端成本的限定。

**Gate 的可回忆判断（A01/A02/B01/C01/D01）：** 必须给 future-only Midx 写 `-inf`；同位置 partial max 跨 CTA 普通 store 有 race；BK128 的速度是复合资源效应，BK256 不可外推；区分 Event/Graph/Profiler；本章目标完成后应冻结 Baseline、延期精细优化。这些回答经复盘达到了当前章节的学习目标。

**仍待真实消费者验证：** 对陌生 Kernel **独立制定** NCU/Benchmark 调查顺序、主动找原始材料并排除竞争机制，尚未形成跨章节稳定能力；不把辅助式调查记作独立 profiler 专家能力。后续 C04/C05 遇到新的真实性能问题时采用 learner-led 原始证据流程，再评价是否达到 L3/L4。
