# P3-C03 Learner Notes

本页记录 2026-11-07–08 的实际学习卡点、可恢复的推导和证据边界，不替代章节合同或动态状态。S03 实现和原有三次运行见提交 `f7480c6`；当前进度以 `CURRENT_STATE.md` 为准。S02→S03 handoff 保留旧脚手架设计，其 R=1 设想不代表 S03 实际实现。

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

以上证明这三个输入在既定容差下与 P2-C01 Reference 对齐，且检查中没有 NaN 漏写。它们不证明任意 shape、非整除 Block 配置、bitwise 等价、Selection 语义或性能；尚无本章 profiler/benchmark 证据，也没有据此关闭 C03 Gate。learner 对 Block/Tile 的区分有真实主动纠错证据；跨时间独立恢复和写回独立实现仍未验证。
