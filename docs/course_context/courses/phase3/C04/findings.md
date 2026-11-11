# P3-C04 · Prepared Findings / Open Design Ledger

**2026-11-10：仅备课事实与未决问题，无 C04 learner 决策和 GPU 证据。**

## 已确定的外部合同

- [C03 HANDOFF](../C03/HANDOFF.md)：canonical `block_ids [B,N,Hkv,Ksel]`、`valid_count [B,N,Hkv]`，effective causal support；Index BK128 + Selection 4W 是当前课程 baseline。
- `src/msa_lab/reference/gathered_sparse.py` 的 `gathered_sparse_gqa` 使用 `block_ids`，通过 `block_ids_to_group_mask` 找到 selected tokens；本身没有 `valid_count` 参数。GPU consumer 可把 `valid_count` 用作遍历长度，但与 P2 support 语义须一致。
- `src/msa_lab/reference/masked_dense.py` 是独立语义 Oracle：计算可以 dense，但 support mask 要一致；不能拿它的高成本作为 GPU Sparse 速度基线。
- Hq→Hkv mapping：`G=Hq/Hkv`，每组 G 个 Query Heads 使用同一个 KV head 和当前 `[b,q,hkv]` 的 block support。
- C02 FA2 已有 FP32 `m/l/acc` 的 online attention 演示；它按连续 Key Tile 迭代，不保证直接适配不同 Query 的 selected support。

## S01 等 learner 共同裁决（不得预填最终答案）

| 未决设计项 | 已知需要比较的维度 | 当天记录 |
|---|---|---|
| CTA ownership：单 q/head、单 q/KV group 或多个 q | 唯一输出所有权、Tensor Core tile 形状、SM 并行度、K/V reuse | 未决定 |
| Gather 的 block/slot/tokens 轴与 traversal 顺序 | 连续块内访问、非连续块跳跃、masked token | 未决定 |
| online softmax 如何跳过完全无效 Key Tile | m/l/acc 数值安全、无效 Score/NaN | 未决定 |
| initial dtype、head D、block_size、Ksel/shape | C02 复用边界、P2 Oracle 数值、第一版编译可行性 | 未决定 |
| fixed support→dynamic metadata 接口 | 语义不变、避免整条链出错难以定位 | 未决定 |

## 最小例子（用于讨论，不是运行）

`N=12, block_size=4, Ksel=2`；`q=8: [0,2] → [0,1,2,3,8]`，`q=9: [1,2] → [4,5,6,7,8,9]`。两行属于相同 KV-group 时也不保证 K/V support 相同。

**边界提醒**：初始方案不等于最优方案。任何瓶颈归因、耗时或正确性结论必须等实测后才更新。

## 2026-11-11 · S01 实际学习中的设计结论（Review 草稿，未收口）

**决策状态**：learner 在网页对话中参与推演，暂定「每个 (b,q,hkv) 一个 CTA」为**第一版可学习的候选**，不是最优 CTA/warp/tile 的实测结论。S01 收口与 S02 开始仍须 learner 确认。

### 1. Producer/Consumer 和 shape ledger

```text
C03: block_ids[B,N,Hkv,Ksel], valid_count[B,N,Hkv]
C04: Qmain[B,N,Hq,D], Kmain/Vmain[B,N,Hkv,D]; G=Hq/Hkv
for (b,q,hkv): Q_group[G,D], selected K/V [M,D] (M 每行可变)
  -> QK score [G,M] -> per-head selected-only softmax -> PV [G,D]
  -> O[b,q,hkv*G:(hkv+1)*G,:], LSE[b,q,hkv*G:(hkv+1)*G]
```

- C03 Selection 与 C04 Main 分离。使用 `valid_count` 限制有效前缀；canonical block_ids 升序无重复、-1 在尾部、local 已由上游保证；Main 仍须对 block→token 做 tail/causal/padding 过滤。
- P2 `gathered_sparse_gqa` 为冻结 selected-only 数学 Oracle（它不接 `valid_count`）；与 GPU consumer 比较时要求有效支持集合一致。C02 FA2 贡献在线 m/l/acc 机制，不直接套用共享连续 K Tile 的假设。
- 同一 (q,hkv) 的 G 个 query heads 共享 K/V/support，但 Q、score、m/l/acc、O/LSE 各自独立；不同 q 即便同一 hkv，support 也可能不同。

### 2. Ownership 与并行粒度

- 候选：一个 Triton program/CTA 负责完整 (b,q,hkv) 的 G 个 heads 的 O/LSE；每个输出位置唯一写入，不需要跨 CTA partial-O 归约。CTA 内部的 warp/thread 协作不等于没有同步。
- CTA 数量 B*N*Hkv；增加 G（保持 B,N,Hkv）只增大单 CTA 的 Q[G,D]、Score[G,BK]、m/l[G]、acc/O[G,D]，不改变 CTA 数量。
- CTA 工作总量不等于同时驻留的 Tile 资源占用；采用 CTA 内循环依次遍历 selected K Tiles，保留在线状态，可处理多个 Tile 而不同时 materialize 全部 score。
- 每轮 Tile 内 QK/PV/reduction 可以按 Triton layout 并行；最小方案暂采用跨 Tile 顺序在线更新，而非同一 Query 的 Split-K 跨 CTA 计算。跨 CTA 拆 Key 后需要 partial 状态和受控 combine，额外全局数据交互及同步机制；暂不实现。
- Block 内 token 地址连续，Block 间按 selection 跳跃；不规则性不等于已证实的 DRAM 瓶颈。相邻 Query support 不同，不能复用普通 Dense FA2 的共同 Key Tile 而忽略 Query-specific mask。

### 3. Tile 与数学

- 逻辑 `block_size`、Triton Key Tile 宽度 `BLOCK_N`、Online Softmax 更新粒度是三个不同概念；可以相同但无强制相等。learner 识别「按一个 selected block 一轮」只是简明 baseline，最佳物理 Tile 仍待实验。
- Online Softmax 不依赖 Key token 原始位置连续：m/l/acc 在每个 Query Head 跨轮延续；无效 token 不能入分母，全部无效 tile 的数值安全留待 S02 设计。分块的局部 softmax 结果不可直接平均；如要并行 combine，需统一最大值基准并重标定。
- S01 数值讲解（教学手算而非 GPU 运行）：支持 token [0,1,2,3,8]，score [0,0,0,0,ln2]、V 第一维 [10,20,30,40,100]，得到 O 第一维 50、LSE ln6；展示跨块 m/l/acc 的正确递推。

### 4. 仍未决定 / S02 唯一切入点

- **未定**：实际 BLOCK_N/循环打包方式、warp 数和布局、dtype/容差、一个完整合法 tiny fixture、host/kernel 签名、完全无效 tile 的安全更新、最终性能优劣。
- **延后**：多 Query 合并/union、KV-outer/reverse worklist、跨 CTA Split-K、优化式 GQA 数据复用/流水线。P3-C05 深入物理 group reuse，P4-C01 学 reverse metadata/worklist；不将这些变成 C04-S01 前置。
- S02 下一步：同一个 tiny fixture 上手算 metadata slot→block→token→K/V 地址、causal/tail/padding masks、G 个 head 的状态与输出 ownership；确认后才制定单 Kernel/单 Host。没有运行 GPU、写 Kernel、测性能或确认 S01 Gate。

## 2026-11-11 · S01 Review 确认与 S02 教学关注点

Learner 在此前归档的 S01 Review 基础上明确要求“检查后续 Intra-CTA Parallelism 的安排，然后继续”，据此 S01 作为**架构设计单元**收口并进入 S02；并非 Kernel、性能或编译证据的 PASS。第一版 (b,q,hkv) 单 CTA / GQA-group ownership 是 S02 的 baseline 候选，性能未定。

核对课程表发现：原 C04 S02/S03 已有 Tile/loop、Warp 布局和实现，但没有明确要求 learner 能将逻辑 Tensor Tile 的并行轴与 CTA 内 Warp/Lane 的执行区别对应；S05 的 resource/IR 归因亦未被作为该机制的明确消费者。现将该检查点嵌入 C04 TASK 与 task_plan；不新建单元，不提前要求 production 优化。

S02 的第一项任务从 hand fixture 的 slot/block/token 地址与 mask ledger 开始，再连接 Q[G,D]、K/V Tile 和 Score[G,BLOCK_N] 并行计算轴。尚未开始 GPU 实验。
