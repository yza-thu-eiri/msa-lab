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
