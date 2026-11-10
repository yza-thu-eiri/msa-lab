# P3-C03 · GPU Index BlockMax 与 Selection 全路径成本（章节合同）

**状态：2026-11-10 S03–S05 工程证据已完成；C03 Gate 待 learner 复核与明确确认。** 动态状态唯一真源：[CURRENT_STATE](../../../CURRENT_STATE.md)。前置：[C02 Gate/HANDOFF](../C02/HANDOFF.md)，详细课程：[AI Infra Curriculum](../../../../learning/AI_INFRA_CURRICULUM.md)。

## Chapter Question

**Index token scores 产生后怎样立即按 causal block 做 Max Reduction，而不把 `[B,N,Hkv,N]` 的 token-score 矩阵落到 HBM？** 选择出最终支持集合的逻辑与元数据成本必须计入整条 Index→Selection 路径；“少一次 materialization”不等于端到端必然更快。

## 复用的冻结数学和输入/输出合同

来自 P2 已验证 Reference（**只读 Oracle**）：
- `src/msa_lab/reference/index_blockmax.py`，任务：[P2-C01](../../../../learning/P2_C01_INDEX_BLOCKMAX_TASK.md)。
- `src/msa_lab/reference/selection.py`，任务：[P2-C02](../../../../learning/P2_C02_SELECTION_DESIGN_TASK.md)。

```text
Qidx [B,N,Hkv,didx], Kidx [B,N,1,didx]
Sidx[b,q,g,k] = dot(Qidx[b,q,g], Kidx[b,k,0]) / sqrt(didx)
Midx[b,q,g,block] = max_{k in block, k<=q} Sidx[b,q,g,k]
  不存在可见 Key 的 block 得到 -inf
Midx [B,N,Hkv,Nb], Nb=ceil(N/block_size)
 → selection → block_ids [B,N,Hkv,k_sel], valid_count [B,N,Hkv]
```

Selection 既有合同：`local block` 必选且占预算 `k_sel`；仅有效可见 block；ties 时小 block ID 优先；输出有效前缀按 block ID 升序；`-1` 为尾部 padding；valid_count 与前缀长度一致。Reference 中用于 ranking 的 local `+inf` 不是对原 Midx 的永久改写。

## 学习顺序及边界（按架构先于代码）

| 单元 | 首要问题 | 验收方向 |
|---|---|---|
| **S01 体系与接口** | Index producer、BlockMax reduction、Selection consumer、P1 Main support 之间的 ownership；是否要跨 Kernel 保存 Midx | learner 先讲清 full dataflow、Tensor/metadata shape 与合理边界，讨论真实设计取舍 |
| **S02 GPU 计算方案** | 以 Query/Group/Key Block 的 tile 映射计算 score、causal mask、partial key block；中间何处需要 reduction | 对一个可手算的 tiny fixture 推导归约轴、边界和输出所有权 |
| **S03 learner-owned GPU Index** | Tiled score→causal BlockMax，不 materialize 全量 token score | 与 P2-C01 Reference parity；early query、future-only、partial last block、多形状 |
| **S04 Selection 合同接通** | Midx 如何变为 canonical block_ids/valid_count；tie/local/margin/padding | 与 P2-C02 Reference parity；起步允许复用 Reference，后续优化按成本证据决策 |
| **S05 成本与 Gate** | Index kernel、Selection、metadata 与必要 Launch/同步如何记账 | 原始测量分开报告各段及整体路径；比较基线，并且不以单 Kernel 加速冒充整个路径加速 |

## 当前动作：C03 Gate 复核

S03 learner-owned Index、S04 Selection correctness review 和 S05 performance/profiler evidence 已依次完成。下一步由 learner 阅读原始 Event、Graph 与 NCU 证据，解释测量边界、Tile/Warp 成本和 Midx materialization 账本，再明确确认 C03 Gate。

不得重构冻结 P2 Reference、重写已验证的 S03/S04 Kernel，或抢跑 C04 Sparse Main/C05 GQA reuse/C06 hybrid autograd。原始证据先于摘要；S05 工程 evidence 完成不等于 learner 已独立掌握性能分析，也不自动关闭 C03。

## Gate 边界

要有：P2-C01 BlockMax parity、P2-C02 selection semantic parity（ties、small-margin、local 与可见性）、没有显式落盘完整 token score 的可审查数据流，以及含 selection/metadata 的性能账。C03 只验证当前打开的 Index→Selection 路径；不要求此章完成 Sparse Main、反向传播或生产级最优 kernel。
