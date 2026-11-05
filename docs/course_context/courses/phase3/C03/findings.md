# P3-C03 Findings

## 已确认的输入（来自冻结 P2 合同）

- Index Q `[B,N,Hkv,didx]`，共享 Index K `[B,N,1,didx]`。
- causal BlockMax `[B,N,Hkv,Nb]`，future-only block 为 `-inf`；块内可见 token 最大 score，最后块可为 partial。
- Selection 输出 canonical `block_ids[B,N,Hkv,k_sel]` 与 `valid_count[B,N,Hkv]`；forced-local、tie、valid-prefix 和 `-1` padding 必须保持。
- C03 的新问题是 GPU execution 和整个 Index→Selection 的成本；**数学语义已由 P2 Reference 定义**。

## 尚未决定

- Program 输出所有权、跨 Tile 是否需要合并同一 BlockMax；Midx 的生产/消费物理边界。
- Selection 是否先复用透明 Reference 作为消费者，再按实测瓶颈优化；S01 应与 learner 共同确定。
