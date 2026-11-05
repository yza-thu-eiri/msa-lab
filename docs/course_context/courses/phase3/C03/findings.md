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
