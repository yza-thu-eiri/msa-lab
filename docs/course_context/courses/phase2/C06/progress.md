# P2-C06 Progress

## 2026-09-19 — Chapter activated; metric/data scope clarified

### Completed

- 从 C05 “能正确切 FULL/SPARSE” 转入 C06 “Router 是否真的学会”的训练效果问题。
- 冻结第一版最小 routing diagnostic：
  `Router Coverage`、`Oracle Coverage`、可选 `Router Efficiency`。
- 明确 Coverage 使用 Full Main causal probability；GQA 继续沿用 C04 的
  `mean(softmax per Q head)` 语义后再按 block 求和。
- 明确 Oracle 与 Router 使用相同 `total k + local 必选` 预算；Coverage scalar 不复刻
  C02 的 fixed-length metadata 处理。
- 明确现有 increment task 只适合 trainer sanity，不作为 routing-learning 主证据。
- 数据路线分阶段：C06 synthetic；C07 可选 WikiText/tokenizer；Gate 4 后 FineWeb/A4000；
  更晚 PG19/Gutenberg long-context。

### Evidence boundary

本轮只有设计与文档收敛，尚未新增 C06 Python 实现或 runtime evidence。不能声称 Coverage
实现、synthetic task、真实 routing learning 或 multi-layer promotion 已通过。

### Next action

继续 C06-A：只确认 GQA/block-mass/coverage 的最后几个 tensor 语义，然后进入最小代码设计。
