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


## 2026-09-19 — C06 pre-implementation design frozen

### Newly confirmed

- Coverage 最终只 mean `visible_block_count > k` 的 sparse-active rows；early rows 因为预算
  足以覆盖全部可见 block，不应抬高 Router 指标。
- GQA 下一个 Hkv Router 共享一套 block_ids 给 G 个 Q heads；因此必须
  `softmax per head -> probability mean over G -> block mass`，Oracle 也只能共享选择。
- synthetic task 采用标准 associative-recall-style 受控 probe：一维 token 序列里随机放
  `Kx Vy`，靠近末尾放 `Q Kx`，目标预测 `Vy`；key/value/position 每样本随机。
- block 只作为 Router 的诊断坐标系：`relevant_block = key_pos // block_size`，不是数据的
  语义结构；第一版约束 key/query 跨至少两个 block。
- 第一版先只监督最终 retrieval target；local LM pattern 之后有真实需要再加。
- 默认模型结构利用现有两层配置：Layer 0 维持 Dense GQA，Layer 1 改为 MSA。Layer 0 负责
  让 value token 获得局部 K-V 上下文，Layer 1 的 Router/Main 再做远程 retrieval。
- Coverage 数学优先做独立 transparent helper；Main q/k 不向 trainer 大范围暴露，后续可由
  MSA attention 在 diagnostic 模式调用 helper，只返回 scalar aux。
- 跨阶段数据规划已另存 `main:docs/learning/LONG_TERM_ROADMAP.md`；当前 C06 不引入
  WikiText/tokenizer/FineWeb 主线。

### Evidence boundary

仍然没有 C06 Python 实现或 runtime evidence。上述都是已确认设计，不代表 Coverage、
synthetic task、FULL overfit 或 Router learning 已经运行通过。

### Next action

从 C06-A 正式开始实现：先写透明 Coverage/Oracle helper 与 hand-checkable tiny test；
通过后再进入 C06-B synthetic generator。
## 2026-10-09 — User-approved chapter redesign and C07 merger

Previous synthetic associative recall as mandatory C06 main task is superseded. The chapter now
starts from Tiny Shakespeare character-level next-token training, Dense baseline, then one selected
MSA layer (a single-layer Transformer is valid), Routing KL + Coverage, FULL→SPARSE, Router fault,
no-warmup, multi-layer smoke. Previous C07 Dense→MSA CPT folded into optional C06-F; WikiText
pipeline is not a new prerequisite. Updated contract, plan, handoff, state and cross-phase roadmap.

**Evidence boundary:** design/doc changes only; no new Python implementation or training runs
asserted. Next action C06-A corpus + Dense baseline.

## 2026-10-09 — Pre-Codex handoff prepared (first real-text baseline)

- Reviewed AGENTS.md and COACHING_PROTOCOL.md for learner-first local handoff routine.
- GPT design candidate: seq_len=128 for Dense char-level baseline; for a later MSA
  experiment block_size=16/top_k=2 gives 8 blocks and genuine top-k competition.
  These are starting settings, not experimental evidence or immutable contracts.
- First local Codex checkpoint limited to Tiny Shakespeare reproducible char-level data
  and original Dense TinyLM train/validation baseline. MSA integration, KL, Coverage,
  FULL/SPARSE switch and controlled experiments must not be prematurely implemented.
- End handoff with test outputs/data inspection/train+validation curves and known gaps;
  return to GPT for next design decision.

**Evidence boundary:** documentation only; no local download, baseline training or tests
observed in this session.
