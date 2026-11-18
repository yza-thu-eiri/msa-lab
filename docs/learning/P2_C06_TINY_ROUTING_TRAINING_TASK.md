# P2-C06 — 单层真实文本训练、路由诊断与切换

> 2026-10-23：本章已由 learner 确认关闭。`+100` paired switch 与 5-step support trajectory
> 未发现阻塞性病态；更细 loss/gradient/precision 分解已按触发条件登记，不是未完成 gate。

> 2026-10-22 更新：C06 保留 A–D；E1 fault 在 paired、Oracle 与 forced/unforced 证据完成后
> 降为可选 stress probe。两层交互移入
> 全新 P2-C07；四层与 no-warmup 移入高效 backend 后的正式回访 R。详细合同见
> [训练到执行阶段计划](P2_TRAINING_TO_P3_PLAN.md)。旧 CPT 章与新 C07 主题不同。

> Active on `learn/phase2`. Revised 2026-10-09 after user discussion. Previous P2-C07
> Dense→MSA transfer/CPT is incorporated here as an optional experiment rather than a separately
> required chapter. No new C06 runtime evidence is claimed by this design revision.

## Chapter question

Can a small causal LM learn on a readily available text corpus when one or more Dense GQA attention
layers are replaced with MSA? Do the Router and FULL→SPARSE transition behave as intended, and
can we verify them without developing a bespoke synthetic benchmark first?

## Corpus, model and training baseline

- **Primary data:** nanoGPT-style Tiny Shakespeare character-level corpus; minimal char↔ID vocabulary,
  reproducible train/validation split, deterministic sampling of next-token windows. Pin/cache data.
- Use current `TinyCausalLM`, engine and existing transparent MSA modules. Keep existing increment
  synthetic generator only as regression smoke.
- First establish a Dense LM validation-loss baseline, then support replacing **one selected
  attention layer** with MSA. Do not mandate Dense+MSA or exactly two Transformer layers: a single
  MSA layer is a valid minimal experiment if FULL can learn; keep width/depth constant for comparisons.
- FULL MSA and Dense share Main projection semantics. In a weight-transfer comparison, copy compatible
  Main weights and initialize the new Index weights independently; distinguish transferring a trained
  checkpoint from independently initializing a replacement architecture.
- Ordinary real-text next-token prediction supervises the sequence; no special last-token retrieval
  label or task-specific Query token is required.

## C06-A — Real-text pipeline and Dense baseline

Minimum deliverable: Tiny Shakespeare input_ids/labels [B,N] + deterministic split/batch provenance,
a short Dense TinyLM training run with train and validation loss, and no unnecessary data framework.
Confirm labels are correctly next-token shifted and evaluation doesn't reuse training positions.

## C06-B — Minimal MSA replacement and FULL-mode training

Support selecting one layer's attention implementation and keep FFN/residual/head unchanged.
Confirm FULL forward/backward, Index parameter identity/ownership and optimizer path.
FULL model uses `LM loss + lambda_kl * routing_kl`; C04 teacher and detached Index input contracts
remain frozen. Routing KL initially spans all valid query positions.

A one-layer Transformer with MSA is acceptable. Increase layer count only if FULL learnability or
a concrete consumer requires it. FULL-mode Router selection is diagnostic, not Main support authority.

## C06-C — Coverage / Oracle and paired evaluation

Compute Full Main causal probabilities: Q-head softmax first; mean across GQA Q heads *in
probability space* to Hkv group; then sum into block masses.

- Router Coverage: full Main attention mass on actually selected blocks.
- Oracle Coverage: maximum mass with identical total top_k budget and current-local mandatory.
- Optional Router Efficiency: ratio of the two scalars.
- A single KV-group Router serves all associated Q heads; Oracle cannot select separate blocks per Q head.
- Reduce only `visible_block_count > top_k` (sparse-active query positions). Define no-eligible-row
  behavior; valid results obey `0 <= Router Coverage <= Oracle Coverage <= 1`.
- Implement transparent math under `src/msa_lab/reference/`; focused hand-checkable fixture, not a
  sprawling metrics framework. Prefer scalar aux from attention diagnostic path to exposing q/k to trainer.
- Evaluate FULL and SPARSE **on identical held-out inputs at the same checkpoint**, no optimizer
  step; log train/validation loss, KL, Index parameter delta, coverage/oracle.
- Small `N` with `visible_block_count <= top_k` cannot establish meaningful sparse selection:
  ensure at least some evaluation positions have real competition.

Sparse normal training must not recompute Full Main attention every step. Perform low-frequency
no_grad Full diagnostics, especially to reveal missed blocks that selected-support KL cannot see.

### C06-C evaluation contract (review candidate)

C06-C answers four different questions in order. Do not use one scalar as a substitute for the
whole chain.

```text
distribution tracking
-> selected-block quality
-> layer-local functional error
-> end-to-end LM consequence
```

#### 1. Evaluation population and aggregation

- Freeze the checkpoint and run every arm under `no_grad`; no optimizer step, RNG/data-cursor
  advancement or parameter mutation is allowed.
- Use the identical deterministic held-out token scan for all arms. NTP validation loss is token-weighted.
- Coverage is reduced only across sparse-active `[batch, query, Hkv]` rows whose
  `visible_block_count > top_k`; report the eligible-row count with every result.
- Compute coverage sums/reductions in FP32 even when model projections use bf16.
- Multi-layer results remain per-layer first. A model-level mean may be added, but may not replace
  the per-layer values.
- Primary comparisons use matched layer-0/layer-1 checkpoints at steps 20k and 50k. Step 20k is near
  the useful LM region and is the B2.5 source; step 50k exposes the observed layer-position Router
  divergence while held-out LM remains comparable. Fixed-batch diagnostic finals are not primary
  C checkpoints.

#### 2. Selection-quality metric

For each eligible row, let `mass[block]` be Full Main causal attention probability summed into that
block after per-Q-head softmax and GQA probability averaging.

```text
Router Coverage    = sum mass over Router-selected valid blocks
Attention Mass Loss = 1 - Router Coverage
```

`Attention Mass Loss` is the primary first-pass readout: it directly states how much probability
mass from FULL Main is removed by the actual Sparse support. Top-k identity overlap is not required;
near-tied blocks can change identity without materially changing captured mass. The mathematical
Reference must satisfy, up to numerical tolerance:

```text
0 <= Router Coverage <= 1
0 <= Attention Mass Loss <= 1
all-visible budget -> Router Coverage == 1 and Attention Mass Loss == 0
```

Oracle Coverage remains a second-stage attribution tool: if the first pass exposes meaningful mass
or functional loss, compare Router Coverage against the maximum mass available under the identical
`top_k` and mandatory-local budget. It is not required on the first TensorBoard/readout surface.

#### 3. Paired functional metrics

The first pass evaluates the same checkpoint and held-out inputs under two execution arms:

| Arm | Selection / Main execution | Question |
|---|---|---|
| FULL | all causal keys | no-sparsification reference |
| ROUTER-SPARSE | actual Index-selected block IDs | deployed Router consequence |

Record:

- layer-local attention-output relative RMS error against FULL, after `o_proj` and before residual;
- held-out token-weighted NTP loss and
  `ntp_loss_gap = router_sparse_validation_loss - full_validation_loss`;
- the same NTP loss gap restricted to sparse-active prediction positions;
- Router Coverage, Attention Mass Loss and eligible-row count.

For the layer output, use one global relative RMS over sparse-active positions rather than averaging
per-token ratios with unstable near-zero denominators:

```text
output_relative_rms = sqrt(sum((sparse_output - full_output)^2)
                           / (sum(full_output^2) + epsilon))
```

`NTP loss` is the ordinary next-token negative log-likelihood/cross-entropy. The paired gap answers
whether the internal Sparse perturbation reduces the probability assigned to the true next tokens.
The overall gap is the task-level result; the sparse-active gap aligns directly with the rows used by
Attention Mass Loss and output RMS.

Only if this first pass finds a meaningful functional gap, add attribution arms:

| Attribution arm | Question |
|---|---|
| ORACLE-SPARSE | is the loss caused by the sparse budget itself, or by Router selection quality? |
| FAULT-SPARSE（可选） | 若自然证据仍含糊，更强的合法 corruption 会造成多大后果？ |

The mass-maximizing Coverage Oracle is not an LM-loss Oracle. Its NTP result is attribution evidence,
not a guaranteed lower bound, because values and downstream nonlinearities also matter.

#### 4. Supporting diagnostics, not final gates

Routing-KL, teacher/student entropy, top-1 mass, parameter distance and gradient norms remain useful
for explaining *why* a Router behaves as observed. They do not by themselves decide whether the
Router is functionally adequate. In particular, high KL with low Attention Mass Loss and a negligible
ROUTER-SPARSE functional gap is not a demonstrated deployment failure.

#### 5. Interpretation matrix

| Observed result | Current interpretation | Next experiment |
|---|---|---|
| KL high, Attention Mass Loss small, output/NTP gaps small | distribution mismatch is mostly functionally harmless at this budget | proceed to switch/schedule tests; do not expand Router solely for KL |
| Attention Mass Loss large, output RMS small | missed attention mass carries similar value information | inspect NTP gap before treating Coverage alone as failure |
| Output RMS large, NTP gap small | internal perturbation lies mostly in task-insensitive directions | retain as engineering risk, but do not call it observed NTP failure |
| NTP gap meaningful | Sparse execution has a real task consequence | run Oracle attribution; use fault only if natural sensitivity evidence remains ambiguous |

Numeric adequacy thresholds are frozen only after the first paired baseline exposes the natural
measurement scale. The raw paired deltas and invariants above are frozen before running it; do not
choose a post-hoc metric or checkpoint because it makes one arm look favorable.

## C06-D — FULL warmup → SPARSE training

Reuse C05 authority `global_step < warmup_steps`, same Main parameters, exact-resume mechanisms.
After switching, maintain KL on selected support and use low-frequency Full diagnostics.
Examine switch-time validation loss gap and continued SPARSE trajectory.

## C06-E — 可选 Router fault；no-warmup 移入模型回访 R

1. **Router fault（可选）:** paired FULL/SPARSE、自然 Router/Oracle mismatch 与 forced/unforced
   合法 support 反事实已经证明当前 checkpoint 存在真实 task sensitivity，并足以支持进入切换。
   只有需要校准更强 corruption severity、验证 fault 注入工具，或真实切换与离线证据矛盾时，
   才在固定 checkpoint 上破坏合法 non-local block 并比较 loss/coverage；它不再阻塞 C06。
2. **No-warmup（迁移到回访 R）:** 相同初始权重、数据顺序和总训练 token 预算，比较直接 SPARSE
   与 warmup 策略。计入 warmup 成本，另记实际时间，不假定 token 预算等于计算预算。

## 原 C06-F — 多层迁入新 C07；CPT 保留为可选

以下为原范围说明。P2 最低要求为两层四组合交互与 SS 短续训；
四层传播和完整训练策略比较属于高效 backend 后正式回访，不再阻塞 Gate P2。

After one-layer closure, replace more/all attention layers in the same tiny model. Aggregate
per-layer KL without unintentional layer-count scaling; report per-layer Coverage/Oracle, mode
switch, finite-loss training smoke. Do not demand multi-layer outperform the single-layer baseline.

If useful, continue from an actual trained Dense checkpoint: copy corresponding Main Q/K/V/O
and other matching weights, add fresh Index projections, then train FULL→SPARSE on the **same small
corpus**. This is the former C07's minimum transfer/CPT question, not a separate obligatory
chapter. More realistic GPT-2 tokenizer/WikiText or scale-up only when this becomes an actual
research need, not part of Gate P2 by default.

## Interpretation and optional stress probe

Real-text LM loss demonstrates trainability, not necessarily useful long-range routing. Coverage
demonstrates alignment to Full Main, not task necessity. If these plus paired/selection results are
ambiguous, use a *small optional* associative-recall synthetic probe with known relevant blocks;
do not make a special KV language a prerequisite for real-text training.

## Exit / boundaries

Evidence: real-text Dense baseline, one-layer MSA training, correct Router gradients, Coverage/
Oracle hand test, paired FULL/SPARSE results, support-policy counterfactual, actual warmup switch.
Gate P2 还需新 C07 的最小两层交互证据；C06 关闭不等于整个 Phase 2 关闭。

Do not touch frozen C01–C05 semantics absent a proven regression. No custom Triton/CUDA kernel,
reverse CSR/worklist scheduling, fused backward, large-scale tokenizer/dataset infra or FineWeb
pretraining in this chapter. Historical phase allocation superseded on 2026-11-18: P3 owns GPU forward/hybrid, P4 inference state, P5 full backward/training, P6 runtime, P7 distributed/co-design (see AI_INFRA_CURRICULUM.md).
更大规模训练/CPT 是后续项目选项，见 `AI_INFRA_CURRICULUM.md`。
