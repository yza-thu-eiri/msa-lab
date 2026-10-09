# P2-C06 — Small-Corpus MSA Training, Transfer and Routing Diagnostics (C07 merged)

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

## C06-D — FULL warmup → SPARSE training

Reuse C05 authority `global_step < warmup_steps`, same Main parameters, exact-resume mechanisms.
After switching, maintain KL on selected support and use low-frequency Full diagnostics.
Examine switch-time validation loss gap and continued SPARSE trajectory.

## C06-E — Two controlled experiments (retained explicitly)

1. **Router fault:** on fixed checkpoint and held-out data, deliberately corrupt valid non-local
   selected block IDs under support constraints; compare loss and coverage to normal selection.
   Treat impact as functional evidence, not proof of unique causal dependence.
2. **No-warmup:** same initial weights, data stream, compute budget and hyperparameters apart from
   starting directly in SPARSE. Compare train/validation trajectories and Router metrics.

## C06-F — Multi-layer replacement and optional Dense→MSA CPT (former C07)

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
demonstrates alignment to Full Main, not task necessity. If these plus paired/fault results are
ambiguous, use a *small optional* associative-recall synthetic probe with known relevant blocks;
do not make a special KV language a prerequisite for real-text training.

## Exit / boundaries

Evidence: real-text Dense baseline, one-layer MSA training, correct Router gradients, Coverage/
Oracle hand test, paired FULL/SPARSE results, actual warmup switch, one Router fault, no-warmup,
and minimal multi-layer integration; optional checkpoint CPT as time/value justify.

Do not touch frozen C01–C05 semantics absent a proven regression. No custom Triton/CUDA kernel,
reverse CSR/worklist scheduling, fused backward, large-scale tokenizer/dataset infra or FineWeb
pretraining in this chapter. Phase 3/4 own kernel/runtime; post-Gate4 owns larger A4000 training.
