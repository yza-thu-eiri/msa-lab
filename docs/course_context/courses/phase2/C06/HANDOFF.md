# C06 Cold-Start Handoff — Revised 2026-10-09 (C07 merged)

## The decision that overrides previous plans

User prioritized **“can I train a normal tiny LM after replacing attention with MSA?”**
over building a custom associative-recall benchmark. Use existing small real text
(prefer Tiny Shakespeare, character-level next-token prediction), Dense baseline,
then replace one or more Dense GQA attention layers with MSA.

**Prior synthetic K/V mapping task is OPTIONAL only** if normal text and Router
diagnostics do not reveal enough. There is no required Dense+MSA architecture:
one-layer MSA can be the first experiment.

Former C07 transfer/CPT is merged as an **optional extension within C06-F**.
The separate P2-C07 is retired, and Gate P2 follows C06.

## What is already built

C01 Index/BlockMax, C02 local-forced top-k block selection, C03 sparse
Main reference, C04 routing KL/gradient ownership, C05 FULL/SPARSE switch/exact
resume are completed and frozen. C06 implementation is NOT evidenced yet.

Current code path:
- `src/msa_lab/model/tiny_lm.py`: Dense TinyCausalLM; all blocks Dense.
- `src/msa_lab/model/msa_attention.py`: standalone FULL/SPARSE MSA attention.
- `src/msa_lab/training/engine.py`: working tiny trainer currently bound to increment data.
- `src/msa_lab/data/synthetic.py`: increment sanity dataset only.

Do not replace the trainer wholesale. First wire a minimal corpus source and
attention-layer selection.

## Metric contract (unchanged)

Q/K full causal attention -> per Q head softmax -> GQA mean in probability
space -> block mass. Router Coverage sums mass on selected blocks.
Oracle Coverage uses the SAME total-k/local-forced constraints.
Only query rows with `visible_block_count > top_k` enter final mean.
Valid selection implies `router <= oracle <= 1`.
Low-frequency no_grad Full Main diagnostic during sparse phase; sparse KL alone
cannot diagnose missed historical blocks.

## Training contract

Ordinary shifted next-token LM labels across small real-text windows.
FULL MSA: LM CE + lambda_kl * Routing KL on all eligible causal query positions.
C04 stopgrad/teacher ownership remains unchanged.
Use held-out data and pair FULL vs SPARSE evaluations using identical
checkpoint and inputs. Monitor validation loss, KL, Index updates,
Router/Oracle Coverage. A FULL baseline's loss alone does not prove
nonlocal routing quality.

Use C05 global_step-controlled FULL warmup→SPARSE and exact-resume semantics;
selected-support KL continues during sparse phase.

C06-E: both Router fault and no-warmup comparison are retained by explicit
user decision. C06-F: multi-layer promotion; optional trained Dense checkpoint
→ MSA Main-weight copy + continued pretraining on the same small corpus.
No mandatory WikiText/tokenizer infrastructure, no full-scale pretraining.

## Current next step

**C06-A, current local-Codex handoff**: prepare reproducible Tiny Shakespeare char-level batches and run
the existing Dense tiny model to produce a real-text train/validation baseline.

Proposed first setting: seq_len=128. For later MSA experiments, a provisional design is
block_size=16 and top_k=2: 8 token blocks, one local slot and one choice among earlier blocks.
Char-level means tokens are characters, not full words. N=128 is a short-context training
mechanism probe, not long-context validation. Do not set block_size/top_k in C06-A Dense code.

**Handoff contract:** current local Codex run stops after deterministic train/validation data
sanity, Dense baseline finite/decreasing losses, and reproducibility evidence. Do NOT modify
MSA, implement Coverage, integrate KL, inject faults or change C05. Return to GPT for review.
Do not mark C06 closed, create learner exit/ledger, or commit/push learner-owned work without
explicit learner authorization. Use existing .venv, stop if missing.

Then **C06-B**: replace one selected attention layer with MSA; do not
jump ahead to full chapter implementation.

## Files to review

```text
AGENTS.md
docs/course_context/CURRENT_STATE.md
docs/learning/COACHING_PROTOCOL.md
docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md
docs/course_context/courses/phase2/C06/task_plan.md
src/msa_lab/model/tiny_lm.py
src/msa_lab/model/msa_attention.py
src/msa_lab/training/engine.py
```
