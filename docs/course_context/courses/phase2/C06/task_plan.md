# P2-C06 Plan — Real-Text Training + MSA (C07 Merged)

## Current checkpoint
```text
active: P2-C06
design: revised 2026-10-09, executable plan ready
implementation: no new C06 runtime evidence yet
next: C06-A real-text data and Dense baseline
```

## Execution loops (GPT designs, learner writes core code with local Codex support)

### Loop 1 — Baseline first, then attention replacement (two checkpoints)

**First Codex handoff checkpoint (now):** Tiny Shakespeare data adapter + Dense TinyLM baseline only. Do not implement MSA replacement until we return to GPT with data and train/validation evidence. Proposed baseline seq_len=128; later candidate MSA settings block_size=16, top_k=2 (8 blocks at N=128), not a frozen hyperparameter decision.

**Second checkpoint (after GPT review):** optional single-layer MSA replacement, FULL and KL training, but requires new explicit learner go-ahead.

### Loop 1 tasks
- [ ] A: Tiny Shakespeare char-level corpus, deterministic train/validation, next-token alignment.
- [ ] A: original Dense TinyLM train/validation loss smoke.
- [ ] B: select a single attention layer for MSA (one-layer model allowed); FULL forward/backward,
      LM+KL, parameter ownership; record initial results.
- Return to GPT with test results / curves, not simply a code-complete claim.

### Loop 2 — Routing evidence + real transition
- [ ] C: hand-checkable Router/Oracle Coverage reference, sparse-active-only aggregation.
- [ ] C: paired FULL/SPARSE evaluation on same checkpoint/data; KL and Index delta.
- [ ] D: FULL warmup→SPARSE training, selected-support KL and low-frequency Full diagnostic.
- Return with loss/coverage trajectories to diagnose.

### Loop 3 — Controls + promotion/transfer
- [ ] E1: one valid Router fault evaluation.
- [ ] E2: no-warmup controlled comparison.
- [ ] F: minimal multi-layer replacement and per-layer KL/coverage smoke.
- [ ] F optional: trained Dense checkpoint→MSA Main weight transfer and small-corpus CPT
      (absorbs former C07; no separate chapter).
- Decide Gate P2 evidence and distinguish trainability from genuine long-range routing.

## Hard boundaries
- Do not build a synthetic K/V dataset unless actual results need a controlled stress probe.
- Do not assume Dense+MSA is mandatory or require two Transformer layers for first smoke.
- Preserve C01–C05 semantics; no kernel/performance claims.
- Keep one coherent implementation loop between GPT reviews; learner implements core math/code.
- Main project roadmap lives on `main`; live chapter state lives in `CURRENT_STATE.md`.
