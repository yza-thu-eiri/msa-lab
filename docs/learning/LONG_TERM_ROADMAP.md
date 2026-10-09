# MSA Course Long-Term Roadmap

This file is the durable cross-phase roadmap on `main`. Chapter-local active state and implementation
workspaces stay on learning branches; future phase planning that must survive branch turnover belongs here.

## Learning progression

```text
Phase 2 / P2-C06 (C07 merged)
  small real-text Dense baseline + MSA replacement + routing diagnostics
  + optional Dense checkpoint -> MSA continued pretraining
  -> Gate P2

Phase 3
  Triton / GPU kernel correctness, parity, profiler evidence

Phase 4
  mature sparse execution, metadata scheduling, backward and production mapping
  -> Gate 4

after Gate 4
  independent A4000 real-training project
```

## Data / corpus progression

Data complexity should increase only when there is a real consumer.

### P2-C06 — small real-text MSA training (former C07 merged)

The main course training task now uses a ready-made small real-text corpus, initially nanoGPT-style
Tiny Shakespeare with character-level vocabulary and next-token prediction. Establish an ordinary
Dense TinyLM train/validation baseline, then replace one or more attention layers with MSA.
A one-layer Transformer with MSA is a valid initial smoke; Dense+MSA is not mandatory.

Preserve diagnostics:

```text
Router Coverage
= Full Main attention mass on Router-selected blocks

Oracle Coverage
= maximal mass subject to same forced-local, total-k budget

Router Efficiency
= Router Coverage / Oracle Coverage
```

For GQA, per-Q-head softmax precedes mean probabilities within the Hkv router group.
Exclude rows with visible-block count <= top_k from scalar Coverage mean.

Train FULL with LM loss + Index routing KL; compare same-checkpoint FULL/SPARSE evaluation,
execute warmup→SPARSE, then a Router fault and a no-warmup controlled comparison. Multi-layer
replacement follows one-layer validation.

The **former optional P2-C07 is absorbed into C06-F** as optional trained Dense checkpoint→MSA
Main-weight transfer and continued training on the same small corpus. More advanced WikiText/tokenizer/
packing is not required for P2 Gate and may be introduced later if scientifically needed.

The old associative-recall synthetic task is now an optional controlled stress probe, not the
primary C06 dataset. Existing increment synthetic task stays a trainer regression fixture.

### Phase 3 / Phase 4

Freeze and reuse the existing datasets / deterministic fixtures.

Do not change corpus and attention backend at the same time when proving:

- Reference vs Triton parity;
- kernel correctness;
- profiler attribution;
- sparse scheduling/backward semantics.

The training text itself is not the research variable in these phases.

### After Gate 4 — A4000 real-training project

Only after the core MSA mechanism and execution path are closed, start the actual small-scale
pretraining project on the RTX A4000 16GB.

Preferred progression:

```text
modern public pretraining corpus
(e.g. controlled FineWeb-Edu / FineWeb-Edu-Dedup subset)

1M-5M tokens
-> 10M
-> 50M
-> 100M+ when compute/time justify it
```

At this point it becomes appropriate to study/implement the real data engineering surface:

- tokenizer choice and vocabulary;
- dataset download / streaming / local cache;
- document boundaries and packing;
- shuffling and deterministic cursors;
- train/validation split;
- throughput and host->device pipeline;
- checkpoint/data-position exact resume.

### Later long-context experiments

Use long-document corpora such as PG19 / Project Gutenberg when the actual research question becomes
long-context sparse attention, e.g. 512 -> 1K -> 2K+ context.

Do not pull this work forward into Phase 2 simply because such datasets are available.

## Scope rule

```text
small-model trainability question
-> ready-made tiny real-text corpus and a Dense baseline

routing causality ambiguity
-> optional controlled synthetic probe

transfer / CPT question
-> small corpus + pretrained Dense checkpoint

kernel question
-> frozen deterministic fixtures

real A4000 pretraining question
-> modern scalable corpus

long-context question
-> long-document corpus
```

This ordering is intentional: avoid solving tokenizer, data-loader, corpus-cleaning and long-context
engineering before those components become necessary to answer the active learning question.
