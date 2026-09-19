# MSA Course Long-Term Roadmap

This file is the durable cross-phase roadmap on `main`. Chapter-local active state and implementation
workspaces stay on learning branches; future phase planning that must survive branch turnover belongs here.

## Learning progression

```text
Phase 2
  learned-routing correctness + real training semantics
  -> Gate P2

optional P2-C07
  Dense -> MSA transfer / continued pretraining on small real text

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

### P2-C06 — mechanism diagnosis

Primary data remains a small, controllable synthetic routing task.

Requirements:

- stable learnable rule;
- explicit non-local dependency;
- known relevant block;
- fast repeated training/diagnostic runs.

The existing increment task remains only a trainer sanity task because next-token prediction can be
solved from the current/local token and therefore does not establish routing learning.

Primary diagnostics are:

```text
Router Coverage
= Full Main attention mass covered by actual sparse-selected blocks

Oracle Coverage
= maximum Full Main attention mass under the same total-k + forced-local constraint

Router Efficiency
= Router Coverage / Oracle Coverage
```

For GQA, each Main Q head first forms its own softmax probability; probabilities are then averaged
inside the Hkv group before block aggregation. The Oracle must choose one shared block set per Hkv
router, because the real Router serves all G query heads in that group.

Real text may appear only as a tiny optional smoke at the end of C06. Do not introduce substantial
tokenizer / packing / dataset engineering merely to close C06.

### Optional P2-C07 — first real-text CPT

This is the preferred first point to introduce a reusable real-text data path:

```text
WikiText-103 or similarly small public corpus
-> mature existing tokenizer
-> token stream
-> sequence packing
-> train/eval split
-> Dense checkpoint -> MSA continued pretraining
```

Do not train a tokenizer from scratch unless a later research question specifically requires it.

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
mechanism question
-> smallest diagnostic data that isolates it

transfer / real LM question
-> small real corpus

kernel question
-> frozen deterministic fixtures

real A4000 pretraining question
-> modern scalable corpus

long-context question
-> long-document corpus
```

This ordering is intentional: avoid solving tokenizer, data-loader, corpus-cleaning and long-context
engineering before those components become necessary to answer the active learning question.
