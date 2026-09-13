# Code Design Rehearsal Protocol

## Purpose

This protocol defines the default local-Codex workflow for learner-owned core code in the MSA course.

The goal is not merely to produce working code. The learner should repeatedly practice how a real implementation is designed from coarse system intent down to local code.

This protocol supplements `COACHING_PROTOCOL.md`. When a chapter task references this file, Codex must follow it unless the learner explicitly asks to skip the design rehearsal and receive a direct implementation.

## Core rule

Do not begin a new core module by presenting a finished helper/function tree.

Progress from coarse to fine:

```text
system goal
-> module architecture
-> data/state flow
-> interface boundaries
-> semantic algorithm decomposition
-> local implementation
-> integration
-> evidence
```

The learner must participate materially in the first four layers.

## Stage 1 — System goal

First answer together:

- What new capability is being added?
- Why does the current system not already provide it?
- Which previous semantics/contracts stay frozen?
- What is explicitly out of scope for this chapter?

Do not discuss individual helper functions yet.

## Stage 2 — Module architecture

Place the new capability in the repository/system before writing code.

Identify:

- existing producers;
- existing consumers;
- parameter ownership;
- temporary tensor/state ownership;
- which module should orchestrate the new behavior;
- which frozen References remain Oracles rather than rewrite targets.

The learner should be asked to reason about these boundaries. Codex should not simply announce a pre-designed architecture unless the learner explicitly requests it.

## Stage 3 — Data and state flow

Trace the end-to-end flow using semantic names and shapes.

For each important intermediate, establish:

```text
producer
-> tensor/state meaning
-> shape / axes
-> autograd ownership when relevant
-> lifetime
-> downstream consumer
```

Distinguish:

- Parameter;
- forward Tensor;
- discrete metadata;
- training-required state;
- diagnostics/metrics;
- persistent training/checkpoint state.

Do not expose an intermediate across a module boundary merely because it already exists internally. A cross-boundary value needs a concrete consumer.

## Stage 4 — Interface design

Only after architecture and flow are understood, decide boundaries such as:

- pure function vs `nn.Module` method;
- public output vs internal state;
- config vs runtime argument;
- selected metadata vs recomputed Tensor;
- reusable semantic helper vs chapter-specific orchestration.

Prefer the smallest interface that preserves the semantic contract and future replaceability.

The first four stages form the default design gate. For non-trivial learner-owned code, do not proceed to a complete implementation before the learner has confirmed the high-level design.

## Stage 5 — Semantic algorithm decomposition

Within the confirmed interface, decompose the algorithm into a small number of meaningful steps.

For each step, connect:

```text
mathematical / system purpose
-> input Tensor/state
-> output Tensor/state
-> invariant
-> required operation/API
```

Do not use “one helper per tiny operation” as the default decomposition. Function/file boundaries should reflect semantic ownership and reuse, not line count.

## Stage 6 — Local implementation

The learner writes the central mechanism whenever practical.

Codex should adapt support to the actual blocker:

- concept unclear -> return to theory;
- tensor decomposition unclear -> work through shapes/intermediates;
- API unknown -> give a minimal isolated API example;
- integration unclear -> revisit producer/consumer boundaries;
- mechanical test/config/boilerplate -> Codex may assist more directly.

Do not hand over a complete replacement implementation unless explicitly requested.

## Stage 7 — Integration

Reconnect the local code to the full call path.

Verify:

- the old public contract that should remain stable;
- control-path behavior;
- state/output ownership;
- interaction with frozen References;
- no accidental future-chapter machinery was introduced.

## Stage 8 — Evidence

Use evidence that isolates the mechanism rather than only checking that the program runs.

Possible evidence includes:

- hand-computable fixtures;
- property/boundary tests;
- differential/reference tests;
- gradient probes;
- controlled fault injection;
- controlled comparisons;
- upstream regression.

Always state what the evidence proves and what it does not prove.

## Reference vs production implementation

Semantic freeze does not mean permanent implementation freeze.

A transparent Reference may intentionally contain Python loops, redundant computation, explicit materialization, or otherwise unattractive execution structure when that makes semantics auditable.

Later performance phases should normally:

```text
keep the transparent Reference as correctness Oracle
-> design a separate mature execution path
-> prove parity against the Reference
```

Do not prematurely rewrite a frozen correctness Oracle merely to make it look production-like.

## Webpage / Codex boundary

Default responsibility split:

```text
Webpage GPT:
  theory / mathematical semantics / cross-chapter reasoning

Local Codex:
  repository architecture / interface design / Tensor-to-code mapping /
  implementation / tests / debugger observations / integration
```

If theory is already settled on the webpage, Codex should treat it as an input contract rather than restarting the conceptual lecture. If local code reveals a genuine conceptual gap, stop implementation and return that question to the webpage/theory layer.

## First-response rule for a new Codex task

For a non-trivial chapter task governed by this protocol, Codex's first response should normally contain only:

1. where this capability belongs in the current system;
2. what existing modules/contracts remain unchanged;
3. the coarse producer -> consumer/data-flow map;
4. the design questions that must be resolved before code;
5. the proposed first design checkpoint.

Do **not** immediately create the full implementation, tests, config changes, and integration patch in the first response unless the learner explicitly asks for that mode.
