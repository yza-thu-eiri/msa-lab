# A4000 Kernel scope and resource-budget draft

Historical pre-Phase-3 feasibility envelope, not a final configuration or current scope/time budget. Verified C04 actual baseline and evidence are in [C04 Handoff](course_context/courses/phase3/C04/HANDOFF.md). Current C05 scope and later paged/decode work are governed by [canonical curriculum](learning/AI_INFRA_CURRICULUM.md) and active TASK; the candidate envelope below must not override them.

## Mandatory semantic target

The formal Main Kernel must demonstrate **group-internal K/V reuse**.

Allowed implementations:

1. full-group fused: one program handles all `G` query heads;
2. head-tiled group fused: one program handles a subset of heads while retaining measurable K/V reuse.

The Gate tests the mechanism, not a rigid one-program layout.

## Initial candidate envelope

| Parameter | Initial candidates |
|---|---|
| dtype | FP16 input, FP32 state |
| head dimension | 32 or 64 first; 128 after feasibility |
| value dimension | equal to head dimension initially |
| block size | 16 or 32 locally; 64/128 later |
| selected blocks | 2–8 initially |
| GQA ratio G | 2 or 4 first; 8/16 only after resource checks |
| sequence | 128–2048 for local tests |
| layout | contiguous causal self-attention |
| features excluded | dropout, varlen, paged KV, decode, quantization |

## Resource reasoning

A program maintaining `G` independent output accumulators has approximate accumulator elements:

```text
G × Dv
```

plus `G` max/sum states, Q fragments and temporary score fragments. Register pressure must be
measured rather than guessed.

## Required decision evidence

For each candidate:

- compilation succeeds;
- register/spill information if available;
- occupancy/profiler evidence;
- correct O/LSE;
- per-head vs fused K/V-load model;
- latency;
- fallback rule.

A head-tiled implementation passes if it proves real group reuse and explains the remaining repeated
loads.
