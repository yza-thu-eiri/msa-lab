# Seed Decision: clean MSA-specific seed with selective contract reuse

## Decision

Build `msa_lab` from a clean repository, but reuse the **validated training-system contracts** of the
earlier `mini_lm_template`. Do not directly fork the official MiniMax-AI/MSA repository and do not
copy the previous template blindly.

## Why not directly reuse `mini_lm_template`

Known strengths:

- train/eval/generate/resume closure;
- config and metrics;
- checkpoint and vocab/config consistency;
- tokens/sec and shape ledger.

Known limitations or unknowns:

- the actual repository was not available for file-level audit here;
- modular attention-backend boundaries are unknown;
- the earlier artifact predates the final MSA contracts;
- full RNG/data-cursor and future MSA-stage state were not fully established;
- migration could preserve accidental coupling that is unrelated to MSA.

Therefore, direct reuse would require an audit before it could be trusted.

## Why not fork the official MiniMax repository

The official public repository is a production inference-kernel package for NVIDIA SM100. It requires
SM100 and nvcc, exposes plan/run and sparse-kernel APIs, and includes csrc/CuTe-DSL implementations,
tests and benchmarks. It is not a small training framework and does not provide the complete paper
training loop as a reusable A4000 baseline.

Using it as the seed would create three problems:

1. the local A4000 cannot execute the main code paths;
2. the learning repository would inherit production complexity before transparent References exist;
3. training, KL, warmup and checkpoint state would still need a separate framework.

## Chosen hybrid

```text
clean training repository
+ proven mini_lm_template contracts
+ official MSA interface/test ideas
- official SM100 implementation coupling
- pre-implemented MSA learning surfaces
```

## Future migration from the old template

If the actual `mini_lm_template` is later supplied, audit and selectively port only:

- experiment-directory helpers;
- metric schema;
- checkpoint compatibility checks;
- eval/generate utilities;
- any tested data utilities.

Do not replace the seed model/backend structure or import old attention semantics without differential
tests.
