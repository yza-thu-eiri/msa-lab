# Gate P2 Review and P3 Handoff

> Review date: 2026-10-29. Verdict: **PASS**. Phase 2 learned-routing / training-semantics is
> complete within its declared tiny-model and transparent-Reference boundary. P3 is prepared but
> not automatically activated by this document.

## What Phase 2 established

```text
Index score
-> causal BlockMax
-> canonical fixed-budget block_ids
-> effective support
-> FULL / SPARSE Main execution
-> Routing-KL and gradient ownership
-> switch / exact resume
-> single-layer functional consequences
-> minimal two-layer propagation and adaptation
```

The chain is supported by hand-checkable Reference semantics, 77 passing regression tests, real-text
training, paired FULL/SPARSE replay, support-policy counterfactuals, single-layer switch trajectories,
and a 7-checkpoint × 4-batch two-layer population audit.

## Gate verdict by claim level

| Claim | Verdict |
|---|---|
| Router/selection/Main semantics are connected and auditable | established |
| Routing loss updates only its intended parameters | established |
| Mode, optimizer and training state survive exact resume/intervention | established |
| Imperfect Routing-KL necessarily means task failure | rejected by evidence |
| Single-layer sparse switch has a blocking training pathology | rejected within the +100-step, single-seed boundary |
| Two-layer upstream perturbation causes broad downstream support cascades | rejected on the frozen held-out population |
| Staged switching is required for two-layer stability | rejected for the current model; synchronous is the default |
| These conclusions generalize to deep/long-context/large models | not established; explicit revisit |
| Sparse execution is already fast on GPU | not established; owned by P3 |

## Frozen semantic assets for P3

- Correctness Oracle: `src/msa_lab/contracts/support.py`,
  `src/msa_lab/reference/masked_dense.py`, `gathered_sparse.py`,
  `gathered_sparse_backward.py`.
- Routing semantics: `reference/index_blockmax.py`, `selection.py`, `routing_kl.py`,
  `routing_diagnostics.py`.
- C06 model-level cases: token effects/cohorts, BF16 low-margin flips, mass-Oracle,
  recency morphology and forced/unforced support policy under `runs/c06_c_historical_paired_audit/`.
- C07 model-level cases: common dual-FF anchor, mode intervention checkpoints, switch trajectories,
  schedule cost summary and population interaction summary under `runs/c07_prepared/` and
  `runs/c07_population_interaction/`.

Key local artifact hashes:

| Artifact | SHA256 |
|---|---|
| `checkpoint_step_20000_dual_ff.pt` | `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8` |
| `population_interaction_summary.json` | `50db4dccd9c7a39e49c0d60f3719a46ac60072b10237366772d4843bf556fdae` |
| `schedule_analysis.json` | `f79ba82945be7221103d411ad07d0e873142aea506fca286a7a99d8b9d6b9ddd` |
| C06 `token_effects_summary.json` | `2ed3e42b80a294212d49d788df6f680718664c98fbc7e640ec0cd2545d2489bc` |

## P3 entry contract

P3-C01 starts from the execution question, not from retraining the Router or repeating FlashAttention
mathematics:

```text
transparent semantic Oracle
-> measure current Reference work and hardware behavior
-> learn SM/warp/memory/launch/profiler boundaries
-> only then design tiled Index/Main execution
```

Fixed-support parity comes before dynamic routing performance. Continuous O/LSE/NLL differences and
low-margin top-1/support flips must be reported separately. Python Reference wall time and logical
pair counts remain different evidence types.

## Deferred but owned

- Four-layer propagation, fair warmup/no-warmup, and train/held-out aligned recovery curves belong to
  model revisit R after P3-C06 cost measurement, or in P5-C03 after P5-C02 if backward remains too expensive (old P4-C02; 2026-11-18 route mapping).
- Width/depth scaling, didx/top-k sweeps, full FP32 training/logits, long-context language ability,
  additional seeds and CPT are research openings, not silent P3 prerequisites.
- Mature sparse metadata/backward, runtime, inference state and distributed behavior remain future responsibilities (new P5, P6, P4 and P7 respectively; see [curriculum](../../../../learning/AI_INFRA_CURRICULUM.md)).

## Reproducibility boundary

Phase 2 source, tests, configs, scripts and documentation are preserved in local closure commit
`2371cda` (`feat: close phase 2 routing training loop`). It has not been pushed. Local runs/checkpoints
have not been verified as remotely backed up. PDF exports were intentionally excluded because they have
not yet been rerendered with the final Gate review. The remaining handoff risk is therefore remote source
and experiment-artifact preservation, not an unidentified dirty source snapshot.
