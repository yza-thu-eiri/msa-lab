# MSA Lab

A personal research and learning workspace exploring sparse attention, from mathematical correctness to training and GPU execution.

**New here? Start with [MSA Systems Lab](https://github.com/yza-thu-eiri/msa-systems-lab).** It contains selected technical investigations, reference implementations, and documented experiments from this same project.

**Current GPU project · 2026-12-22** — [MSA2 on Ampere](https://github.com/yza-thu-eiri/MSA2_Ampere) owns the SM86 forward implementation and new benchmarks. The [Phase 3 workspace](https://github.com/yza-thu-eiri/msa-lab/blob/learn/phase3/docs/course_context/CURRENT_STATE.md) preserves the MSA1 experiments and their exact resume point. Revisit them for a specific comparison or learning question.

This repository preserves the original development process. The default `main` branch is the historical seed, not a summary of current progress. Selected results are curated separately when ready for release.

---

## Historical seed v0.2 (main)

`msa_lab` is a learning-first repository that will evolve continuously through MSA Phases 1–4.

## Seed decision

This seed is built cleanly from scratch, while reusing the **proven training contracts** of the earlier
`mini_lm_template`:

- train/eval closure;
- metrics;
- checkpoint/resume;
- deterministic RNG capture;
- experiment directories;
- backend dispatch;
- small GPU/CPU smoke runs.

It does **not** copy unknown legacy implementation details, because the actual previous repository was
not available for file-level audit in this environment.

## What the seed implements

- a small dense causal GQA language model;
- a backend interface for attention execution;
- a synthetic learnable next-token dataset;
- training, metrics, checkpoint and resume scaffolding;
- CPU tests proving the seed itself is sound;
- empty Phase 1–4 extension packages.

## What the seed intentionally does not implement

The following are learning surfaces and remain empty:

- block-selection/support materialization;
- masked-dense MSA Oracle;
- gathered sparse Main Reference;
- Index Branch and Top-k;
- selected-support KL;
- MSA warmup/sparse switch;
- Triton kernels;
- reverse CSR/worklists/slots;
- stable combine;
- manual MSA backward.

These must be added chapter by chapter.

## Quick start

```bash
python -m pip install -e .[dev]
pytest
python -m msa_lab.training.cli --config configs/dense_smoke.json
```

## v0.2 additions

- evaluation and generation commands;
- run manifest and resume compatibility;
- extensible trainer/metric state;
- per-layer auxiliary outputs;
- dense overfit config.
