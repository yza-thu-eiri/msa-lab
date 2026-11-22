# P1 Start Here — Learning Scope and Verification

## Chapter sequence

| Order | Chapter | Core question | Learner-owned implementation |
|---:|---|---|---|
| 1 | P1-C01 Support Contract | How do selected block IDs define valid causal token support? | `src/msa_lab/contracts/support.py` |
| 2 | P1-C02 Masked-dense Oracle | What is the exact fixed-selection GQA attention semantics? | `src/msa_lab/reference/masked_dense.py` |
| 3 | P1-C03 Gathered Sparse Reference | Can the same semantics be computed using only selected K/V rows? | `src/msa_lab/reference/gathered_sparse.py` |
| 4 | P1-C04 Numerics and Manual Gradients | How do gradients flow through fixed-selection gathered attention? | `src/msa_lab/reference/gathered_sparse_backward.py` |

Follow the chapter order. Each Start Card teaches the new mechanism before the corresponding Task Card implementation begins.

## Test lanes

- Stable baseline: `python -m pytest -q tests/`
- Source compile: `python -m compileall -q src`
- C01 acceptance: `python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py`
- C02 acceptance: `python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py`
- C03 acceptance: `python -m pytest -q learning_tasks/phase1/test_p1_c03_gathered.py`
- C04 acceptance: `python -m pytest -q learning_tasks/phase1/test_p1_c04_numerics_gradients.py`
- Debug drivers: run the matching file under `learning_debug/phase1/` when the current Task Card or tutor requests it.
- Optional transfer: run the matching file under `learning_transfer/phase1/` only after the core chapter work or when explicitly requested.

Pytest's default discovery is restricted to `tests/`. This prevents incomplete chapter exercises from being mistaken for a broken seed baseline.

## Clean Starter open-box checks

Before beginning C01, a clean installation should pass the following checks:

```bash
python -m pytest -q tests/
python -m compileall -q src
python -m pytest --collect-only -q learning_tasks/phase1/
python scripts/check_starter_skeleton.py
```

The acceptance collection must import all four chapter suites without executing them. The skeleton check deliberately invokes the C01 interface and succeeds only when the expected `NotImplementedError` is raised. Do not run the full acceptance suites expecting them to pass on an untouched Starter.

## Phase 1 core Gate

The core Gate is the completion of C01–C04 under their Task Card contracts, including the required acceptance suites, source compilation, and stable baseline regression. Use the exact command ladder in C04's Task Card after the upstream chapters are complete.

The CUDA low-precision transfer test is optional. It is not a substitute for the float64/manual-backward and float32 semantic checks, and it is not required to begin or complete the CPU-first learning path.

The historical P1-C05 freeze record from the original learner repository is not part of this Starter. It records author-specific GPU/benchmark evidence; it is not a fifth learner chapter or an additional Gate.

## Initial skeleton state

The four learner-owned implementation files expose the public interfaces but raise `NotImplementedError`. Acceptance tests are expected to fail when executed before implementation. Successful import and test collection are the correct initial checks; do not expect chapter acceptance to pass on the untouched Starter.
