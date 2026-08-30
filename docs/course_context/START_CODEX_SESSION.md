# Start Codex Session — Phase 2 V2.1

Use this entry after pulling `learn/phase2`.

Current course state:

```text
Phase 1: complete and frozen
Phase 2 V2.1: prepared
P2-C01: prepared, not active until explicitly started
```

## Local pull

From an existing checkout:

```bash
git status
git fetch origin
git switch learn/phase2
git pull --ff-only origin learn/phase2
git branch --show-current
```

If local changes exist, inspect them before switching/pulling; do not discard them automatically.

## Suggested first Codex prompt

```text
We are on the MiniMax Sparse Attention learning repository and preparing Phase 2 V2.1 on branch `learn/phase2`.

Do not edit learner-owned source or activate a chapter automatically.

First run `git branch --show-current` and compare it with `docs/course_context/CURRENT_STATE.md`. The expected branch is `learn/phase2`. Stop and report any mismatch instead of switching automatically.

Read the compact course control plane in this order:
1. `AGENTS.md`
2. `docs/course_context/CURRENT_STATE.md`
3. `docs/course_context/CONTEXT_ROUTING.md`
4. `docs/course_context/LEARNER_CURRICULUM_PROFILE.md`
5. `docs/learning/COACHING_PROTOCOL.md`
6. `docs/course_context/PATCH_GATE_P1_TO_P2-C01.md`
7. the Phase 2 overview and only the prepared/active chapter section of `docs/learning/PHASE2_CODE_TASKS.md`
8. `docs/learning/PYTORCH_PHASE2_NOTES.md` only if an API/implementation question is active

Do not preload future chapter implementation details, hint files, or detailed acceptance assertions.

The learner-first policy is adaptive: distinguish conceptual misunderstanding from math-to-tensor mapping, PyTorch/API, repository-integration, or new-tool/domain blockers. Learner-first does not mean blank-page-first.

The frozen Phase 1 References are read-only by default:
- `src/msa_lab/contracts/support.py`
- `src/msa_lab/reference/masked_dense.py`
- `src/msa_lab/reference/gathered_sparse.py`
- `src/msa_lab/reference/gathered_sparse_backward.py`

Do not refactor them for Phase 2 convenience or performance.

The core Phase 2 route is:
C01 Index/BlockMax -> C02 Selection -> C03 one-layer MSA -> forward-half checkpoint -> C04 KL/ownership -> C05 warmup/resume -> C06 tiny routing training -> Gate P2.
C07 Dense->MSA transfer/CPT is post-Gate optional.

At the moment P2-C01 is prepared but not active. If the learner explicitly says to start C01, first establish: why Index exists, what changes from Phase 1, the current data flow, the small teaching fixture, tensor/shape contract, output consumer, and implementation-readiness blockers. Only then begin learner-owned implementation.

For this first response, report only:
1. branch/state consistency;
2. the prepared Phase 2 route in one compact map;
3. whether C01 is active or only prepared;
4. the smallest next action allowed by the current state.

Do not modify source, update course state, commit, push, or begin C02+ work automatically.
```

## Baseline evidence before future implementation

When a Phase 2 coding checkpoint is explicitly activated, preserve the current baseline first:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

Use the narrowest active diagnostic before broad regression.

## Phase 2 execution boundary

Core Phase 2 is transparent PyTorch learned-routing/training semantics. Do not automatically begin performance surrogates, packed/CSR scheduling, reverse metadata, custom autograd backend replacement, Triton/CUDA kernels, online-softmax production tiling, multi-CTA/hierarchical combine, or large-N production benchmarking.