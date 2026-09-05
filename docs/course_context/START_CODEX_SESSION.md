# Start Codex Session — Phase 2 V2.1

Use this entry after pulling `learn/phase2`.

Current course state:

```text
Phase 1: complete and frozen
Phase 2 V2.1: prepared
P2-C01: execution package prepared, chapter not active until explicitly started
```

Prepared C01 materials:

```text
docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
learning_tasks/phase2/test_p2_c01_index_blockmax.py
learning_debug/phase2/test_p2_c01_debug_cases.py
```

The learner-owned source `src/msa_lab/reference/index_blockmax.py` is intentionally **not** created before activation/design agreement.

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

The compact technical handoff is `docs/course_context/PHASE1_SUMMARY.md`.

Do not refactor frozen Phase 1 source for Phase 2 convenience or performance.

The core Phase 2 route is:
C01 Index/BlockMax -> C02 Selection -> C03 one-layer MSA -> forward-half checkpoint -> C04 KL/ownership -> C05 warmup/resume -> C06 tiny routing training -> Gate P2.
C07 Dense->MSA transfer/CPT is post-Gate optional.

P2-C01 currently has a prepared task card, acceptance contract, and debugger fixtures, but no learner source. Do not run the C01 acceptance/debug files until the C01 scaffold exists.

At the moment P2-C01 is prepared but not active. If the learner explicitly says to start C01:
1. establish why Index exists and what changes from Phase 1;
2. show the C01 data flow and finalize the small teaching fixture;
3. establish Qidx/Kidx/Midx shapes, causal BlockMax semantics, output consumer, and evidence boundary;
4. read `docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md`;
5. determine whether the implementation blocker is concept, tensor decomposition, or API knowledge;
6. only after design agreement and chapter activation, create the minimal scaffold `src/msa_lab/reference/index_blockmax.py`;
7. use the narrow debugger before the full C01 acceptance file.

For this first response, report only:
1. branch/state consistency;
2. the prepared Phase 2 route in one compact map;
3. whether C01 is active or only prepared;
4. whether the prepared C01 execution package is present;
5. the smallest next action allowed by the current state.

Do not modify source, update course state, commit, push, or begin C02+ work automatically.
```

## Baseline evidence before future implementation

When a Phase 2 coding checkpoint is explicitly activated, preserve the current stable baseline first:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

After the C01 scaffold exists, use the narrowest debugger/acceptance command from `P2_C01_INDEX_BLOCKMAX_TASK.md` before broad regression.

## Phase 2 execution boundary

Core Phase 2 is transparent PyTorch learned-routing/training semantics. Do not automatically begin performance surrogates, packed/CSR scheduling, reverse metadata, custom autograd backend replacement, Triton/CUDA kernels, online-softmax production tiling, multi-CTA/hierarchical combine, or large-N production benchmarking.
