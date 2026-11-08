# P3-C03 S04 — Local Codex Review Handoff (2026-11-08)

## Status and scope
- **Review branch:** `review/p3-c03-s04-selection-20261108` (based on `learn/phase3`).
- **Target file:** `runs/p3_c03_selection_learner/selection_experiment.py`.
- **Status:** learner-owned implementation staged for **GPU correctness review**; not a completed S04 gate.
- Preserved the **original five cases**, each with `block_m=16`: `main`, `fast_only`, `tail`, `tie`, `small_margin`.
- Uses a 2D grid `(ceil(N/BLOCK_M), B*Hkv)`; query tiles may cross math blocks.
- In M5, `winner_valid = slot < visible_block_counts` and `num_blocks` sentinel handle partially filled rows. Do not replace this with `block_size % BLOCK_M == 0` unless there is new user approval.
- M1-M6 is the learner-owned selection kernel. No edits to frozen P2 Reference or S03 kernel.

## Safe local review
1. Inspect `git status` and preserve all uncommitted local changes. Do not force checkout, reset, overwrite, or auto-merge the learner working tree.
2. Fetch the review branch. Prefer a **separate Git worktree** if the existing workspace is dirty; compare this staged file against the current local S04 before changing anything.
3. Perform static Triton review: 2D program ownership, `[Q,K]` and `[Q,S]` broadcasting, strides, masks, `tl.full` / `tl.sort` / `tl.argmax` API on the installed Triton version, causal/local, invalid-score sentinel, canonical ordering, tie determinism, no duplicate valid IDs.
4. From the repository root in the A4000 environment, ensure package imports are configured (`uv run` / existing project environment), then run in this order:
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case fast_only`
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case tail`
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case tie`
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case small_margin`
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case main`
   - `python runs/p3_c03_selection_learner/selection_experiment.py --case all`
5. If available and S03 is compatible, also run `--source index --case main` and `--source index --case fast_only`. Distinguish S03 score precision differences from a selection bug.
6. Record hardware, Python/PyTorch/Triton version, exact commands, logs, PASS/FAIL and `mismatch_rows`. If compile/runtime fails, record the first traceback and a minimal root cause. No invented GPU evidence.
7. Create `runs/p3_c03_selection_learner/S04_LOCAL_CODEX_REVIEW.md` with findings, changes, test evidence, unresolved risks and next step (S05 profile). Preserve learner's M1-M6 axis comments.
8. Commit and push the reviewed result **to this same review branch**. Report the new HEAD SHA back to the user; the assistant will review that explicit SHA in a subsequent conversation turn.

## Guardrails
- Do not mark P3-C03 closed: S05 benchmark/profile and chapter gate are separate.
- Do not rewrite the learner's core selection algorithm wholesale without explicit approval; prefer minimal corrective patches accompanied by explanations.
- Keep P2 `src/msa_lab/reference/selection.py` frozen, and leave S03 kernel unchanged.
- Avoid claims of successful A4000 execution until actual logs demonstrate them.

## Learning issue to track
Axis semantics: `Q` = Query rows, `K` = candidate Block columns, `S` = output Selection Slots. For any new vector/mask, annotate **what values mean**, **which axis they vary over**, and **their shape**. Recommend a small transfer drill during S05/C04, not a new full chapter.
