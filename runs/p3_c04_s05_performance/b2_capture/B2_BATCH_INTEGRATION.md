# MSA Stage B2 — unattended one-shot collection

## Deliverable

`b2_batch_collect.py` is a complete Python **integration candidate**, intended to be placed in:

`runs/p3_c04_s05_performance/b2_capture/b2_batch_collect.py`

It reuses the existing `capture_lib`, `probe_driver.execute_capture`, `validate_capture`, `ncu_readback`, and `nsys_export`; it does **not** modify learner-owned kernels or frozen reference implementations. Unlike the existing `probe_driver.main`, the batch entrypoint explicitly authorizes its full G3 workload once, then calls the same `execute_capture` backend with `gate="G3"` in each isolated child process.

### Coverage

- 6 compile snapshots: `main` for N=1024/4096/8192 and Ksel=8/32. Correctness also compiles the Index and Selection producers.
- 18 Nsight Compute single-kernel captures, using the eight directed sections established by G2.
- 13 Nsight Systems Graph timeline captures, using three Graph replays.
- 30 independent Timing captures (deliberately repeats historical measurements).
- **67 actions total**. The four optional NCU variants marked `NOT_READY` are **not** silently included and must be reported as outstanding.

### Commands

Run these from the repository root after local integration tests:

```bash
.venv/bin/python runs/p3_c04_s05_performance/b2_capture/b2_batch_collect.py --plan
```

To authorize **the entire run once** (including GPU execution, local commits and pushes):

```bash
.venv/bin/python -u runs/p3_c04_s05_performance/b2_capture/b2_batch_collect.py \
  --execute --acknowledge-full-b2 --commit-every 5
```

The runner emits the `batch-...` ID into the generated evidence directory. Resume with:

```bash
.venv/bin/python -u runs/p3_c04_s05_performance/b2_capture/b2_batch_collect.py \
  --execute --acknowledge-full-b2 --batch-id batch-<ID> --resume
```

If a task failed, no automatic retries occur. After reviewing the failure, a new attempt requires `--resume --retry-failed` and preserves the original failed run.

### Automated acceptance

- Report validator must return PASS, with exit code 0.
- NCU: exactly one target kernel, correct name, all eight directed sections, positive replay passes, no section reduction.
- NSYS: kernel row count equals 3 × graph nodes, expected node IDs and kernel names, target NVTX label exists, no lost/dropped events.
- Timing: expected object has exactly 60 samples.
- Compile: compiled Main IR or binary is present.
- Recorded source SHA-256 must remain unchanged throughout the batch.
- CPU-only `run_preflight.py` is executed automatically before the first GPU action; 8 GiB free-disk check occurs before each task; existing report-size validator governs NCU/NSYS output.
- Each task runs in a separate process group, with a configurable 3-hour timeout by default. On timeout or Ctrl-C, the profiler process group is terminated and the batch stops, leaving available evidence.

### Commit/push contract

- Each Git commit uses a **temporary alternative index** containing HEAD plus only the selected `b2_evidence` directories. The existing staged S04 evidence is not included in the commit.
- After the commit advances HEAD, only the selected evidence paths are refreshed in the original index; the existing S04 staged entries and `.vscode` state must remain identical.
- Git pushes are fast-forward to `origin/learn/phase3`. No pull, reset, rebase, stash, checkout or force push.
- 50 MiB single-file push cap: if exceeded, stop instead of losing evidence or silently omitting raw files.
- At each successful five-task checkpoint, raw evidence and batch state are committed and pushed. On interruption, completed but unpushed runs are detected for archival upon resume.

### IMPORTANT: local validation still required

**Do not run the full GPU batch merely because this standalone file passed syntax checks.** The file was authored outside your WSL checkout and has **not** been tested on your actual NVIDIA stack. First let local Codex copy it into the repo, inspect import/interface compatibility, add CPU-only regression tests, test the status/index/commit logic against an isolated temporary Git repo, and make one controlled `--plan` call. Then commit the script itself with an explicit path whitelist (retaining your staged S04 work), pull/update the local HEAD as needed, and launch the full batch only after those checks pass.

No original run or pre-existing `.ncu-rep`/`.nsys-rep` should be overwritten. The script stops on failure and never automatically advances `CURRENT_STATE.md`, Stage C or chapter Gates. Its machine-generated `batch_review.json` is an identity/integrity check—not a human performance attribution.

### Verified here

- `python -m py_compile`: PASS.
- Synthetic 61-enabled / 4-optional matrix expands to exactly 67 distinct tasks: PASS.
- Temporary local Git repo with a bare remote: alternative-index commit + push preserves an existing staged S04 file, modified `.vscode/settings.json`, untracked backup and ignored `.pt` evidence: PASS.

These checks are **not** substitutes for integration testing on the actual MSA repository.