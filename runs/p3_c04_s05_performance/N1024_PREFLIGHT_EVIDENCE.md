# P3-C04 S05 N1024 Preflight Evidence

## Evidence boundary

This archive records two learner-run invocations of:

```bash
bash runs/p3_c04_s05_performance/run_stage_a.sh n1024_preflight
```

Both invocations used execution-code commit
`b30fd48f30cbce10e845814c209d8cbc502b5dba` on `learn/phase3`, an NVIDIA RTX
A4000 (SM86), PyTorch `2.11.0+cu128`, and Triton `3.6.0`. The source snapshots
and their SHA-256 manifests are retained inside each raw-run directory.

## Attempts

1. [`stage_a_20261113_191907_n1024_preflight_VdeuTb`](stage_a_20261113_191907_n1024_preflight_VdeuTb/)
   ended with exit code `139`. Its `stdout_stderr.log` is empty and no result
   JSON was produced, so the archive does not assign a more specific root
   cause than an observed native-process crash.
2. [`stage_a_20261113_192641_n1024_preflight_0wmmD3`](stage_a_20261113_192641_n1024_preflight_0wmmD3/)
   ended with exit code `0` and printed
   `preflight_status=PASS,case=n1024_preflight`. The saved correctness record
   reports Dense Flash GQA PASS, Route Main PASS, zero Selection mismatch rows,
   and zero NaNs in `Midx`, Sparse Main output, and Sparse Main LSE.

The successful case used `B=1`, `N=1024`, `Hq=32`, `Hkv=4`, `D=64`,
`block_size=16`, and `Ksel=8`. Its full frozen gathered-sparse comparison used
`rtol=0.02` and `atol=0.02`; effective support density was
`0.2214634120464325`.

## What this does not prove

This was a `--preflight-only` run. It does not contain Stage A latency samples,
Graph-mode smoke evidence, profiler evidence, or a performance comparison, and
it does not establish the P3-C04 Chapter Gate.
