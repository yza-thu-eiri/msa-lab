# P3-C04 S05 N4096 Stage A 10-Second Prewarm Evidence

## Evidence boundary

This archive records the learner-authorized run:

```bash
bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a
```

The run used execution-code commit
`b877be43c40c7aa663ca1a1f310680717476cfdf`, which extends the Sparse Main
steady-state prewarm to 10 seconds. The environment was an NVIDIA RTX A4000
(SM86), PyTorch `2.11.0+cu128`, Triton `3.6.0`, and CUDA runtime `12.8`.

## Raw evidence

[`stage_a_20261113_200829_n4096_stage_a_Q7n9rM`](stage_a_20261113_200829_n4096_stage_a_Q7n9rM/)
ended with exit code `0`. Its stdout records 11310 prewarm launches, all three
completed benchmark rounds, completed Triton cross-checks, and:

```text
stage_a_status=PASS,case=n4096_stage_a,raw_samples=2160
```

Both `raw_samples.json` and `raw_samples.csv` contain 2160 samples. All 11
retained source snapshots match their SHA-256 manifest.

## Correctness and graph checks

Route Main passed with zero Selection mismatch rows and zero NaNs in `Midx`,
Sparse Main output, and Sparse Main LSE. Effective support density was
`0.05796924605965614`. All seven recorded Graph sentinel checks passed.

As in the preceding N4096 runs, the full Dense Reference is intentionally not
executed at N4096; that coverage comes from the N1024 preflight.

## Round observations

The following are GPU Event, Normal, Hot medians in microseconds:

| Object | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| Sparse Main | 793.408 | 876.544 | 741.376 |
| Dense Flash SDPA | 1330.688 | 1339.872 | 1322.496 |
| Full Joint | 1294.336 | 1329.152 | 1305.984 |
| Index | 341.936 | 328.192 | 334.336 |
| Selection | 171.520 | 164.864 | 167.760 |

All three round-start GPU states were P2 with memory clock 6500 MHz. Recorded
SM clocks were 1485, 1770, and 1560 MHz; utilization was 99%, 92%, and 95%.

## What this does not prove

This archive preserves one 10-second-prewarmed Stage A run. It does not by
itself decide the steady-state performance Gate, explain the remaining Sparse
Main round variation, prove a cold-cache condition, start Stage B/Profiler
work, or establish the P3-C04 Chapter Gate.
