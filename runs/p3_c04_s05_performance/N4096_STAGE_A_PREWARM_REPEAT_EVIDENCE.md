# P3-C04 S05 N4096 Stage A Prewarm Repeat Evidence

## Evidence boundary

This archive records the learner-run command:

```bash
bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a
```

The run used execution-code commit
`f126e6d59d7f9a5e0baf1b7dff674de2b86f8ce2`, which adds one 2.5-second
Sparse Main prewarm before formal sampling. The run used an NVIDIA RTX A4000
(SM86), PyTorch `2.11.0+cu128`, Triton `3.6.0`, and CUDA runtime `12.8`.

## Raw evidence

[`stage_a_20261113_195809_n4096_stage_a_NtqPtg`](stage_a_20261113_195809_n4096_stage_a_NtqPtg/)
ended with exit code `0`. Its stdout records 2848 prewarm launches, all three
completed benchmark rounds, completed Triton cross-checks, and:

```text
stage_a_status=PASS,case=n4096_stage_a,raw_samples=2160
```

Both `raw_samples.json` and `raw_samples.csv` contain 2160 samples. All 11
retained source snapshots match their SHA-256 manifest.

## Correctness and graph checks

Route Main passed with zero Selection mismatch rows and zero NaNs in `Midx`,
Sparse Main output, and Sparse Main LSE. Effective support density remained
`0.05796924605965614`. All seven recorded Graph sentinel checks passed.

As in the first N4096 Stage A run, the full Dense Reference is intentionally
not executed at N4096; that coverage comes from the N1024 preflight.

## Round observations

The following are GPU Event, Normal, Hot medians in microseconds:

| Object | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| Sparse Main | 804.864 | 905.168 | 781.664 |
| Dense Flash SDPA | 1269.248 | 1378.816 | 1325.568 |
| Full Joint | 1281.520 | 1334.576 | 1282.896 |
| Index | 349.152 | 328.016 | 378.304 |
| Selection | 181.248 | 181.760 | 204.240 |

The round-start GPU states were all P2 with memory clock 6500 MHz. Recorded SM
clocks were 1515, 1605, and 1575 MHz; utilization was 99%, 92%, and 94%.

## What this does not prove

This archive preserves one prewarmed Stage A repeat. It does not independently
decide the steady-state performance Gate, prove a cold-cache condition, explain
the remaining round variation, start Stage B/Profiler work, or establish the
P3-C04 Chapter Gate.
