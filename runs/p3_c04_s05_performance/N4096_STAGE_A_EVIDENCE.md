# P3-C04 S05 N4096 Stage A Evidence

## Evidence boundary

This archive records the learner-run command:

```bash
bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a
```

The run used execution-code commit
`c72ae33ed68c81dd351694f422aa403fdf27609b` on `learn/phase3`, an NVIDIA RTX
A4000 (SM86), PyTorch `2.11.0+cu128`, Triton `3.6.0`, and CUDA runtime `12.8`.
The source snapshot and its SHA-256 manifest are retained in the raw-run
directory.

## Raw evidence

[`stage_a_20261113_194206_n4096_stage_a_jLsqbi`](stage_a_20261113_194206_n4096_stage_a_jLsqbi/)
ended with exit code `0` and printed:

```text
stage_a_status=PASS,case=n4096_stage_a,raw_samples=2160
```

Both `raw_samples.json` and `raw_samples.csv` contain 2160 samples. The run
contains 18 measurement units, three rounds, 20 samples per round, and separate
GPU Event and Host Wall measurements. The manifest labels eviction as
`eviction_attempt`; it does not claim a proven cold-cache state. Input copies
and cache eviction are outside the target timing windows.

## Correctness and graph checks

The case used `B=1`, `N=4096`, `Hq=32`, `Hkv=4`, `D=64`, `Didx=32`,
`block_size=16`, and `Ksel=8`. Route Main passed with zero Selection mismatch
rows and zero NaNs in `Midx`, Sparse Main output, and Sparse Main LSE. The
independent selected-row check covered nine `(query, head)` points at queries
`0`, `2048`, and `4095`, using `rtol=0.02` and `atol=0.02`. Effective support
density was `0.05796924605965614`.

The full Dense Reference was intentionally skipped at N4096; its correctness
coverage comes from the preceding N1024 preflight. All recorded graph
capture/node/output-sentinel checks passed, including single-call and
10-logical-call Dense/Main graphs.

## Selected medians

The following values are descriptive readings from `summary.json`, not an S05
performance acceptance decision:

| Object / mode / cache | GPU Event median | Host Wall median | Boundary |
|---|---:|---:|---|
| Main / Normal / Hot | 887.744 us | 1022.689 us | single call |
| Dense / Normal / Hot | 1345.536 us | 1412.637 us | single call |
| Joint / Normal / Hot | 1301.504 us | 1366.932 us | single call |
| Main / Single Graph / Hot | 874.496 us | 916.875 us | single call |
| Dense / Single Graph / Hot | 1338.880 us | 1402.535 us | single call |
| Main / Batched Graph / Hot | 852.378 us | 859.885 us | amortized over 10 calls |
| Dense / Batched Graph / Hot | 1361.146 us | 1376.853 us | amortized over 10 calls |

## What this does not prove

The archive preserves one Stage A run. It does not by itself establish
run-to-run stability, prove a cold-cache condition, explain variance or
outliers, complete Stage B/Profiler work, or establish the P3-C04 Chapter Gate.
