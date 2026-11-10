# P3-C03 S05 learner analysis notes (analysis in progress)

Status: **evidence collected; analysis ongoing; C03 Gate remains pending**.
This file records interpretation and candidate optimizations only. It does not authorize code changes, new profiling runs, or Gate closure.

## A01 · Index causal future-only tile pruning (deferred)

**Verified current implementation:** `runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py` uses a rectangular CTA grid `(ceil(N/BLOCK_M), ceil(N/BLOCK_K), B*Hkv)`. Every CTA loads Q/K and executes `tl.dot`, then applies elementwise `query_offsets >= key_offsets` masking and reduces to `Midx`. It does **not** have a tile-level early skip for wholly future-only query/key tiles. Source examined on Round 2 experiment branch.

**Concrete case:** Main N=1024, BLOCK_M=16, BLOCK_K=128, B=1, Hkv=4. Grid is `(64,8,4)` = 2,048 CTAs. A query tile `i` and key tile `j` are wholly future-only if `j * BLOCK_K > min((i+1)*BLOCK_M,N)-1`. There are 896 such CTAs (43.75%) and 1,152 CTAs with at least one causally valid score. These are **CTA counts**, not a measured speedup or actual DRAM traffic count.

**Correctness caveat:** Frozen P2 Index Reference requires future-only Midx entries to be `-inf`. A simple early return without a pre-initialized output or explicit `-inf` store would violate the contract; the current host allocates NaN-filled Midx to detect incomplete writes.

**Possible future candidates (NOT implemented):** 
- Keep rectangular grid and use uniform CTA-level conditional to skip Q/K loads and dot, writing `-inf` to the corresponding valid Midx positions.
- Generate only potentially valid lower-triangular CTAs, with separate correct output initialization/ownership for future-only positions.

**Why deferred:** Changes would invalidate direct comparison of the currently measured BK64/128 baseline, and trade-offs include branch/store overhead, triangular scheduling/index mapping, and possible additional initialization launches. Complete S05 analysis with existing evidence before considering a separately authorized optimization experiment.

References: `docs/course_context/courses/phase3/C03/S05_PROFILER_FINDINGS.md`, `S05_TIMING_VALIDATION.md`, `S05_TIMING_ROUND2.md`.

## Next analysis

- Selection 4W vs 8W: distinguish CTA residency and theoretical/achieved occupancy from useful throughput; interpret grid waves, warp instructions, per-instruction stalls, and NCU duration without treating occupancy as a performance target.
- Then aggregate Index→Selection and Midx materialization cost, respecting Normal vs Graph measurement boundaries.
