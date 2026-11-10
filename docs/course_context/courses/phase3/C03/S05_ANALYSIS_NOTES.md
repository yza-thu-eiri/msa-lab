# P3-C03 S05 learner analysis notes (analysis in progress)

Status: **C03 Gate PASS (2026-11-10); exploratory analysis closed; optimization ideas deferred**.
This file preserves the original learner-led investigation and candidate optimizations. Actual Gate closure and C04 handoff are recorded in [HANDOFF](HANDOFF.md). This file does not authorize new code/profiling work.

## A01 · Index causal future-only tile pruning (deferred)

**Verified current implementation:** `runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py` uses a rectangular CTA grid `(ceil(N/BLOCK_M), ceil(N/BLOCK_K), B*Hkv)`. Every CTA loads Q/K and executes `tl.dot`, then applies elementwise `query_offsets >= key_offsets` masking and reduces to `Midx`. It does **not** have a tile-level early skip for wholly future-only query/key tiles. Source examined on Round 2 experiment branch.

**Concrete case:** Main N=1024, BLOCK_M=16, BLOCK_K=128, B=1, Hkv=4. Grid is `(64,8,4)` = 2,048 CTAs. A query tile `i` and key tile `j` are wholly future-only if `j * BLOCK_K > min((i+1)*BLOCK_M,N)-1`. There are 896 such CTAs (43.75%) and 1,152 CTAs with at least one causally valid score. These are **CTA counts**, not a measured speedup or actual DRAM traffic count.

**Correctness caveat:** Frozen P2 Index Reference requires future-only Midx entries to be `-inf`. A simple early return without a pre-initialized output or explicit `-inf` store would violate the contract; the current host allocates NaN-filled Midx to detect incomplete writes.

**Possible future candidates (NOT implemented):** 
- Keep rectangular grid and use uniform CTA-level conditional to skip Q/K loads and dot, writing `-inf` to the corresponding valid Midx positions.
- Generate only potentially valid lower-triangular CTAs, with separate correct output initialization/ownership for future-only positions.

**Why deferred:** Changes would invalidate direct comparison of the currently measured BK64/128 baseline, and trade-offs include branch/store overhead, triangular scheduling/index mapping, and possible additional initialization launches. Complete S05 analysis with existing evidence before considering a separately authorized optimization experiment.

References: `docs/course_context/courses/phase3/C03/S05_PROFILER_FINDINGS.md`, `S05_TIMING_VALIDATION.md`, `S05_TIMING_ROUND2.md`.

## Historical next-analysis plan (completed)

The original plan was to review Selection 4W/8W and Index→Selection/Midx costs. Both were examined; the investigation is now closed for C03. See A02 below, [Profiler Findings](S05_PROFILER_FINDINGS.md), [Cost Ledger](S05_COST_LEDGER.md) and [HANDOFF](HANDOFF.md). The historical text is retained only to preserve investigation chronology.

## A02 · Selection 4W/8W: learner-led investigation, AI-assisted raw-metric cross-check

**Learner-proposed mechanism:** With the Selection mathematics and Grid unchanged, doubling warps per CTA might alter row-wise reduction layout, introducing cross-warp collaboration via shared memory / barriers. Learner independently inspected `Instruction Statistics`, `Warp State (All Cycles)`, `Memory Workload Analysis`, and `Launch Statistics`; opted to delegate detailed PTX/opcode-level counting to AI.

**AI-assisted audit of already tracked raw evidence (no new run):**

- `runs/p3_c03_s05_performance/ncu_20261110_115241_9mdSIj/selection_w{4,8}/command.txt`: identical NCU section set and target, with `--selection-warps 4` vs `8` as intended control.
- `.../selection_w{4,8}/raw_metrics.csv`: `launch__barrier_count` = **0 vs 1**. This is a profiler-reported launch barrier resource/count metric; do **not** interpret as precisely one executed barrier event for the entire launch.
- `.../selection_w{4,8}/details.txt`: Dynamic Shared Memory per CTA = **0 vs 512 bytes**; Stall Short Scoreboard **1.10 vs 2.44**, Stall Barrier **0 vs 0.28**, Stall MIO Throttle **0.11 vs 0.51** (NCU warp-state metrics, not total kernel cycles).
- Same NCU details: warp-level Instructions Executed **285,696 vs 563,712**; Grid **256 vs 256**, Threads/CTA **128 vs 256**. Mean executed Warp-level instructions per logical warp **279 vs 275.25**; the ~2x instruction count alone cannot be called ~2x mathematical work.
- NCU Replay Duration **8.51 us vs 11.36 us** (4W faster within profiler). Previous normal Event distributions largely overlap, so do not claim a stable normal-call speedup from these NCU durations.
- `runs/p3_c03_selection_learner/selection_experiment.py`: regular selection performs `k_sel` rounds of row-wise `tl.argmax(..., axis=1)` and a `tl.sort(..., dim=1)`. Either may involve layout-specific collaboration; code alone does not identify exact lowered shared-memory instructions.

**Evidence ranking:** We can confirm 8W changes compilation resource requirements (512 B of dynamic shared memory and nonzero barrier metric) and increases certain measured stalls; this **supports** the learner's cross-warp-cooperation hypothesis. We **cannot yet prove** that the extra instructions/stalls are sourced specifically from `tl.argmax` rather than `tl.sort` or other compiler-generated code, nor quantify individual `LDS/STS/BAR` operations or their contribution to time. No separately exported 4W/8W PTX or readable SASS listing was located in the inspected run directories; the exported `sass__inst_executed_per_opcode` summary did not provide mnemonic-labeled per-opcode values. PTX is an intermediate, not exact executed SASS; exact opcode accounting would require an explicit disassembly/source-correlation step, not assumption.

**Pedagogical division:** learner correctly selected PTX as the discriminator, then delegated repetitive instruction extraction/comparison to AI. Preserve learner ownership of the research question and interpretation, rather than insisting on manual opcode counting. **No additional experiments, source edits, or Gate change authorized.**
