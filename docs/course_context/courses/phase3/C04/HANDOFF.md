# P3-C04 · Sparse Main Forward — Chapter Gate Review / Handoff

2026-11-18. **Gate: PASS; 2026-11-18 learner explicitly accepted the review and requested closure.** This is the stable C04 closure and C05 handoff, not an activation of C05. Dynamic authority: [CURRENT_STATE](../../../CURRENT_STATE.md). No new GPU experiment, Kernel/Oracle changes, or official implementation review in the closure round.

## 1. Actual deliverable and scope

- Learner-owned [Sparse Main Forward](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) uses one CTA for (b,q,hkv). Q group G rows share canonical selected block IDs and K/V; per-head score, state, O/LSE remain independent. Grid B*N*Hkv. Loop valid_count, expand block→token, mask causal/tail/padding, QK→online max/sum/acc→PV→O/LSE; unique stores.
- Current tested path is contiguous FP16 Q/K/V, FP32 online states, FP16 P input to PV, FP16 O/FP32 LSE. Nominal config M16/N16/D64, 4 warps. Mathematical block size and physical N tile happen to coincide; current implementation is not arbitrary stride/dtype/shape generality.
- Static GQA head mapping differs from dynamic per-(b,q,hkv) support; local guaranteed upstream. No full token-score materialization in Main. Separate Index and Selection still have costs.
- C04 covers forward with both fixed and actual dynamic routing. Not backward, autograd, optimized KV-outer, model integration or production-quality performance.

## 2. Original six-item Gate audit

| TASK gate | Evidence | Review decision |
|---|---|---|
| Semantic correctness | S03 n34/n256 independent Oracle parity; S04 dynamic E/full-support F; all exit0, O/LSE mismatch0 at fixed tolerance | Satisfied at tested scope |
| Selected-only dataflow | Source gather+valid_count loop, masks; no full N×N score; separate useful vs tile FLOPs | Satisfied |
| Ownership | Learner design/implementation and 11-18 restatement: fixed head mapping vs dynamic route; unique O/LSE owner, state, masks | Satisfied |
| Integration | Actual C03→C04 B2/N34 E, full causal support F independent of selection; raw directories checked | Satisfied (forward only) |
| Performance evidence | Six N/Ksel cases × five independent objects, raw samples and warmup/Graph protocol, theoretical ledger, representative NCU+IR+SASS | Satisfied for exploratory baseline and mechanism investigation |
| Learning evidence | Learner-owned implementation, learner-led cp.async count/producer inference, counter-scope review and KV-outer cost reasoning; 7 technical review stages completed | Satisfied; learner confirmed closure 2026-11-18 |

S03 raw runs: [n34](../../../../../runs/p3_c04_sparse_main_learner/20261112_223457_IImccs), [n256](../../../../../runs/p3_c04_sparse_main_learner/20261112_223640_nPTz5c); S04: [E](../../../../../runs/p3_c04_sparse_main_learner/s04_20261113_160517_real_c03_to_c04_1JhA15), [F](../../../../../runs/p3_c04_sparse_main_learner/s04_20261113_160628_full_support_to_dense_JjRgLz). O max absolute errors about 3.25e-4/3.32e-4/4.88e-4/4.56e-4; LSE about 4.77e-7/4.77e-7/4.77e-7/2.38e-7. Tolerance 2e-2, not bitwise parity or proof of optimal tolerance. Full-support test checks Main, not selection correctness.

## 3. Performance evidence and learner explanation

- [Six-case review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md), [theory ledger](S05_THEORETICAL_WORK_AND_HEADROOM.md), [isolated protocol](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md). N8192/K8: Main1.839ms, Index1.345ms, Select0.551ms, Joint3.835ms, Dense5.464ms. Joint measured independently, not sum of independent medians. Main useful8.028GF, nominal Tile17.062GF, Index nominal17.180GF, Dense useful274.911GF. 8.03x equal-Dot-throughput reference not a predicted speedup; actual Joint1.425x. N8192/K32 Joint10.078ms vs Dense5.480ms. Dense timing O-only vs sparse O/LSE, synthetic inputs, not a production claim.
- [NCU/IR evidence](../../../../../runs/p3_c04_s05_performance/b2_evidence/b2-20261114T074403.507970Z-ncu-n8192-k8-main-default-90709b8d/ncu), [SourceCounters](../../../../../runs/p3_c04_s05_performance/b2_evidence/manual_sync_source_20261115T121700Z). 64 registers/thread, dynamic shared10752B, 4W, 8 resident CTAs/SM; No Eligible42.32%, DRAM19.83%, LSU79.06%, HMMA10.08% different normalization. Occupancy does not equal utilization.
- L=260352 loop iterations, cp.async 2607104, LDSM8331264 (half Q), BAR9765888 warp instructions. Nine inner barriers: K/V ready, max/sum partial+final shared reduction, scratch reuse, P layout, V buffer reuse. Counts close with compiled control flow; cannot infer time from counts. Successful PC Sampling all121074 / NI45621. Barrier/MIO/short scoreboard concentrated on actual reduction, layout, operand prep and dependency PCs. Source wavefront actual=ideal weakens excess bank-conflict hypothesis. H1 frequent collaboration and H2 arrival skew/producer delay not independently causally isolated; no absolute bottleneck or speedup promise.
- [Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md), [S03 errors](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md), [performance learning record](../../../../learning/phase3/C04_S05_MAIN_PERFORMANCE_INVESTIGATION.md). Review covered ownership/dataflow/implementation, benchmark, GPU execution, instruction attribution, independent architecture exploration. Preserve original failed and successful evidence; old performance investigation notes retain the historical capture-failure snapshot, now superseded by successful SourceCounters.

**2026-11-20 evidence index (R4 historical recheck)**：固定正式 ref 中六配置 Joint/Dense 共 12 份 `raw_samples.json`、每对象60样本（720），此前 R4 重算中位数与原六组审查一致。路径共用 [isolated runs](https://github.com/yza-thu-eiri/msa-lab/tree/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/p3_c04_s05_performance) 的以下目录（各 `results/{joint,dense}/raw_samples.json`）：1024/K8 `stage_a_20261113_222720_isolated_EOSO5r`、4096/K8 `stage_a_20261113_220228_isolated_9yzrZM`、8192/K8 `stage_a_20261113_231843_isolated_zsMGin`、1024/K32 `stage_a_20261113_225207_isolated_VxSQhB`、4096/K32 `stage_a_20261113_230137_isolated_hTyJQb`、8192/K32 `stage_a_20261113_233716_isolated_2PWfcN`。N4096/K8 的约1.7%差异不作稳健优势；hot same-address Graph replay 非 cold/request/train；未重算三个 component 样本或复验全部 IR/NCU，未锁定频率。原 [actual six-case review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md) 与 ledger 继续保存全表。

历史失败与个人复习边界（供当下状态摘要引用）：[C04 progress/findings](progress.md) 保存 S01–S05 过程；N1024 首次 native exit139 未知根因（[exit status](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/p3_c04_s05_performance/stage_a_20261113_191907_n1024_preflight_VdeuTb/exit_code.txt)），第二次 preflight exit0 不证明稳定性或性能。S04 E/F（见上文 §2 链接）在 2026-11-13 当时曾为未推送本地记录，现两组目录已跟踪于 30a03c7 正式树；R4 实读其 stdout_stderr.log，其余命令、环境、状态及 source_snapshot 等为 tree-only 证据，未逐文件复验内容及成员哈希。[11-13 R1/R3/R4 复习原证据](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md#L285-L310)：R1 语义正确（物理 Tile 术语经说明）；R3 首答两处错误，learner 自报看错并要求放行，未独立复验；R4 次日无提示正确。三者都不是跨周稳定保持。历史 pending 与运行命令不是当前执行指令。

## 4. Deferred items by actual consumer (not new gates)

| Consumer | Deferred learning / research |
|---|---|
| P3-C05 | Kernel Design & Physical Optimization, including GQA reuse comparison; ordinary Triton physical reuse, Tile/num_warps, layout/convert_layout, stages, register/shared and controlled small patches; use current compiled evidence rather than relearn from zero. Candidate register Q retention, M-axis warp organization, scratch/PV layout only when needed; avoid all-at-once tuning |
| P3-C06 | Forward integration and hybrid autograd/gradient path, training closure per original task |
| P5-C01 (old P4-C01) | Reverse metadata / worklist and deterministic edge ownership; revisit KV-outer and causal exposure route diagnostics only if useful |
| P5-C02 (old P4-C02) | Sparse backward dQ/dK/dV ownership, recomputation/accumulation, implications of forward partitions |
| Later research after core knowledge | R02a pair packing, R02b local+combine, R05a heterogeneous worklist, R05b normalized routing; full IO/metadata/compute/precision/cache ledger, trained routing, end-to-end including backward, novelty check only after learner freezes own design |

Research ideas and bounded CPU routing results in [research candidates](../../../../learning/MSA_RESEARCH_CANDIDATES.md). No implementation or measured speedup for KV-outer/pairs/fusion; no official code comparison authorized yet.

## 5. Scope retrospective and next action

S01–S04 completed in first three days (11-11 to 11-13); S05 expanded into instruction diagnostics, execution mechanisms, and research design. Calendar dates not measured learning hours. Actual learning value high, but scope discipline failed to stop at adequate evidence. [Coaching protocol](../../../../learning/COACHING_PROTOCOL.md) updated to one problem at a time, milestone closure, deferred issues assigned to future consumers, explicit learner permission before non-blocking extensions.

Learner confirmed the evidence/knowledge boundary and requested closing C04 on 2026-11-18. No additional GPU run or optimization is required. C04 planning workspace and verified baseline are frozen as evidence; C05 was the next chapter to prepare, not active at the 2026-11-18 closure; current state is governed only by CURRENT_STATE. Personal capability and behavior observations are recorded in [Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md#c04-个人能力与学习行为复盘2026-11-18learner-确认收口) and [Learner Curriculum Profile](../../../LEARNER_CURRICULUM_PROFILE.md). Do not execute stale Stage B collection plans or reopen C04 to fix unrelated research issues.

2026-11-18 curriculum routing annotation: the historical evidence and Gate verdict above are unchanged. New P4 is Inference & State Management; former P4-C01/C02 consumers are now P5-C01/C02. The authoritative sequence and mapping are in [AI Infra curriculum](../../../../learning/AI_INFRA_CURRICULUM.md). No C05 activation or optimization evidence is implied.
