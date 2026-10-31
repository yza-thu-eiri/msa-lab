# W01 Phase 1 Learning Event Ledger — recovered sessions

Reports paraphrase private dialogue; locators identify the underlying session ordinal.

| Event | Session locator | Directly observed learner contribution | Codex/tool boundary | Confidence |
|---|---|---|---|---|
| C01 support | 2026-07-30, user ordinals 3–14 | learner identifies the checked-in support implementation as the first version, fixes issues, asks about alternative tensor logic, and explains why preserving dimensions is preferable | Codex reviews/runs narrow validation and explains the MiniMax comparison | SESSION_VERBATIM + tool output, high |
| C02 grouped GQA A–E | 2026-08-01, user ordinals 4–30 | learner derives `Hq -> Hkv×G`, writes score/mask/softmax/LSE/PV/flatten steps and explains in-place/autograd and axis choices | learner explicitly authorizes named local Codex edits at ordinals 8/14/21; Codex-labelled hunks remain Codex work | SESSION_VERBATIM + GIT_DIFF, high |
| C02 later restore boundary | Git 3c73b0f → 608464a | session proves some C02 edits were authorized, so the broad restore cannot be summarized as “no authorization ever existed” | Git still proves the later broad patch was fully restored; exact over-scope boundary must be judged hunk-by-hunk | mixed, medium/high |
| C03 selected-token Reference | 2026-08-02 10:51, user ordinals 3–33 | learner distinguishes C02/C03, writes validation/support/gather/score/output stages, corrects query write-back, and requests closure review | learner authorizes Codex closure refinements at ordinal 33; labelled refinements remain Codex | SESSION_VERBATIM + GIT_DIFF, high |
| C04 manual backward | 2026-08-02 19:49 and 2026-08-26, user ordinals 4–11 and continuation | learner asks to rebuild the BP algorithm-to-code map, writes grouped reconstruction/gradient storage, and resumes the fixed-selection backward | public-contract boilerplate is explicitly delegated to Codex; later exact hunk attribution remains mixed | SESSION_VERBATIM + GIT_DIFF, high for interaction |
| C05 benchmark/profiler | 2026-08-28, user ordinals 8/94/125/710/1448/1742/1921/1938/2037/2576/2838/2882 | learner sets learner-owned benchmark boundaries, writes/runs the benchmark, requests richer profiler capture, questions CPU/GPU step boundaries and operator lookup, and records a top-down analysis attempt | Codex provides scaffold, review and profiler navigation; retained traces independently hash/parse | SESSION_VERBATIM + ACTUAL_FILE_HASHED, high |
| Phase-1 retrospective | 2026-08-30 plus tracked retrospective | user explicitly requests extracting learning friction and durable concepts without rerunning experiments | later assessment remains retrospective even though its source dialogue is now readable | SESSION_VERBATIM + RETROSPECTIVE |

## Classification result

- **Learner first implementation:** directly supported for substantial C01, C02 A–E, C03 B–E and benchmark/profiler work.
- **Prompted correction:** directly visible for GQA group indexing, `torch.where/gather`, query write-back, output/LSE axes and profiler interpretation.
- **Codex implementation:** explicit authorized local edits, C03 labelled closure refinements and mechanical/test scaffolding remain Codex-authored.
- **Still unknown:** exact person-level authorship of unlabelled hunks not connected to a recovered patch/tool event.

Passing gates and articulate in-session explanations prove contemporaneous behavior, not durable unaided retention.
