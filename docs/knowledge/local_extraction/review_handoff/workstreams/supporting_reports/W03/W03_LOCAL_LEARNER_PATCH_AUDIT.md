# W03 Local Learner/Patch Audit — recovered dialogue

## C04 routing KL

Recovered user dialogue directly supports the following split:

- The learner chooses routing placement inside the attention module and works through padded selected-token IDs, K/Index gather, logits and axis alignment.
- The learner repeatedly writes and revises A–E, including the Main and Index selected-support paths.
- At 2026-09-14T22:49 user ordinal 1403, the learner explicitly asks Codex to implement the whole F region after discussing `sum(P log P) - sum(P log Q)` and numerical stability.
- Codex therefore owns the stable KL/reduction implementation in F under explicit authorization; it must not be credited as learner-authored.
- The final learner/Codex closeout and real test commands are visible in the same session.

This upgrades the A–E/F split from `DOCUMENT_REPORTED` to `SESSION_VERBATIM + GIT_DIFF`.

## C05 mode, switch and exact resume

- The session opens with the already-confirmed design that `(global_step, warmup_steps)` is the only mode authority.
- The learner asks to design the policy/orchestration boundary, writes the small mode function, and explains why FULL still needs full causal Index/Main logits for KL.
- The learner identifies the correct branch cut after Q/K/V and Index projections and describes the FULL/SPARSE data flows at ordinals 458/493/783.
- At ordinal 720 the learner explicitly delegates the control-flow implementation to Codex while asking that key conceptual issues remain for review.
- Codex patch calls implement/refactor the shared FULL/SPARSE tail and later create substantial integration/exact-resume test scaffolding. Those test files are not learner-authored merely because they land in the same commit.
- Learner messages at 1083–1133 explain safe-point state/RNG reasoning and why mode should be derived rather than stored.

## Person-level classification

| Surface | Classification |
|---|---|
| C04 A–E Tensor path | learner-led, directly observed session + Git |
| C04 F stable KL/reduction | Codex implementation after explicit authorization |
| C04 final source | mixed authorship |
| C05 pure mode authority | learner implementation, directly observed |
| C05 FULL/SPARSE architecture | jointly reasoned; learner supplies key data-flow constraints |
| C05 control-flow refactor | Codex implementation after explicit authorization |
| C05 integration/exact-resume tests | predominantly Codex patch/tool work in recovered session |

Git author metadata was not used as person-level proof.
