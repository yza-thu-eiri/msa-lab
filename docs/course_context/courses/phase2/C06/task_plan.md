# P2-C06 Plan — 单层真实文本训练与诊断

## 2026-10-20 — 合并 AI Infra 重构需求（已批准，文档上库）

- [x] 读取附件、当前状态、learner profile、ownership 与既有 P2/P3 方案。
- [x] 读取 `origin/main` 的长期 roadmap；本地 `main` 尚无该文件，不切分支、不拉取覆盖。
- [x] 核实 MPK、Event Tensor、LithOS、lithos-metal 的定位及硬件边界。
- [x] 给出路线比较、P2–P4 章节处置、后续推理/双卡路线及文件迁移方案。
- [x] 保存设计提案并晋升为 `docs/learning/AI_INFRA_CURRICULUM.md`；未激活未来章节或启动训练。
- [x] 冻结 C06 可运行状态为 commit `be81a97`；compileall、41 focused tests 与 71 full tests 通过。
- [x] 提交课程/状态文档并推送 `learn/phase2`（`4e4858e`）。

learner 已确认跨层能力优先的渐进路线，授权课程与状态提交推送。
详细课程晋升到 `docs/learning/AI_INFRA_CURRICULUM.md`；C06 内保留设计来源入口。
共享双卡 A6000 登录与设备已验证，每次使用仍需占用/拓扑/环境 preflight。
四层/no-warmup 从 P2 硬门槛移至正式回访 R。

## Current checkpoint
```text
active: P2-C06
design: real-text C06 contract active; fairness invariants frozen 2026-10-16
implementation: C06-A/B1 frozen; first C06-B2 FULL-only characterization run safely stopped
evidence: B2/B2.5 characterization and optimization-path diagnostics frozen
next: legal non-local fault sensitivity, then C06-D single-layer switch preparation
```

## 2026-10-20 修订后的执行队列

课程合同见 `docs/learning/P2_TRAINING_TO_P3_PLAN.md`，新 C07 尚未激活。

- [ ] E1 提前：固定 checkpoint、合法 non-local fault，记录 support 变化、Coverage/NTP。
- [ ] D：step-20k 状态分叉设计、低频 FULL 诊断、TensorBoard、短 smoke。
- [ ] D：FULL/SPARSE 短配对续训，+100/+1k/+5k review；延长须有待回答问题。
- [ ] 核对 C06 证据和小型 Oracle correctness fixture，形成单层闭环，由 learner 确认关闭。
- [ ] 随后按新 C07 合同进入多层接口、两层四组合与 SS 短续训。

四层与完整 no-warmup 在 P3-C06 后检查成本，可承受即回访，否则 P4-C02 后执行。
以下历史过程保留溯源，旧 C07 四层硬 gate 由本次批准替代，当前行动以上述队列为准。

### Active B2.5 diagnostic slice — 2026-10-16

- [x] Replace ambiguous scalar names/layout with question-ordered TensorBoard monitoring.
- [x] Express Index LR as `main learning rate × index_lr_multiplier` and persist it in resume facts.
- [x] Add a frozen-Main / Index-only mode that loads the step-20k checkpoint while resetting only
      optimizer/trainer state for a new controlled diagnostic run.
- [x] Verify parameter immobility for Main, parameter movement for Index, and exact metric tags.
- [x] Run a short CUDA smoke, the `1×` full-data arm, and a `10×` fixed-batch overfit probe.
- [x] 将当前调查合并为一篇调试笔记，保留排查链、更正、证据索引与试用模板：
      `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`。
      观测保留，解释与下一实验安排可修订。
- [x] Confirm TensorBoard panels, observation windows, comparison rule and stopping rule with the
      learner; launch the formal matched fixed-batch `1×` LR control from a clean directory.
- [x] Observe and safely stop the formal `1×` at step 218,111; compare sustained windows against `10×`.
- [x] Audit source/5k/20k/50k/100k/final on the same fixed batch from `M_h` through logits,
      probabilities, row-wise KL and top-1 identity.
- [x] Learner approved plateau continuation at 0.1× and offline FP32 replay, retaining existing TB panels.
- [x] Observe LR-decay, batch8-only and random Index seed3101 probes; safely stop the latter two.
- [x] Launch the full original 32-sample pool with four rotating 8-sample optimizer updates.
- [x] Compare stable full-pool KL against the formal batch32 plateau using both optimizer steps and pool passes.
- [x] Review the evidence with the learner, then safely stop the rotating-microbatch run when agreed.

Diagnostic invariant: the loaded model tensors define the common starting checkpoint; all parameters
except `q_idx_proj` and `k_idx_proj` remain frozen. Main still performs a no-grad FULL forward to
produce the fixed teacher. The first arm is `1×`; later `3×/10×` arms must restart from the identical
step-20k model state rather than continue from one another.

Deferred focused studies after the matched LR controls: (1) Q/K bilinear-factorization remedies;
(2) MSA/GQA-specific Q/K gradient asymmetry. Do not conflate either hypothesis with observed fact.

Final B2.5 boundary: the rotating-microbatch run stopped safely at step 378,000. Its final 20k-step
full-pool KL mean/std was `0.2047953 / 0.0000340`, indistinguishable from formal batch32 `1×`
(`0.2047993` mean). This closes repeated LR/precision/init/microbatch optimization probes. It
strengthens a joint parameterization/target-family limitation hypothesis, but does not uniquely prove
that `index_dim=16` is the cause.

### Active B2 implementation slice — 2026-10-16

- [x] Add explicit `full_only` training policy without changing the default C05 scheduled boundary.
- [x] Evaluate held-out Routing-KL with valid-row-weighted aggregation.
- [x] Log Q/K Index gradient norms and parameter deltas plus explicit Main mode/run phase.
- [x] Verify all new JSONL/TensorBoard tags with a short layer-1 smoke.
- [x] Observe the active open-ended layer-1 run until learner-requested/manual safe stop.

Final run diagnostic: the point minimum of held-out LM loss is step 16,500 (`1.629519`), while an
11-point trailing mean reaches its minimum at step 18,900. The run was stopped safely at step 138,900,
where held-out LM loss was `1.765531` and held-out Routing-KL was `0.354593`. The requested failure
shape is now captured; `checkpoint_final.pt` exists and the training process has exited.

Frozen run intent: `msa_layer_id=1`, FULL-only, `steps=null`, human-observed loss curves, no automatic
early stopping. The first run characterizes failure; it is not yet a fixed-budget superiority claim.

## Execution loops (GPT designs, learner writes core code with local Codex support)

### Loop 1 — Baseline first, then attention replacement (two checkpoints)

**First checkpoint — complete/frozen:** Tiny Shakespeare adapter, deterministic held-out evaluation and
Dense TinyLM baseline. The open-ended Dense continuation stopped at step 320,716 and exposes a clear
validation optimum/overfit region; it is a learning-curve reference, not an automatically matched MSA
endpoint.

**Second checkpoint — complete/frozen:** B1 model integration and comparison fairness plumbing are
complete. B2 captured the real-text FULL + Routing-KL trajectory; B2.5 isolated and characterized the
Router fitting platform without resolving it to a unique architectural cause.

### Frozen comparison invariants

- Dense and replacement MSA arms start from the same seeded Dense anchor; all compatible Main/LM
  tensors must be exactly shared at initialization, with only Index parameters added independently.
- Candidate replacement layers receive the same deterministic Index initialization; FULL-mode initial
  logits must match the Dense arm before optimization.
- Direct comparisons use the same corpus/split, sampled-window provenance, batch/sequence shape,
  optimizer hyperparameters, compute budget and validation cadence except for the explicitly named
  treatment. If early stopping is used, the same predeclared rule applies to every arm.
- Main and Index parameters remain disjoint/exhaustive optimizer groups with separately visible learning
  rate, pre-clipping gradient norm and clipping threshold. C04 stopgrad ownership stays frozen.
- A randomly initialized replacement comparison and a trained Dense checkpoint -> MSA CPT comparison
  are different experiments; C06-B uses the former, optional C06-F owns the latter.
- CUDA bf16 equality means identical data provenance and controlled contracts, not bitwise-identical
  numeric trajectories; superiority claims would require repeated seeds beyond the minimum gate.

### Loop 1 tasks
- [x] A: Tiny Shakespeare char-level corpus, deterministic train/validation, next-token alignment.
- [x] A: Dense TinyLM train/validation curve and overfit boundary.
- [x] B1: selectable single MSA layer, shared Dense anchor, FULL parity, parameter ownership and
      Main/Index optimizer observability.
- [x] B2: freeze first layer/run budget, then run real-text FULL forward/backward with LM+KL and
      record train/validation/KL/Index-update trajectories.
- Return to GPT with test results / curves, not simply a code-complete claim.

### Loop 2 — Routing evidence + real transition
- [x] C: hand-checkable Router Coverage / Attention Mass Loss reference, sparse-active-only aggregation.
- [x] C: paired FULL/ROUTER-SPARSE evaluation on the same checkpoint/data: KL, mass loss,
      layer-output relative RMS and NTP validation-loss gap.
- [x] C: mass-Oracle selection audit and targeted replay; Fault remains E1 below.
- [ ] D: FULL warmup→SPARSE training, selected-support KL and low-frequency Full diagnostic.
- Return with loss/coverage trajectories to diagnose.

原 C design gate 已有 paired/Oracle 实测，单层解释收口。后续按顶部修订队列推进。
Do not start a `didx` expansion before determining whether the observed KL floor has a functional
coverage or LM-loss consequence.

C design progress:

- [x] Locate Coverage producers/consumers: layer-local Main q/k + dynamic `block_ids` -> scalar aux.
- [x] Freeze the eligible-row rule: reduce only `visible_block_count > top_k`.
- [x] Learner confirmed the four-level core readout: Routing-KL -> Attention Mass Loss -> layer-output
      relative RMS -> paired NTP validation-loss gap.
- [x] Move Oracle/Fault out of the first-pass dashboard; retain them as conditional attribution tools.
- [x] Freeze matched 20k/50k layer-0/layer-1 checkpoints and first-baseline-before-threshold rule.
- [x] Derive and verify a hand-computable causal-uniform Coverage/Mass-Loss fixture.
- [x] Implement and verify the transparent Coverage/Mass-Loss Reference.
- [x] Add an offline paired evaluator for FULL vs ROUTER-SPARSE, including layer-output RMS,
      overall NTP loss gap and sparse-active NTP loss gap.
- [x] Run the frozen checkpoint grid; preserve raw JSON/TensorBoard before interpretation.
- [x] Inspect the four-record raw table; learner chose fixed single-layer propagation analysis next.
- [x] Audit layer1 20k/50k from attention output through residual/LN2/FFN/block/final norm/logits/NTP.
- [x] Export all layer1-50k sparse-active positions as row-level mass/output/logit/NTP data, plus
      distribution summaries, outcome counts and Pearson/Spearman matrices.
- [x] Learner and Codex reviewed the aggregate token-level chain: internal perturbations survive to
      centered logits, while their rank relationship with target-token NTP consequence is weak.
- [x] Preserve the agreed interpretation, numeric evidence and boundaries as section 15 of the
      Router diagnostic investigation, with a source-generated propagation figure.
- [x] Build four predeclared token cohorts (large-internal/small-task, small-internal/large-task,
      correct-to-wrong, wrong-to-correct), preserving thresholds, membership and aggregate evidence.
- [x] Replay all 58 correctness/NTP-direction conflicts plus fixed median-gap C/D controls with decoded
      context, vocabulary competitors, probability-mass decomposition and target margins.
- [x] Compute the same-budget mass-Oracle selection upper bound over the complete held-out population;
      replay only the 16 odd-flip tokens whose Router support actually differs from Oracle.
- [x] Learner reviews the odd-flip/Oracle evidence and closes the fixed-layer explanation branch.
- [ ] Enter the C06-D design gate: freeze the switch point, control arm, monitoring cadence and
      stop/interpretation rules before launching FULL-warmup -> SPARSE training.

Mass-Oracle closure: Router non-local selection matches Oracle on `94.449%` of group rows, and mean
Coverage can rise only `0.004720` under the same budget. This is a Coverage upper bound, not an NTP
upper bound; targeted replay contains both improvements and degradations. Exhaustive label-leaking
NTP-Oracle is deferred because the learner chose to return to the course spine. Router fault remains
an explicit later C06-E1 control rather than another prerequisite token-analysis branch.

The former scope freeze is released: fixed layer1 propagation, token tails and mass-Oracle attribution
have been reviewed. Do not launch D automatically; first agree the single-variable switch experiment
and TensorBoard observation contract with the learner.

Active cohort contract, frozen before reading cohort results:

```text
A: centered-logit delta RMS >= population P90 and |token NTP gap| <= population P50
B: centered-logit delta RMS <= population P50 and |token NTP gap| >= population P90
C: FULL correct -> SPARSE wrong
D: FULL wrong -> SPARSE correct
```

A/B measure magnitude/consequence mismatch; C/D measure correctness transitions. Cohorts may overlap.
Persist thresholds, membership/provenance and group statistics so later examples are sampled from the
predeclared population rather than selected post hoc.

Vocabulary-margin replay contract, frozen before reading replay results:

```text
odd C: all FULL-correct -> SPARSE-wrong rows with token NTP gap < -1e-6 (expected 30)
odd D: all FULL-wrong -> SPARSE-correct rows with token NTP gap > +1e-6 (expected 28)
control C/D: 8 rows per cohort closest to that cohort's median signed NTP gap, source-row tie break
```

For every selected row, save decoded context, target, FULL/SPARSE top-5 vocabulary candidates,
target probability/rank, highest non-target probability, target margin, residual vocabulary mass,
entropy, and the already frozen sparse-support diagnostics. Do not sample examples after seeing their
text or logits.

Layer-position control inserted before C implementation:

- [x] Identify the evidence gap: layer 0/1 construction parity exists, but all real training used layer 1.
- [x] Verify a matched layer-0 FULL-only config differs only in `msa_layer_id` and `run_dir`.
- [x] Launch layer 0 from the same Dense anchor/data seed and compare against the existing layer-1
      `0..20k` curves in TensorBoard; LM overlap is a fairness invariant, Routing-KL/distribution is
      the treatment readout.
- [x] Amend and freeze the first C checkpoint set after the layer-position evidence is observed.

已使用的 C checkpoint set：matched layer-0/layer-1 steps 20k and 50k；结果已归档。

Preflight evidence: Index Q/K initialization and initial FULL logits are exact across candidates;
input/label SHA-256 are `9ff67fd5...9043a` / `482aa4af...dffb6`. A 10-step CUDA bf16 smoke exited 0.
At step 900, layer0/layer1 held-out LM was `2.27194 / 2.26228`, while held-out Routing-KL was
`0.23825 / 0.05623`. Treat this as an early signal and continue observation rather than declaring a
layer-position conclusion.

### Loop 3 — Controls + promotion/transfer
- [ ] E1: one valid Router fault evaluation（提前至当前执行队列）。
- E2 no-warmup：迁移到高效 backend 后回访 R 的共同 anchor 策略对照。
- F 多层：两层交互归新 C07；四层传播/训练归回访 R，不再仅做 smoke。
- CPT：研究储备，非 Gate 前置项。
- C06 关闭后仍需 C07 evidence 才评估 Gate P2。

## Hard boundaries
- Do not build a synthetic K/V dataset unless actual results need a controlled stress probe.
- Do not assume Dense+MSA is mandatory or require two Transformer layers for first smoke.
- Preserve C01–C05 semantics; no kernel/performance claims.
- Keep one coherent implementation loop between GPT reviews; learner implements core math/code.
- Main project roadmap lives on `main`; live chapter state lives in `CURRENT_STATE.md`.

## Errors encountered

| Date | Error | Resolution |
|---|---|---|
| 2026-10-16 | One `apply_patch` attempted delete+add operations for the same handoff path and was rejected before writing. | Split the documentation update into ordinary per-file patches; no project content was lost. |
| 2026-10-16 | TensorBoard could not bind to port 6006 because an existing process owned it. | Left training untouched and launched the C06-B2 dashboard on port 6007. |
| 2026-10-16 | TensorBoard initially bound only to execution-local `127.0.0.1`, so Desktop visibility was not established by the internal HTTP check. | Restarted only TensorBoard on `0.0.0.0:6007`; training remained untouched. Browser auto-reload still requires enabling `Reload data` in TensorBoard settings. |
| 2026-10-19 | The first token-audit launch imported a helper through `scripts.*`; direct file execution does not expose `scripts` as a package. It exited before model computation or artifact creation. | Kept the helper local to the audit script, then reran successfully without changing metric semantics. |
| 2026-10-19 | The first report-figure command used `.venv`, where `matplotlib` is not installed. It failed before creating an image. | Did not alter the training environment; regenerated the same figure as a PNG with the already-installed Pillow/numpy stack. |
| 2026-10-19 | A single `apply_patch` tried to delete and re-add the plotting script at the same path, so patch validation rejected it before writing. | Applied the delete and add as two explicit patches; the final file was then compiled and executed. |
| 2026-10-19 | Cohort categorical enrichment parsed CSV `top1_changed` values as integers, but the source stores `True/False` strings. Generation stopped before the new summary/table write. | Parse the field explicitly as a boolean string and regenerate all cohort artifacts from the unchanged source CSV. |
| 2026-10-19 | Odd-flip replay required every correctness flip to cross a strictly signed target margin. Target-probability direction passed, but strict margin checks failed before artifacts were written. | Treat exact zero margins as a separate bf16/top-1 tie boundary, require the correct non-strict direction, and report strict-crossing plus zero-margin counts explicitly. |
| 2026-10-19 | A combined documentation patch used an inexact line-break anchor at the end of section 16 and was rejected before writing. | Read the exact section boundary and apply the report, appendix and planning updates as smaller patches. |
