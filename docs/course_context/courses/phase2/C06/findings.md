# P2-C06 Findings

## 2026-10-20 — 课程取向已确认

用户审阅取向/得失后确认“跨层系统能力优先”，并授权课程与当前状态提交推送。
正式 owner 为 `docs/learning/AI_INFRA_CURRICULUM.md`，P2 合同同步收紧至最小两层；
四层/no-warmup 为 P3-C06 或 P4-C02 后正式回访，不无声取消。
新增 P4 task/runtime 和 P5 推理/双卡路线不提前解锁实现。
下文“待审议”和“四层 C07”的叙述保留为设计历史，已被本决定替代。

## 2026-10-20 — 合并 AI Infra 任务书的设计提案

- 设计提案已晋升为 `docs/learning/AI_INFRA_CURRICULUM.md`；附件“C06 尚无实测”已过时，
  以现有实验为准。新目标是 MSA 作为载体，覆盖 kernel、compiler/runtime、推理和双卡。
- 建议 P2 保留单层真实切换和两层交互，将四层完整策略研究移至高效 backend 后回访。
  这是待审议调整，尚未替代此前 C07 合同。
- MPK 官方论文评估 A100/H100/B200，不能直接承诺 A6000 artifact 可复现；
  LithOS 是资源共享/隔离问题，lithos-metal 是 Apple Metal 推理项目，不能混称。
- 共享双卡 A6000 登录与设备后来已验证；先独立实验，后通信/DP/TP，拓扑/桥和项目环境仍须逐次核验。
- 本地 main 无长期 roadmap；只读 origin/main 的现有版本成功，未切分支或 fetch。

## 2026-10-20 — 后续课程修订依据

- 当前主要机制证据来自两层模型的最后一个 MSA block，无法代表“前层稀疏改变后层
  Q/K/V 与 Router 输入”的交互。增加两层共同稀疏是机制验证，四层是计划内深度验证。
- learner 要求将新理解纳入正式课程。C06 收口单层 fault/切换；新 C07 承担两层四组合、
  四层传播与受控续训、no-warmup。详细合同统一在 `docs/learning/P2_TRAINING_TO_P3_PLAN.md`。
- 深度、上下文长度与任务对 routing 的敏感性是不同维度；增加层数不能保证出现长程能力。
  fault 提前用于衡量敏感性，不能把弱信号直接解释为深度不足。
- 多层必须区分同输入的层内误差与全路径累计误差；同权重 FULL/SPARSE gap 缩小不等于
  相对独立 FULL control 的实际任务质量改善。selected/full-support KL 使用不同名称。
- 课程仍未结束，新 C07 尚未激活。本节为设计决定，不是多层实验结果。

## 2026-10-12 — C06-A real-text data facts

- Tiny Shakespeare raw source is cached locally at `data/tiny_shakespeare/input.txt`; the cache is
  ignored by the root-anchored `/data/` rule, while `src/msa_lab/data/` remains trackable.
- Pinned provenance: raw byte SHA-256
  `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- Observed corpus shape: 1,115,394 UTF-8 bytes/characters and 65 unique characters.
- `CharTokenizer` builds its canonical vocabulary with `tuple(sorted(set(text)))`, then encodes to
  a CPU one-dimensional `torch.long` token stream. Its decode round-trip was checked on text
  containing a newline.
- Existing `TinyCausalLM` already accepts `[B,T]` input IDs and same-shaped shifted labels. The
  existing engine/eval are specifically bound to the increment synthetic producer. C06-A needs
  minimal real-text producers without changing model semantics.

## Resolved C06-A interface decision

- Keep the old synthetic trainer smoke path intact while adding a narrow real-text training path.
  The real-text validation contract is a deterministic, full non-overlapping held-out scan with
  token-weighted loss, rather than the existing randomly sampled fixed-batch increment evaluation.

## 2026-10-13 — Dense baseline reproducibility boundary

- `corpus_path is None` preserves the increment smoke path. With a corpus path, engine builds the
  pinned text/tokenizer/token IDs once, samples only `train_ids`, and scans only `valid_ids`.
- The held-out scan evaluates `floor((L_valid - 1) / seq_len) * seq_len` labels. For this corpus and
  `seq_len=128`, that is 111,488 labels; the remaining 51 possible end labels are not padded or
  scored.
- Two same-seed CUDA bf16 runs saved identical `data_generator_state` and trainer state, so their
  train-window provenance is identical. Their numeric trajectories and final model tensors were not
  bitwise identical (first logged loss difference at step 100; first tensor difference
  `token_embedding.weight`, max abs 0.00875788927). This is CUDA execution nondeterminism evidence,
  not evidence of a data-stream mismatch. C06-A currently claims deterministic data provenance,
  not bitwise-identical GPU execution.

## 2026-10-16 — Frozen Dense curve and C06-B fairness boundary

- The open-ended Dense continuation stopped safely at global step 320,716 with 1,313,652,736 total
  training tokens recorded in trainer state. No training process remained active during the audit.
- Across 3,157 logged validation points, the lowest observed validation loss was `1.6305214433527704`
  at step 27,200. At step 320,700, train loss was `1.0590656995773315` while validation loss had
  risen to `1.9581952809466285`. This is an observed overfit region, not a reason to select different
  post-hoc horizons for Dense and MSA.
- `build_model_from_dense_anchor` gives Dense and one-layer MSA arms the same compatible Main/LM
  tensors. Index projections use a separate deterministic generator, so changing the candidate
  replacement layer does not silently change either the Dense anchor or Index initialization.
- FULL-mode logits match Dense before optimization. Main and Index parameters are checked as disjoint
  and exhaustive, then placed in separately named AdamW groups with independently observable learning
  rates, gradient norms and clipping thresholds.
- The current integration test proves one-step FULL + Routing-KL optimizer plumbing. It does not prove
  Tiny Shakespeare MSA learnability, nonlocal Router quality, Coverage/Oracle correctness or a stable
  FULL->SPARSE transition.
- On 2026-10-15 the focused C06 selection (`test_msa_tiny_lm_training.py`,
  `test_tiny_shakespeare_data.py`, `test_config.py`) passed 18 tests, and the complete repository suite
  passed all 56 collected tests.

## 2026-10-16 — B2 monitoring design

- User selected layer 1 and an open-ended FULL-only run. `steps=null` remains caller-controlled; there
  is no automatic deterioration threshold or fixed terminal step.
- Held-out Routing-KL means validation-text divergence between the Index Router and Full Main teacher.
  It is a Router generalization loss, not a direct FULL-vs-SPARSE output loss.
- Validation KL must aggregate batch scalars by the number of valid `[batch, query, hkv]` routing rows;
  a plain mean of batch means would overweight the final smaller validation batch.
- B2 needs explicit execution evidence (`full_only` policy, logged Main mode/run phase), training and
  held-out KL, and minimal Q/K Index gradient/parameter-delta sanity. Coverage remains C06-C work.

## 2026-10-16 — B2 monitoring implementation and live-run start

- `main_mode_policy=full_only` is explicit and exact-resume checked. The default `scheduled` policy
  still delegates to the frozen C05 `global_step < warmup_steps` boundary.
- Held-out Routing-KL is evaluated under `no_grad` and aggregated by actual `[b,query,hkv]` row count;
  Q/K Index gradient norms and parameter deltas are logged independently.
- Focused tests passed 40 cases; the complete repository suite passed 64 cases. A 10-step CUDA bf16
  layer-1 smoke exited 0 and TensorBoard successfully exposed every new scalar tag.
- The open-ended run uses layer 1, FULL-only, seed 2026, batch 32, sequence length 128, Main/Index LR
  `1e-3`, KL weight 1.0, eval/log every 100 steps and checkpoint every 10,000 steps.
- Live early snapshot, not a conclusion: validation LM loss moved from `2.839251` at step 100 to
  `1.810844` at step 4,300, while held-out Routing-KL moved from `0.001691` to `0.134237`. All logged
  mode values remained FULL. This establishes that the new diagnostic can expose Router-teacher
  tracking behavior independently of LM improvement.

## 2026-10-16 — B2 live divergence diagnosis at step 88,600

- The lowest single-point held-out LM loss observed through step 88,600 is `1.6295187625` at step
  16,500. An 11-point trailing mean reaches its minimum at step 18,900 (`1.6408835`), so the
  pre-20k reversal is not only a single noisy point. At step 88,600, held-out LM loss is `1.7200129`
  while the current train minibatch LM loss is `1.2188275`: the run is in an LM overfit region.
- Held-out Routing-KL rose from `0.1996662` at step 10,000 to `0.3315324` at step 88,600. This is
  not the classic Index-overfit pattern: train Routing-KL and held-out Routing-KL move together
  (near step 70k, approximately `0.309` and `0.316`), with no train-down/validation-up split.
- Index optimization is live rather than frozen. Near step 88,600, Q/K Index gradient norms remain
  nonzero (`0.0271` / `0.0298`), and cumulative Q/K parameter deltas continue to grow
  (`12.6678` / `8.6277`). This rules out a dead gradient or accidentally excluded optimizer group
  as the direct explanation.
- A full held-out probability reconstruction from the saved 10k/20k/40k/70k checkpoints reproduces
  logged KL. Main teacher entropy falls `1.6856 -> 1.5888` and teacher top-1 mass rises
  `0.4477 -> 0.4633`; Index student entropy rises `1.8847 -> 1.9000` and student top-1 mass falls
  `0.4210 -> 0.4117`. The verified mechanism is therefore growing teacher/student distribution
  mismatch: Main becomes sharper while Index stays flatter.
- The current evidence does not yet separate three plausible causes: non-stationary teacher/input
  tracking lag, insufficient 16-d bilinear Index capacity for a mean-of-GQA-softmax teacher, or
  optimizer/hyperparameter mismatch. A frozen-Main Index-only fit would distinguish tracking from
  capacity/optimization; Coverage and paired FULL/SPARSE evaluation are still required before
  claiming that the observed KL causes a sparse LM loss failure.

## 2026-10-16 — B2 characterization run stopped safely

- Learner requested a pause after the run exposed the intended failure regime. A single graceful
  interrupt completed the current step, saved `checkpoint_final.pt`, and exited at step 138,900 with
  568,934,400 training tokens. No training process remains.
- Final logged train/held-out LM losses are `1.113983 / 1.765531`, versus the held-out point minimum
  `1.629519` at step 16,500. Final train/held-out Routing-KL values are `0.343362 / 0.354593`.
- Final Q/K Index gradient norms remain nonzero (`0.021779 / 0.025523`) and cumulative parameter
  deltas are `14.963899 / 10.147411`. The run therefore supports a Main/Index timescale mismatch
  hypothesis, but does not prove that a larger Index learning rate alone will fix it.
- The narrow next diagnostic is a frozen-Main, Index-only fit from a saved near-optimum checkpoint
  (step 20,000 is the nearest available checkpoint). Comparing Index learning rates there can
  separate moving-target lag from capacity/optimizer limitations before changing joint training.

## 2026-10-16 — B2.5 frozen-Main diagnostic contract and smoke

- `initialize_from` now means model-weights-only initialization for a new experiment; it is mutually
  exclusive with exact `resume_from`. The diagnostic starts its own global step, optimizer, RNG/data
  stream and distance-from-start measurements while retaining the source checkpoint step as provenance.
- Index LR is now expressed only as `learning_rate * index_lr_multiplier`; legacy absolute
  `index_learning_rate` configs/checkpoints are migrated on read.
- `parameter_update_policy=index_only` requires FULL-only MSA, a positive Routing-KL objective and an
  initialization checkpoint. Main parameters are frozen and excluded from the optimizer; only Index
  Q/K are trainable.
- TensorBoard is ordered by research question: LM quality, Router tracking, Router distribution,
  Index update, Main update, execution state, runtime, then debug objective. Ambiguous `parameter_delta`
  is displayed as distance from experiment start; gradient tags state that they are pre-clipping.
- Focused tests passed 22 cases; the complete repository suite passed 68 cases. A 10-step CUDA bf16
  smoke exited 0. All Main tensors exactly matched the step-20k source, while Q/K Index distances were
  `0.2271 / 0.1449`. The optimizer contained only the Index group at effective LR `1e-3`.
- The smoke's held-out Routing-KL was `0.246895` after 10 Index-only updates, below the source step-20k
  observation `0.248996`. This is an early direction check, not yet convergence evidence.
- The formal `1×` arm and TensorBoard sweep serving were both observed active. Through the first
  inspected window, stationary validation LM/teacher metrics and zero Main LR confirm that this
  experiment isolates Index fitting rather than continued Main learning.
- The `1×` arm was later stopped safely at step 84,509 after the same near-flat behavior persisted.
  A `10×` fixed-batch probe then separated memorization from held-out tracking: the repeated-batch KL
  fell rapidly to about `0.205`, while held-out KL immediately worsened above `0.28`. Larger steps can
  therefore create local Router overfit, but have not removed the observed nonzero fitting floor.
- The fixed-batch probe was stopped safely at step 245,550. Its very long plateau adds no evidence of
  late functional improvement: the train minimum remained `0.204814` and the terminal held-out value
  remained `0.288360`.
- Distance-from-start did not justify a parameter-norm claim. Direct checkpoint inspection showed
  both Q/K norms grew by roughly `4×` with an almost unchanged Q/K norm ratio. This supports
  unconstrained norm growth but not reciprocal factor scale drift; projected activation and logit
  geometry are still missing.
- 本轮推理、证据边界与可修订的后续建议统一保存在
  `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`。Q/K 参数化与 MSA/GQA 梯度
  保留为待深入分支，独立开展时再拆篇。

## 2026-10-16 — Draft matched fixed-batch LR control contract

- The next discriminator keeps the R3 source checkpoint, seed, fixed `32×128` batch, bf16 mode,
  fresh AdamW state, clipping, zero weight decay and logging cadence unchanged; only
  `index_lr_multiplier` changes from `10×` to `1×`.
- R3's final checkpoint preserves the data-generator state immediately after its only training-batch
  sample. It exactly matches the state reconstructed from seed `2027` after one current-code sample,
  supporting identical batch replay. Reconstructed input/label SHA-256 values are
  `9ff67fd5ea917c125f43dfb94015b785fb83818680059230ac5221e5d059043a` and
  `482aa4af2983c81694b082d528b17fe77bac68fdbd0c9762d3d472e3239dffb6`.
- Predeclared interpretation: a clearly lower `1×` train-KL floor supports coarse `10×` optimization;
  a similar floor strengthens parameterization/capacity hypotheses; a still-descending `1×` curve
  remains unresolved rather than being compared at an unmatched horizon.
- Process correction: this draft was launched before the learner had confirmed the observation and
  stopping protocol. The process was safely stopped at step 20,273 when the issue was raised. Its
  artifacts remain traceable but are not automatically admitted as the formal matched-control result.

## 2026-10-16 — Formal 1× live snapshot near step 56.7k

- The train-KL aggregate is presently flat: its last-10k mean is about `0.204801`, with near-zero
  endpoint slope over that window. This is a live snapshot, not the stopped-run result.
- Distance-from-start growth has slowed, especially for K, but this does not mean parameter updates
  stopped. From checkpoint 50k to 55k, Q/K changed by L2 `0.2763 / 0.2412`, or about
  `2.88% / 3.06%` of their respective 50k norms.
- Over the same 5k interval, radial distance from the experiment start grew by only about
  `0.1764 / 0.0500`. K therefore travelled substantially more between checkpoints than its radial
  distance increased, consistent with turning, oscillation or motion along a near-level set.
- Pre-clipping Q/K gradients remain nonzero. The current evidence supports a stable aggregate-loss
  plateau and slowing outward drift, not parameter convergence. Functional logit/probability deltas
  remain required to distinguish oscillation from motion in loss-insensitive directions.

## 2026-10-16 — Formal 1× sustained plateau near step 140k

- The formal matched control now has a sustained fixed-batch plateau rather than only an early visual
  flattening. Its last-20k / last-50k train-KL means are `0.2047951 / 0.2047979`; endpoint slopes per
  1k steps are approximately `6.5e-7 / 3.0e-7`.
- Its last-5k mean `0.2047949` is below R3's best 5k mean `0.2050786`, so reducing LR produced a small,
  sustained improvement and reduced oscillation. The improvement is not qualitative: the fixed-batch
  KL remains near `0.205`, while held-out KL remains near `0.288`.
- Q/K gradients remain nonzero and distance from start continues increasing. This strengthens the
  diagnosis of local overfit with a nonzero fitting floor; it weakens “10× LR alone caused the floor.”
  The run remains active pending learner stop confirmation.

## 2026-10-16 — Formal 1× stopped and fixed-batch function audit

- Learner authorized continuation into the offline audit; the formal run stopped safely at step 218,111
  and saved `checkpoint_final.pt`. No training process remains.
- Replayed the identical hashed fixed batch at source, 5k, 20k, 50k, 100k and final. Main teacher
  probabilities were exactly unchanged across checkpoints.
- Source→5k is the real functional-learning interval: recomputed aggregate KL fell
  `0.245289 -> 0.204803`, centered-logit change was `11.1%` of prior RMS, teacher top-1 match rose
  `69.78% -> 74.46%`, and `64.35%` of nontrivial rows improved.
- After 5k, effective `M_h` continued changing dramatically, reaching relative source deltas
  `3.80 / 5.13` at final. Yet each long-interval centered-logit delta was only about `0.6–0.7%` of
  prior logit RMS, adjacent student JS stayed near `4e-5`, and top-1 identity changed by about `1%`.
- After 20k, improved/worsened row fractions stayed near `50/50`. Mean absolute row-KL movement was
  about `0.003`, while signed mean movement was only about `6e-5` to `8e-5`: small functional changes
  mostly redistributed error among rows instead of improving the aggregate objective.
- Artifact: `fixed_batch_index_lr_1x_formal/fixed_batch_function_audit.json`; reproducer:
  `scripts/audit_router_checkpoint_function.py`.

## 2026-10-19 — B2.5 optimization-path investigation closed

- The full original `32×128` fixed pool was trained as four rotating `8×128` microbatches with one
  Adam update per group. Learner-authorized graceful stop completed at step 378,000 and wrote
  `fixed_pool32_microbatch8_index_lr_1x/checkpoint_final.pt`.
- Across the final 20k optimizer steps, 200 full-pool observations had mean KL `0.2047953264` and
  population standard deviation `0.0000339964`; the final point was `0.2047776133`. Validation KL at
  that point was `0.2880089155`.
- Formal batch32 `1×` ended with a last-20k mean of `0.2047993`. Rotating smaller optimizer batches
  therefore changed the update path but did not improve the joint 32-sample objective. Earlier
  same-checkpoint A/B/C/D replay showed only error redistribution among groups.
- Combined with LR, offline FP32 replay, seed3101 and fixed-batch8 evidence, this closes the current
  conventional optimization-path investigation. The evidence supports a current Index
  parameterization/teacher-target family boundary, but does not uniquely identify `index_dim=16`
  versus shared K or probability-mixture target mismatch.
- The next discriminator is functional rather than another KL-only fit: C06-C Router/Oracle Coverage
  and same-checkpoint paired FULL/SPARSE evaluation. A `didx 16 -> 32` experiment becomes warranted
  if the residual KL is shown to damage selected-block coverage or sparse LM loss.

## 2026-10-19 — C06-C initial architecture inspection

- `CausalMSAAttention` already owns the three inputs needed by Coverage: Full Main `q/k`, dynamic
  Router `block_ids`, and `block_size/top_k`. Coverage can therefore be reduced to scalar aux inside
  the layer; trainer code does not need projected q/k or a materialized probability tensor.
- Per-head Full Main probabilities must be computed before GQA reduction:
  `[B,N,Hkv,G,N] --mean G--> [B,N,Hkv,N]`. Averaging logits or applying softmax after head averaging
  would change the teacher semantics frozen in C04.
- Token probability is summed into block mass `[B,N,Hkv,Nb]`. Router Coverage sums masses at the
  selected IDs. Oracle uses the identical total `top_k` budget with current-local mandatory, then
  takes the best remaining visible blocks.
- Only rows with `visible_block_count > top_k` enter the scalar reduction. Under the current
  `N=128, block_size=16, top_k=2` geometry, query positions 32..127 are eligible: 96 positions per
  sample and KV group. Earlier rows would have trivial full coverage because the budget can select
  every visible block.
- Current `TinyCausalLM` does not pass externally fixed block IDs through the model. For the current
  single-MSA-layer paired evaluation, FULL and SPARSE passes can recompute deterministic selection
  from the identical pre-layer activation and assert returned `block_ids` equality. This avoids
  widening the model interface solely for a diagnostic; multi-layer paired replay may revisit it.
- Recommended first checkpoint is the joint-training B2 step-20k checkpoint, the nearest saved point
  to the validation optimum and the source of B2.5 probes. Fixed-batch diagnostic finals are locally
  overfit and should not be silently promoted as the main C06-C model. This checkpoint choice remains
  part of the learner design confirmation before implementation.

## 2026-10-19 — Layer-position evidence gap found before C implementation

- Tests prove that layer-0 and layer-1 candidates share the same Dense anchor, receive identical Index
  initialization and reproduce Dense logits in FULL mode before optimization. This is construction
  fairness evidence, not a trained layer-position comparison.
- Every observed C06-B2/B2.5 training run used zero-based `msa_layer_id=1`. There is no real-text
  layer-0 Routing-KL trajectory, frozen-Main fit study or Coverage/SPARSE result.
- The approximately `0.205` fitting platform is therefore scoped to the layer-1 teacher/input
  representation. It cannot yet be claimed as layer-independent or uniquely caused by `didx=16`.
- Before implementing C, run one matched layer-0 FULL-only control from the same Dense anchor and data
  seed. Do not repeat the entire B2.5 matrix. In FULL mode the Index path does not control Main and KL
  gradients remain Index-only, so LM curves should overlap up to numeric variation; sustained Router
  metric differences are the layer-position signal.
- Matched config inspection found exactly two differences from the layer-1 run: `msa_layer_id` and
  `run_dir`. Index Q/K initialization is elementwise identical; both FULL candidates reproduce Dense
  logits exactly before optimization. The first train input/label hashes also match the historical
  layer-1 batch: `9ff67fd5...9043a` / `482aa4af...dffb6`.
- A 10-step CUDA bf16 layer-0 smoke exited 0 with FULL mode, Main/Index optimizer groups, Routing-KL,
  gradients and held-out metrics present. The open-ended layer-0 run is active and TensorBoard 6007
  serves explicit `layer0` and `layer1` run names.
- Early readout only: at step 100, layer0/layer1 held-out LM is `2.84078 / 2.83925` while held-out KL
  is `0.22398 / 0.00169`; at step 900 the pairs are `2.27194 / 2.26228` and
  `0.23825 / 0.05623`. LM remains close while Router tracking differs substantially, but layer0 KL
  is non-monotonic and the run is too early for a terminal interpretation.
- The early ordering later crossed: layer0/layer1 held-out KL was `0.13557 / 0.15157` at step 5k,
  `0.10916 / 0.19967` at 10k and `0.09480 / 0.23606` at 17.5k. Layer 0 began with much larger
  mismatch but improved, whereas layer 1 began nearly aligned and then fell behind its moving Main
  teacher. This is strong layer-dependent learning-dynamics evidence, not yet a stopped-run result.
- At matched step 50k, held-out KL is `0.06836 / 0.29597` for layer0/layer1. Train KL tracks the same
  directions, so this is not a train-down/validation-up layer-position overfit split. Held-out LM loss
  remains comparable (`1.66587 / 1.65656`), keeping the Router contrast interpretable.
- The easier layer-0 teacher is not flatter: its teacher entropy/top-1 mass is `1.0341 / 0.6391`, versus
  layer 1 `1.6097 / 0.4603`. Layer-0 student matches these summaries closely (`1.0996 / 0.6352`),
  while layer-1 student remains much flatter (`1.9009 / 0.4134`). Teacher sharpness alone therefore
  cannot explain the layer-1 failure.
- Offline same-checkpoint head disagreement supports a structural-difficulty hypothesis. Within each
  two-Q-head GQA group, mean Jensen-Shannon divergence is `0.2562` at layer 0 versus `0.3605` at
  layer 1; both heads choose the same top-1 token in `43.99%` versus `22.64%` of rows. The layer-1
  probability-mean teacher is consequently a more heterogeneous group target for one Index
  distribution. This supports, but does not uniquely prove, a mean-of-heads/shared-Index bottleneck.

## 2026-10-19 — C06-C evaluation standard drafted

- C is not merely “add Coverage.” It freezes an attribution chain from distribution tracking to
  selected-block mass, layer-local output error and end-to-end held-out NLL.
- The minimum robust paired evaluation has four conceptual arms: FULL, mass-maximizing
  ORACLE-SPARSE, actual ROUTER-SPARSE and valid corrupted FAULT-SPARSE. This separates sparse-budget
  cost, Router selection cost and evidence that the task actually depends on routing.
- Coverage Regret (`Oracle - Router`) is the primary selection metric. Exact top-k overlap is only
  secondary because near-tied blocks can exchange identity without losing meaningful Main mass.
- The Coverage Oracle maximizes teacher probability mass, not LM quality. Therefore Oracle/Router
  NLL deltas are attribution evidence rather than guaranteed inequalities.
- Existing KL, entropy, top-1 mass, gradients and parameter distance remain explanatory diagnostics;
  they are not the functional go/no-go criteria.
- Candidate primary checkpoint grid is matched layer 0/1 at 20k and 50k. Numeric adequacy thresholds
  should be set only after the first paired baseline reveals the scale; the metric definitions,
  checkpoint grid and interpretation rules must be frozen beforehand.
- Learner review simplified the first-pass evaluation to four core levels: Routing-KL, actual Router
  Attention Mass Loss (`1 - Coverage`), layer-output relative RMS, and paired NTP validation-loss gap.
  Oracle Coverage and Router fault remain useful, but only as attribution experiments after the core
  paired readout demonstrates a meaningful functional problem.
- `NTP loss gap` is preferred in the learner-facing dashboard over a standalone `NLL gap` label; it
  is the same next-token negative-log-likelihood/cross-entropy difference on identical held-out labels.

## 2026-10-19 — Historical paired FULL/ROUTER-SPARSE audit

- The layer-0 open-ended control stopped gracefully at step `1,294,300`; final checkpoint exists and
  no training process remains. The historical audit intentionally uses matched 20k/50k checkpoints,
  not this overlong final state.
- Added a transparent FP32 Coverage/Mass-Loss helper. Its hand-computable uniform-causal fixture with
  `N=6, block_size=2, top_k=1` reproduces active-row coverage `1/3, 1/2, 1/5, 1/3`, mean coverage
  `41/120` and mean mass loss `79/120`.
- Added a read-only paired evaluator. Each record scans all `111,488` held-out targets, including
  `83,616` sparse-active targets and `167,232` sparse-active `[batch,query,Hkv]` rows. FULL diagnostic
  and ROUTER-SPARSE selection IDs are asserted equal on every batch.
- Raw results:

| layer/step | Routing-KL | Mass loss | Output relative RMS | overall NTP gap | active NTP gap |
|---|---:|---:|---:|---:|---:|
| L0 / 20k | 0.090459 | 0.023557 | 0.057662 | +0.006679 | +0.008864 |
| L0 / 50k | 0.068421 | 0.016969 | 0.042704 | +0.004834 | +0.006429 |
| L1 / 20k | 0.249199 | 0.044362 | 0.146746 | +0.012104 | +0.016155 |
| L1 / 50k | 0.296183 | 0.042369 | 0.150886 | +0.011312 | +0.015063 |

- Artifact: `runs/c06_c_historical_paired_audit/historical_paired_metrics.json`. TensorBoard series
  are stored under `tensorboard/layer0` and `tensorboard/layer1` and served separately on port 6008.
- These data establish paired functional differences for the four historical states. Interpretation
  and the decision whether Oracle/Fault attribution is needed remain a learner review step.
- An attempt to combine four training/audit event directories in one TensorBoard process exited
  during reload. The stable arrangement keeps training history on 6007 and audit metrics on 6008;
  both endpoints subsequently returned HTTP 200 after an additional stability wait.

## 2026-10-19 — Fixed layer1 propagation audit

- Scope was deliberately narrowed before any switch experiment: fixed parameters, same held-out
  inputs, only layer1-20k/50k, paired FULL versus ROUTER-SPARSE.
- Sparse-active node statistics:

| node | 20k delta RMS | 20k relative RMS | 50k delta RMS | 50k relative RMS |
|---|---:|---:|---:|---:|
| attention output | 0.347520 | 14.675% | 0.587631 | 15.089% |
| post-attention residual | 0.347520 | 6.693% | 0.587631 | 7.894% |
| LN2 output | 0.090075 | 6.732% | 0.102851 | 8.096% |
| FFN output | 0.437026 | 1.740% | 0.786824 | 2.165% |
| block output | 0.584397 | 2.115% | 0.995611 | 2.501% |
| final norm output | 0.020054 | 2.307% | 0.022844 | 3.048% |
| centered logits | 0.273296 | 4.366% | 0.339546 | 4.859% |

- Attention and post-residual absolute delta RMS are equal, as required by `r = x + a`; the apparent
  drop from about 15% to 6.7-7.9% is denominator growth from the residual stream, not removal of the
  perturbation.
- FFN response does not compensate at either checkpoint. `cos(delta_residual, delta_ffn)` is
  `+0.0980 / +0.0290`, and block delta divided by residual delta is `1.6816 / 1.6943` at 20k/50k.
  FFN adds a largely orthogonal/slightly aligned perturbation and increases the absolute block delta.
- The small FFN/block *relative* RMS is explained by very large FULL norms: FFN output RMS is
  `25.11 / 36.35` and block output RMS is `27.63 / 39.81` at 20k/50k. It is not evidence that FFN
  made the two executions absolutely converge.
- At model output, FULL-to-SPARSE distribution KL is `0.02045 / 0.02436`, top-1 agreement is
  `95.63% / 95.27%`, and sparse-active NTP gap is `0.01615 / 0.01506`. Thus logits still differ more
  at 50k even though the correct-token NTP gap is slightly smaller; task-loss projection is not
  monotonic in full output-distribution difference.
- Artifact: `runs/c06_c_historical_paired_audit/layer1_single_layer_propagation.json`; TensorBoard
  6008 run: `layer1_propagation`.

## 2026-10-19 — Layer1-50k token-level dataset exported

- Export grain is one sparse-active held-out prediction position: `83,616` CSV rows plus header,
  with deterministic validation window/query offsets and input/target token IDs.
- The 38 columns include per-Hkv-group Attention Mass Loss and selected blocks; per-token
  attention/block/final-norm/centered-logit full RMS, delta RMS and relative RMS; output KL;
  correct-token probabilities, target-logit/logsumexp decomposition and NTP gap; FULL/SPARSE top-1,
  correctness and outcome category.
- Summary JSON contains mean/std/min/p01/p10/p50/p90/p99/max, NTP-gap sign counts, four correctness
  outcome counts, top-1 changed count, and tie-aware Pearson/Spearman correlation matrices.
- Integrity checks: CSV has `83,616` data rows and 38 columns; all summary counts sum to the row
  count; mean mass loss and NTP gap match the prior aggregate audit; the maximum numerical residual
  in `NTP gap = logsumexp delta - target-logit delta` is `3.81e-6`.
- Artifacts:
  `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.csv` and
  `layer1_step50000_token_effects_summary.json`. Analysis is explicitly learner-owned at this
  checkpoint; these findings record data provenance and validation only.

## 2026-10-19 — layer1-50k token effect interpretation

- Learner review established the causal reading order: Attention Mass Loss -> attention output ->
  block/final norm -> centered logits -> target-token NTP consequence.
- Mass Loss is strongly right-skewed (`p50=1.29%`, `mean=4.24%`, `p99=35.33%`). Attention-output
  relative RMS is larger (`p50=2.78%`, `p99=70.39%`), so lost probability mass is not itself a
  proportional functional-error measure.
- Absolute block delta does not vanish (`mean RMS 0.528` versus attention-output `0.313`), while its
  relative RMS falls to `p50=0.68%`; this is evidence for residual dilution, not proof of literal
  cancellation.
- The difference survives final norm and vocabulary projection: centered-logit relative RMS is
  `p50=1.03%`, `p90=6.94%`, `p99=20.80%`. Upstream rank correlations remain high, including
  mass-loss to centered-logit delta Spearman `0.780`.
- The target-token readout is qualitatively different. Median NTP gap is `7.09e-6`, while p01/p99
  are `-0.552/+0.920`; every measured upstream magnitude has Spearman at most `0.069` with signed
  NTP gap. Internal magnitude therefore cannot rank target-token harm in this dataset.
- FULL/SPARSE top-1 differs on `3,951/83,616 = 4.73%` positions. Correctness transitions are
  `44,804` correct->correct, `1,175` correct->wrong, `691` wrong->correct and `36,946` wrong->wrong;
  the net accuracy gap is `0.579` percentage point.
- Stable interpretation: the sparse perturbation reaches logits, but most of it is not aligned with
  the target token's relative competition direction; a minority tail carries the measured NTP harm.
  This does not attribute the tail to Router quality versus sparse budget and does not generalize to
  multi-layer sparse training.
- Next offline discriminator: four predeclared cohorts based on internal-delta/NTP-gap quantiles and
  correctness transitions, followed by target-logit versus competitor/logsumexp inspection. No new
  training is required for the first cohort summary.

## 2026-10-19 — Four predeclared token cohorts

- Population thresholds were frozen before cohort inspection: centered-logit delta RMS p50/p90
  `0.06644/0.44270`; absolute NTP gap p50/p90 `0.01557/0.15616`.
- A (large internal/small task) contains `2,021` rows. Its target NLL contribution and normalizer
  contribution average `+0.09445/-0.09446`; `93.42%` have opposite signs. Median FULL target
  probability is `99.29%`, output KL `0.00101`, and only `1.29%` change top-1.
- B (small internal/large task) contains `112` rows, all FULL-wrong/SPARSE-wrong. Median FULL target
  probability is only `1.79%`; median output KL is `0.00138`, yet median absolute NTP gap is `0.1773`.
  This separates low-probability target log-loss sensitivity from global distribution/top-1 change.
- C correct->wrong and D wrong->correct contain `1,175/691` rows. Mean NTP gaps are
  `+0.8291/-0.4992`; the target-logit term has larger absolute magnitude than the normalizer term in
  `73.79%/66.28%` of rows. This is algebraic dominance, not yet competitor-level causality.
- Correctness flip and NTP sign are not identical: C includes 30 negative gaps; D includes 28 positive
  gaps. Top-1 reads one margin, whereas NLL reads target probability over the full vocabulary.
- Artifacts: cohort summary JSON, membership CSV, compact table CSV and figure 07 under the existing
  historical audit/report directories. Next evidence requires fixed sample replay with decoded context,
  vocabulary top candidates and target margins; no training or cohort redefinition.

## 2026-10-19 — Odd correctness/NTP flip replay

- Replayed all 30 C rows where FULL-correct -> SPARSE-wrong but NTP improves, and all 28 D rows where
  FULL-wrong -> SPARSE-correct but NTP worsens. Added 8 median-gap controls per ordinary C/D cohort.
- Odd C mean target probability rises `0.1897 -> 0.1978`, but the highest non-target rises more,
  `0.1726 -> 0.2069`; residual vocabulary mass falls `0.6377 -> 0.5953` and entropy falls
  `2.5242 -> 2.4372`. Sparse concentrates mass on target plus a stronger competitor.
- Odd D mean target probability falls `0.2877 -> 0.2595`, while the highest non-target falls much more,
  `0.3361 -> 0.1955`; residual vocabulary mass rises `0.3762 -> 0.5450` and entropy rises
  `1.9068 -> 2.2109`. Sparse disperses mass away from the previous top pair, allowing target to rank
  first despite lower absolute probability.
- Only 5/30 odd C and 18/28 odd D are strict signed-margin crossings. The rest touch an exact zero
  margin on at least one side: odd C has 8 FULL ties and 17 SPARSE ties; odd D has 7 FULL ties and
  3 SPARSE ties. bf16 logit quantization/tie-breaking is part of the observed flip mechanism.
- Odd C target and top-1 identities are diffuse. Odd D frequently removes space as the FULL top-1
  competitor. Across all D, FULL wrong top-1 is space for `222/691`; however, across all C the true
  FULL-correct target is space for `612/1,175`. Sparse changes character-boundary calibration in both
  helpful and harmful directions rather than simply correcting space overestimation. Targets and
  positions still span multiple characters and sparse-active blocks; current evidence does not isolate
  one text pattern or one query-position bug.
- Ordinary controls show the expected mechanism: median C target decreases while competitor rises;
  median D target rises while competitor falls. This distinguishes the odd groups as probability-mass
  redistribution cases rather than errors in the correctness or NLL bookkeeping.

## 2026-10-19 — Mass-Oracle selection upper bound and targeted replay

- On the same layer1 step-50k checkpoint and all `83,616` sparse-active held-out tokens, the
  same-budget mass-Oracle selected the same non-local block as Router in `94.449%` of
  `[token,Hkv]` rows; both KV groups matched on `89.638%` of tokens. Mandatory-local overlap is
  excluded from this primary rate.
- Mean Router/Oracle Coverage was `0.957631 / 0.962351`. The same-budget selection headroom is only
  `0.004720`: about `11.1%` of the observed Router mass loss is avoidable by a perfect mass selector,
  while `88.9%` is the current `top_k=2`/block-geometry floor under this Oracle definition. Router
  retains `99.51%` of Oracle-retained mass on average.
- Selection errors are tail-concentrated. Group-level coverage regret has median and p90 `0`, p99
  `0.15866`, and maximum `0.91170`. Non-local match falls to `84.105%` on all top-1-changed tokens
  and `76.786%` in odd D.
- Of the 58 odd correctness/NTP-direction flips, 42 have identical Router and mass-Oracle support in
  both KV groups. Only the remaining 16 tokens (odd C 4, odd D 12) require Oracle-Sparse replay.
- In those 16 support mismatches, Oracle top-1 equals FULL for 7, equals Router for 7, and differs
  from both for 2. Odd-D mean NTP gap improves from `+0.12655` to `-0.02288`, but odd-C mean gap
  worsens from `-0.07331` to `+0.50025`, including one `+2.1379` counterexample.
- Mass-Oracle is therefore a Coverage upper bound, not an NTP-loss upper bound: it observes FULL
  attention probability but not value direction, downstream transformations or target-token
  sensitivity. A label-leaking exhaustive NTP-Oracle could bound the legal support family, but the
  learner closed this analysis branch rather than extending token archaeology.
- Artifacts and scripts are indexed in section 18 of
  `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`.

## 2026-10-21 — FULL attention block morphology 离线审计

- 固定对象为 layer1 step-50k、完整 deterministic held-out scan、sparse-active positions；总计
  `83,616` 个 token、`167,232` 个 `[token,Hkv]` group rows，和既有 token audit 行身份精确一致。
- 统计只使用 FULL Main group teacher probability。每个 Q head 独立 softmax，再在共享 KV head
  的两个 Q heads 间平均；没有读取 Index score，也没有计算 Coverage、NLL 或 FULL/SPARSE 差异。
- `N_eff=sum(block probability)/max(token probability)` 的总体均值为：local `1.8624`、
  peak-selected nonlocal `2.0777`、total-selected nonlocal `2.1510`。两个 nonlocal 指标的长度归一化
  均值分别为 `0.12986 / 0.13444`。
- local block 的 causal-visible 长度随 query offset 从 1 增至 16，因此 absolute `N_eff` 均值从
  `1.0000` 增至 `2.2684`，归一化值从结构上由 `1.0000` 降至 `0.14177`；不能把 offset=0 的
  `1.0` 解释成 16-token block 弥散。
- peak-max 与 total-mass 选中同一历史 block 的总体比例为 `95.8794%`；按 query offset 的均值
  保持在约 `95.65%–96.81%`。这是 FULL attention 形态事实，不等于实际 Index Router 的命中率。
- group teacher 的 `N_eff` 仍混合了两种来源：单 Q head 内部弥散，以及同 group 两个 Q heads
  峰值不一致。当前数据尚未拆分二者；应由本轮 learner review 决定是否需要 per-head attribution。
- 概率归一化最大绝对误差 `2.38e-7`；N_eff 范围、nonlocal block 合法性、公式行数检查通过。
  完整审计重复两次后 JSON/CSV SHA-256 均完全相同。
- 产物：`layer1_step50000_attention_block_morphology.json`、
  `layer1_step50000_attention_block_morphology_by_group_row.csv` 与同名 PNG，位于既有
  `runs/c06_c_historical_paired_audit/`。当日先冻结数据，后续解释见调查笔记第 19 节。

## 2026-10-21 — Recency ranking follow-up 数据

- `N_eff≈2.x` 是主体分布而非 worst case：peak-selected nonlocal 的 p90/p99/max 为
  `3.288 / 4.778 / 8.680`；这支持“通常尖锐”，不支持“所有 row 最多 2.x”。
- 若取消 forced-local，在 FULL teacher block Peak 排名下，local 总体进入 top-2 的比例为
  `95.566%`；Total 排名下为 `94.810%`。Peak-miss/Total-include 仅 `0.326%`，因此本 checkpoint
  不支持“local 因更弥散而被 Peak 系统性漏掉”的假设。
- 差异高度集中在 causal partial block 开头。offset 0 的 local Peak/Total top-2 rate 为
  `66.475% / 57.262%`；offset 1 为 `89.256% / 86.500%`；offset 7 已为
  `98.163% / 98.393%`；offset 15 为 `99.369% / 99.464%`。
- Peak 在 offset 0 比 Total 更常保留 local，符合 Total 对 visible token 数更敏感；但 Peak
  仍会在约三分之一 offset-0 rows 排除 local。forced-local 的当前数据理由更像防止 block
  boundary 产生周期性 recency hole，而不是补偿一种普遍的 diffuse-local 形态。
- `local outside Total top-2` 总体 `5.190%`，offset 0 为 `42.738%`。这只表示 mass-ranking
  对照会把 slot 给其他 block，不等于 forced-local 造成相同比例的任务损失。
- 统计仍是 FULL Main probability oracle，不是实际 Index Midx。产物位于历史审计目录：
  `layer1_step50000_attention_recency_ranking.json` 与 `_by_group_row.csv`。

## 2026-10-21 — Forced-local vs unforced Index-BlockMax counterfactual

- 固定 layer1 step-50k 和完整 held-out scan；FULL、forced `{local,B1}`、unforced Index top-2
  使用相同模型、输入、Main Q/K/V 与 Midx。没有训练或参数修改。
- 实际 Index support 在 `5,215/167,232 = 3.118%` group rows 上因 local override 改变；映射到
  `4,681/83,616 = 5.598%` tokens。affected token rate 随 block offset 从 0 的 `38.079%`
  降至 1 的 `13.261%`、7 的 `2.411%`、15 的 `0.919%`，边界集中性明确。
- 全部 sparse-active population 上，forced/unforced Coverage 为 `0.957631 / 0.961279`；
  attention-output relative RMS 为 `0.150886 / 0.134915`；block-output relative RMS 为
  `0.025006 / 0.022678`。三个内部读数均是 unforced 更接近 FULL。
- affected tokens 统一使用“正数=forced 更好”：token-level Coverage advantage 均值
  `-0.06517`、attention error advantage `-0.12883`、block error advantage `-0.02327`。
  forced win rate依次为 `22.47% / 25.27% / 27.79%`。
- Coverage→attention winner 在 `92.25%` affected tokens 上保持，attention→block 为
  `88.12%`；主要解耦发生在 block→NLL，后者 winner flip rate 为 `44.82%`。
- affected-token NLL advantage 均值/中位数为 `-0.05799 / -0.00114`；forced/unforced/tie
  win share 为 `46.08% / 53.83% / 0.09%`。因此 NLL 比内部读数更接近五五开，但负向尾部使
  均值仍偏向 unforced。
- 全部 sparse-active token 的 FULL/forced/unforced NLL 为
  `1.641291 / 1.656358 / 1.653112`；unforced 相对 forced 改善 `0.003246`，但两者均不如 FULL。
  这是 frozen FULL-trained checkpoint 的离线干预，不证明 SPARSE 训练后的长期结论。
- grouped/affected row 数据和 progression JSON/CSV/PNG 位于
  `runs/c06_c_historical_paired_audit/`；不完整的首次 full-row CSV 已删除，避免误用。

## 2026-10-22 — 调查收口与 legal fault gate 退役

- Router 调查已按四个主体重排为一条证据链：Router 学习性、功能后果、selection 责任、support
  策略。block morphology、recency ranking 和 forced/unforced 结果写入调查笔记第 19–21 节。
- legal non-local fault 原本用于在自然 Router-Sparse 后果含糊时证明 task sensitivity。现在 paired
  FULL/SPARSE 已给出 active NTP gap 与 correctness 变化，Router/Oracle 已给出自然 mismatch，
  forced/unforced 又提供了保持 causal/预算的合法 support-policy 反事实。
- 因而 fault 对“是否进入真实 FULL→SPARSE 切换”不再有额外判别力。它从 C06 必经 gate 降为
  可选 severity stress probe；只有需要验证 fault 工具、校准更强 corruption，或真实切换结果与
  离线证据矛盾时重开。
- 这个决定不等价于“routing error 无害”，也不否定更深模型或其他 budget 下的 fault 价值。
  当前结论严格限于：下一项有信息增益的工作是 C06-D 真实切换，而不是再造一个人为错误。
- 数值精度结论需分两条保存：固定权重 FP32 Index replay 削弱了 BF16 导致 KL 平台的解释；
  exact-zero margin、BF16 刻度和 argmax tie-breaking 则使 BF16 成为低-margin correctness 跳变的
  强嫌疑机制。完整 FP32 logits 反事实尚未执行，因此不把它升级为全部翻转或平均 NTP gap 的
  唯一根因。
- Router block-score 的 `top_k` 边界是第三个问题：BF16 理论上可能把近似并列 score 放大成
  support churn，但当前没有 block-score margin/churn 证据。它进入 C06-D 的监控设计，不能由
  vocabulary argmax tie 的证据代替。

## 2026-10-22 — C06-D 准备阶段初始审计

- 当前 step-20k source checkpoint 来自 `full_only, warmup_steps=0`。普通 exact resume 会把
  `main_mode_policy` 与 `warmup_steps` 视为训练合同并拒绝修改；`initialize_from` 又会重置
  optimizer/trainer/data state，因此不能满足共同 Adam/RNG/data cursor 的分叉要求。
- 合理边界不是关闭 resume 校验，而是生成一个新的、带 source SHA 和 intervention metadata 的
  SPARSE fork checkpoint：完整保留模型、optimizer、scheduler、scaler、trainer 与 RNG/data
  state，只把保存合同显式改成 `scheduled, warmup_steps=20000`。恢复后的第一个 global step
  正好在 sparse 边界；FULL control 仍从原 checkpoint 做正常 `full_only` exact resume。
- 第一轮保持冻结 selection Reference 的 forced-local 语义；不同时引入 unforced policy。
- 现有训练日志已有实际 mode、LM loss、Routing-KL、梯度/LR 与低频 held-out eval，但尚未证明
  已具备同权重 FULL replay、full-support/selected-support KL 分栏，以及固定 probe 的 block-score
  boundary margin/support churn。下一步只审计这些真实 producer/consumer，再决定最小 plumbing。
- Source checkpoint 已核实：SHA-256
  `46c0cdc81a7456fb4bf5cd2d3a543f7aac9e4834b0f1dab5924df0f20c2140ce`，大小 3,202,391 bytes，
  `global_step=20000`、`tokens_seen=81,920,000`、scheduler epoch 20,000，Main/Index Adam groups
  的 LR 均为 `1e-3`；模型、optimizer、scheduler、scaler、trainer、global RNG 和 data-generator
  state 全部存在。
- 为避免把大量诊断侵入训练热路径，C06-D 使用“训练保持现有 engine + review checkpoint 离线
  paired audit”的最小架构。正式分支每 100 step 保存/eval；审计脚本在固定 held-out stream 上
  对同一 checkpoint 重放 FULL/SPARSE，分别报告 actual NTP、full-/selected-support KL，并在固定
  probe 上计算 forced-local nonlocal slot 的 boundary margin 与相对 step-20k support churn。
- boundary margin 的语义不是 vocabulary margin。当前 `top_k=2` 且 local 必选，因此比较 raw
  `Midx` 中排除 local/future 后的第一与第二 nonlocal block score；只在 visible blocks > top_k
  的 sparse-active group rows 聚合。
- 第一轮不把离线 audit 自动嵌入每个 optimizer step，也不改 frozen selection/attention Reference。
  这样训练唯一 treatment 仍是 Main mode，诊断由 checkpoint consumer 承担。
- step-20k 单 batch readiness replay 已成功：FULL/SPARSE NTP 为 `1.394232 / 1.405372`，gap
  `+0.011140`；full-/selected-support KL 为 `0.250307 / 0.237257`。这是 4,096-token smoke，
  只验证读数与方向，不替代正式完整 held-out baseline。
- 同一固定 probe 的 `6,144` 个 sparse-active group rows 中，BF16/FP32 support disagreement
  为 `0.1465%`；BF16 boundary margin exact-zero rate `0.2279%`，FP32 为 0。BF16 数值边界真实
  存在但在该 probe 上稀少；后续 churn 需要跨 checkpoint 观察，不能由零步 disagreement 代替。
- 一步 CUDA exact-resume smoke 已分别进入 `msa_full` 与 `msa_sparse`，两边都到 step 20,001、
  tokens 81,924,096、Main/Index LR `1e-3`，且消费一批后的 data-generator state exact equal。
  smoke 使用临时目录并已自动清理，正式 run 目录仍未创建。
- 第一启动阶段收缩为明确的 `+100`，而不是开放式 `steps=null`。A4000 上不并发两个分支，避免
  资源争用污染 step time；FULL 与 SPARSE 从各自相同的 step-20k state 顺序运行到 20,100，
  自动保存/eval 后共同 review，再决定是否准备 `+900`。这与 `+100/+1k/+5k` 人工 review 合同一致。

## 2026-10-22 — C06-D Stage-100 paired endpoint evidence

- FULL control 与 SPARSE branch 均从共同 step-20k 状态运行 100 个 optimizer steps，在
  step 20,100 / `82,329,600` tokens 保存；终点 phase 分别为 `msa_full` / `msa_sparse`，
  data-generator state 一致。两条正式 run 串行使用同一张 A4000，没有并发占卡。
- 完整 paired audit 对每份 checkpoint 都在同一 28-batch / 111,488-token held-out stream 上
  强制执行 FULL 与 SPARSE。FULL-trained checkpoint 的 full/sparse NTP 为
  `1.645637 / 1.659541`，execution gap `+0.013903`；SPARSE-trained checkpoint 为
  `1.640796 / 1.645459`，gap `+0.004663`。
- 因此 SPARSE-trained 权重在相同 full execution 下相对 FULL control 改善 `0.004842`，在相同
  sparse execution 下改善 `0.014082`；其 execution gap 缩小 `0.009240`，约 `66.46%`。
  这是短程 endpoint 证据，不证明长期优势，也不自动授权 `+900`。
- 固定 probe 上，相对共同 step-20k support 的 endpoint churn 为 FULL `3.2715%`、SPARSE
  `4.1667%`。SPARSE 路径选择变化更多，但 BF16/FP32 support disagreement 反而更低：
  `0.0488%` 对 FULL 的 `0.1790%`。所以 endpoint churn 不能等同于数值不稳定，更不能等同于
  时间上的切换震荡；后者需要多个相邻 checkpoint 看 support 是否反复切回。
- 两个 stage-100 config 都是 `steps=100`、`log_every=100`、`eval_every=100`。event 文件逐 tag
  读回确认每支只有 step 20,100 一个 scalar 点；TensorBoard 没有丢数据，但这套 cadence 只能做
  endpoint gate，不能回答震荡轨迹。若该问题优先，应另行冻结 5/10-step cadence 的短配对实验。
- 结果产物：`runs/c06_d_review_stage100/full_checkpoint_audit.json` 与
  `runs/c06_d_review_stage100/sparse_checkpoint_audit.json`。本轮没有启动 `+900`。

## 2026-10-22 — 5-step support 轨迹设计

- learner 选择从共同 step-20k 重新运行短配对，并每 5 step 采样；目标是观察 support identity
  的时间序列，而不是把原 stage-100 endpoint 继续成 `+900`。
- 现有 trainer 的 `log_every`、`checkpoint_every` 与 `eval_every` 独立。最小合同可设
  `log_every=5`、`checkpoint_every=5`、`eval_every=100`：训练标量和可重放状态有 20 个时间点，
  完整 held-out scan 仍只在终点执行，避免透明 sparse Reference 每 5 step 扫全量验证集。
- 现有 endpoint audit 已包含 BF16/FP32 selection、相对 step-20k churn 和 boundary margin，但
  只保留聚合率，没有跨 checkpoint 的逐 row support identity，因此不能计算 flip-back。
  轨迹 consumer 必须在相同 fixed probe 上保存/比较每个 `[batch, query, Hkv]` row 的 support。
- 当前 forced-local、`top_k=2` 下，每个 sparse-active row 的 support 是两个合法 block ID：local
  block 与一个 Router 最高分 non-local block。由于 local 由 query position 固定，时间变化实际由
  non-local slot 驱动；分析仍比较完整集合，以保持与一般 `top_k` 语义一致。
- 首轮 20-point 重放已完成并显示两支都有离散切换，但 SPARSE 未放大该现象：到 step 20,100，
  至少两次 transition 的 row 比例为 FULL `7.617%`、SPARSE `6.624%`，平均 transition 次数为
  `0.330 / 0.285`。最后区间的 ABA rate 不能代表整段累计 population，因此 consumer 补充
  “全程至少一次 ABA”的 unique-row 统计后再形成正式解释。
- 正式累计读数基于相同 `6,144` 个 sparse-active fixed-probe rows、起点加 20 个 5-step 状态。
  全程至少一次严格 `A→B→A` 的 unique-row 比例为 FULL `5.843%`（359 rows）、SPARSE
  `4.688%`（288 rows）；ABA events/row 为 `0.1092 / 0.0755`。至少两次任意 transition 为
  `7.617% / 6.624%`，平均 transition/row 为 `0.3298 / 0.2847`，最大为 `12 / 11`。
- endpoint churn 则是 FULL `3.337%`、SPARSE `3.988%`：SPARSE 最终离 step-20k support 更远，
  但沿途相邻变化和回切更少。这直接证明 endpoint drift 与 temporal oscillation 是不同对象；
  当前证据不支持“sparse execution feedback 放大 support 震荡”。两支都存在少量边界 row 的
  离散回切，因此也不能写成完全没有震荡。
- 同 batch 的 20 个训练记录点上，SPARSE-FULL batch loss gap 全为正；前 5 点均值
  `+0.01046`，后 5 点均值 `+0.00588`。step-20,100 实际模式 held-out loss 为 FULL
  `1.644591`、SPARSE `1.645271`，差 `+0.000680`。短程表现与“有初始稀疏化代价、随后适应，
  未持续失稳”一致；单 seed/BF16 非 bitwise 重跑边界仍保留。
- 正式 artifact：`runs/c06_d_review_trajectory5/support_trajectory.json`、对应 CSV 和
  `tensorboard/{full,sparse}`。v2 累计补充与首轮共有字段逐点 exact；首轮 artifact 以
  `*_preliminary` 名称保留。TensorBoard 每个 support tag 均读回 20 points。

## 2026-10-23 — C06 closure interpretation

- C06 的退出判断不是“所有 loss/support/gradient 现象都被完全归因”，而是“是否观察到阻止继续
  推进的单层切换病态”。病态预先限定为持续 loss 恶化、同权重 execution gap 扩大、SPARSE
  放大 support 震荡、数值离散主导训练，或状态/恢复不可信；现有证据均未支持这些情况。
- 训练曲线上的 `SPARSE loss - FULL loss` 混合了不同权重与不同 execution，不能直接证明同权重
  sparse operator 靠近 FULL。真正支持适应的是 endpoint paired replay：在固定 SPARSE-trained
  权重下 execution gap 为 `+0.004663`，比 FULL-control endpoint 的 `+0.013903` 小约 `66.46%`。
- 当前模型中 layer1 才是切换层。相同输入/权重的一次 forward 在到达 layer1 之前不会改变
  layer0 activation；但 layer1 改变 NTP objective 后，反传给 layer0 的梯度必然可能改变，后续
  layer0 参数分叉属于联合适应的正常路径。没有异常证据时，不把“梯度不相等”本身定义为故障。
- 当前总训练 objective 为 NTP 加 routing KL；但本轮所讨论的 FULL/SPARSE task gap 是 NTP。
  C04 detach/ownership 使 routing KL 主要训练 Index；layer0 的直接切换冲击应从 NTP backward
  观察。逐 token NLL、query block、target-logit/logsumexp decomposition 都有诊断价值，但没有
  当前异常需要它们解释，因此不继续展开。
- 其他深入入口及明确触发条件已经写入 `task_plan.md` 的“条件性重开入口”。它们是 diagnostic
  toolbox，不是未完成工作，也不阻塞 C07。
