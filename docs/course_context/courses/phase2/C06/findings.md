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
