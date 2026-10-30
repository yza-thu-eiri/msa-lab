# P2-C06 Progress

## 2026-10-20 — 批准后的课程与状态上库准备

- 用户确认渐进扩展路线并授权提交推送；详细设计晋升到 `docs/learning/AI_INFRA_CURRICULUM.md`，
  新增长期导航，同步 P2 task/roadmap/交接、ownership 和 learner profile。
- CURRENT_STATE 收缩为当前 checkpoint、证据摘要、下一动作与边界；历史详表由现有
  playbook/findings/progress 保留。未关闭 C06 或激活 C07/P3。
- fetch 后确认远程无额外提交；本地从同一起点提交可运行 C06 状态
  `be81a97` (`feat: preserve C06 routing diagnostics`)。
  进程快照只匹配到 6007/6008 TensorBoard，未匹配训练/audit；非持续监控。
- 上库前完成 compileall、41 个 focused tests 和完整 71-test 回归；未运行新训练。
  runs/checkpoint 保持本地，本次不宣称为长跑产物备份。
- 已推送 `be81a97` 与 `4e4858e` 到 `origin/learn/phase2`；后续仅补充本发布记录。

## 2026-10-20 — AI Infra 合并设计审计

- 读取 DOCX 全文及仓库课程/所有权资料；核对 origin/main 长期路线。
- 查阅 LithOS、MPK、Event Tensor 和 lithos-metal 一手来源及 NVIDIA 硬件文档。
- 新增设计提案（后晋升为 `docs/learning/AI_INFRA_CURRICULUM.md`）：现状诊断、三路线比较、章节处置、
  P2–P5 推荐课程/最小实验/验收/工作量、深度地图、A6000 使用边界与文档迁移计划。
- 提案尚待审议；未修改正式课程 gate、当前 active chapter、learner-owned 源码或环境，
  未启动训练、切分支、commit 或 push。此前四层 C07 方案保留为现行合同和设计来源。

## 2026-10-20 — 后续课程重排

- 新增 `docs/learning/P2_TRAINING_TO_P3_PLAN.md`，定义 C06 收口、新 C07、多层最小实验、
  四层成本检查、no-warmup 公平性、收口条件与 P3 数值/训练回归交接。
- 同步 Phase 2 roadmap、C06 task card/plan、CURRENT_STATE、handoff 与 FlashAttention
  bridge 引用；修正顶层 C checklist 未勾选及 handoff 仍称 Coverage pending 的旧状态。
- 新 C07 为多层交互主题，区别于已退役的 CPT 章；不提前创建未来章 planning workspace。
- 本轮仅文档编辑，未修改 learner-owned 源码、运行训练或声明新实验成功。

## 2026-09-19 — Chapter activated; metric/data scope clarified

### Completed

- 从 C05 “能正确切 FULL/SPARSE” 转入 C06 “Router 是否真的学会”的训练效果问题。
- 冻结第一版最小 routing diagnostic：
  `Router Coverage`、`Oracle Coverage`、可选 `Router Efficiency`。
- 明确 Coverage 使用 Full Main causal probability；GQA 继续沿用 C04 的
  `mean(softmax per Q head)` 语义后再按 block 求和。
- 明确 Oracle 与 Router 使用相同 `total k + local 必选` 预算；Coverage scalar 不复刻
  C02 的 fixed-length metadata 处理。
- 明确现有 increment task 只适合 trainer sanity，不作为 routing-learning 主证据。
- 数据路线分阶段：C06 synthetic；C07 可选 WikiText/tokenizer；Gate 4 后 FineWeb/A4000；
  更晚 PG19/Gutenberg long-context。

### Evidence boundary

本轮只有设计与文档收敛，尚未新增 C06 Python 实现或 runtime evidence。不能声称 Coverage
实现、synthetic task、真实 routing learning 或 multi-layer promotion 已通过。

### Next action

继续 C06-A：只确认 GQA/block-mass/coverage 的最后几个 tensor 语义，然后进入最小代码设计。


## 2026-09-19 — C06 pre-implementation design frozen

### Newly confirmed

- Coverage 最终只 mean `visible_block_count > k` 的 sparse-active rows；early rows 因为预算
  足以覆盖全部可见 block，不应抬高 Router 指标。
- GQA 下一个 Hkv Router 共享一套 block_ids 给 G 个 Q heads；因此必须
  `softmax per head -> probability mean over G -> block mass`，Oracle 也只能共享选择。
- synthetic task 采用标准 associative-recall-style 受控 probe：一维 token 序列里随机放
  `Kx Vy`，靠近末尾放 `Q Kx`，目标预测 `Vy`；key/value/position 每样本随机。
- block 只作为 Router 的诊断坐标系：`relevant_block = key_pos // block_size`，不是数据的
  语义结构；第一版约束 key/query 跨至少两个 block。
- 第一版先只监督最终 retrieval target；local LM pattern 之后有真实需要再加。
- 默认模型结构利用现有两层配置：Layer 0 维持 Dense GQA，Layer 1 改为 MSA。Layer 0 负责
  让 value token 获得局部 K-V 上下文，Layer 1 的 Router/Main 再做远程 retrieval。
- Coverage 数学优先做独立 transparent helper；Main q/k 不向 trainer 大范围暴露，后续可由
  MSA attention 在 diagnostic 模式调用 helper，只返回 scalar aux。
- 跨阶段数据规划已另存 `main:docs/learning/LONG_TERM_ROADMAP.md`；当前 C06 不引入
  WikiText/tokenizer/FineWeb 主线。

### Evidence boundary

仍然没有 C06 Python 实现或 runtime evidence。上述都是已确认设计，不代表 Coverage、
synthetic task、FULL overfit 或 Router learning 已经运行通过。

### Next action

从 C06-A 正式开始实现：先写透明 Coverage/Oracle helper 与 hand-checkable tiny test；
通过后再进入 C06-B synthetic generator。
## 2026-10-09 — User-approved chapter redesign and C07 merger

Previous synthetic associative recall as mandatory C06 main task is superseded. The chapter now
starts from Tiny Shakespeare character-level next-token training, Dense baseline, then one selected
MSA layer (a single-layer Transformer is valid), Routing KL + Coverage, FULL→SPARSE, Router fault,
no-warmup, multi-layer smoke. Previous C07 Dense→MSA CPT folded into optional C06-F; WikiText
pipeline is not a new prerequisite. Updated contract, plan, handoff, state and cross-phase roadmap.

**Evidence boundary:** design/doc changes only; no new Python implementation or training runs
asserted. Next action C06-A corpus + Dense baseline.

## 2026-10-09 — Pre-Codex handoff prepared (first real-text baseline)

- Reviewed AGENTS.md and COACHING_PROTOCOL.md for learner-first local handoff routine.
- GPT design candidate: seq_len=128 for Dense char-level baseline; for a later MSA
  experiment block_size=16/top_k=2 gives 8 blocks and genuine top-k competition.
  These are starting settings, not experimental evidence or immutable contracts.
- First local Codex checkpoint limited to Tiny Shakespeare reproducible char-level data
  and original Dense TinyLM train/validation baseline. MSA integration, KL, Coverage,
  FULL/SPARSE switch and controlled experiments must not be prematurely implemented.
- End handoff with test outputs/data inspection/train+validation curves and known gaps;
  return to GPT for next design decision.

**Evidence boundary:** documentation only; no local download, baseline training or tests
observed in this session.

## 2026-10-12 — C06-A source cache and tokenizer/sampler sanity

### Completed

- Learner implemented and checked the character tokenizer and shifted random window sampler in
  `src/msa_lab/data/tiny_shakespeare.py`.
- Added a fixed Tiny Shakespeare URL, local-cache loader, and SHA-256 provenance pin. The root
  `.gitignore` uses `/data/`, so local corpus files are ignored without ignoring source modules
  named `data` below `src/`.
- Added a narrow mocked-cache test plus sampler reproducibility/shift test.

### Observed evidence

- `python -m pytest tests/test_tiny_shakespeare_data.py`: `2 passed`, exit code 0.
- First real source read created `data/tiny_shakespeare/input.txt`; two reads produced identical
  text. The checked raw SHA-256 is
  `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- Corpus inspection: 1,115,394 characters and 65 unique characters.
- A tokenizer round-trip containing a newline passed after replacing list display conversion with
  character concatenation.

### Evidence boundary / next action

These checks establish source provenance, character encode/decode, and local random next-token
window semantics. They do not establish train/validation partitioning, deterministic full
validation, engine integration, or Dense baseline trainability. Next: agree the minimal real-text
data/evaluation interface, then replace only the two synthetic producer consumers in engine/eval.

## 2026-10-13 — C06-A config plumbing

- Added optional `TrainConfig.corpus_path` and `train_fraction` (default `0.9`). They are part of
  exact-resume compatibility because they determine the real-text data stream.
- The trainer behavior has not changed yet: engine and eval still use the increment synthetic path
  until the learner implements the real-text split and deterministic validation producers.
- Observed narrow regression: `python -m pytest tests/test_config.py tests/test_warmup_mode.py`
  reported `12 passed`, exit code 0.

## 2026-10-13 — Learner-owned deterministic train/validation split

- Learner implemented `split_train_valid(token_ids, train_fraction)` using the fixed cut
  `int(L * train_fraction)` and contiguous prefix/suffix views.
- A hand-computable `[0..9]`, `0.6` fixture produced `[0..5]` and `[6..9]`; concatenation restored
  the original stream. The actual process exited 0.
- On the cached corpus with `0.9`: vocab size 65, total 1,115,394 tokens, train 1,003,854 tokens,
  valid 111,540 tokens, cut index 1,003,854. Concatenation and vocabulary-range assertions passed.
- `python -m pytest tests/test_tiny_shakespeare_data.py` reported `2 passed`, exit code 0.

### Next action

Learner implements the deterministic non-overlapping validation-window iterator over `valid_ids`.
It must emit ordinary `[B,T]` input/label batches, consume no generator, and account for every
usable held-out next-token target exactly once. Engine integration remains deferred.

## 2026-10-13 — C06-A real-text Dense integration and baseline evidence

### Completed integration

- Added `iter_validation_batches`: CPU generator yielding deterministic sequential non-overlapping
  `[B,T]` input/label batches; final batch may be smaller than configured `B`.
- Engine now keeps the increment path when `corpus_path is None`; a Tiny Shakespeare path otherwise
  loads the pinned cache, checks `model.vocab_size == tokenizer vocab`, samples train windows with
  the persistent CPU data generator, and scans only held-out windows for evaluation.
- Added token-weighted `evaluate_token_stream`; standalone `eval_cli` uses the same real-text path.
- Focused regression after integration: `tests/test_config.py`, `tests/test_tiny_shakespeare_data.py`
  and `tests/test_model_and_training.py` reported `15 passed`, exit code 0. The data suite later
  reported `3 passed`, exit code 0 after validation iterator coverage.

### Dense baseline run (observed)

```text
model:       Dense TinyCausalLM, vocab=65, max_seq_len=128,
             d_model=128, layers=2, Q heads=4, KV heads=2, d_ff=256
training:    seed=2026, CUDA bf16, batch=32, seq_len=128, AdamW lr=1e-3,
             no dropout, 500 steps, 2,048,000 train tokens
data:        pinned Tiny Shakespeare cache; train_fraction=0.9
validation:  deterministic non-overlap held-out scan, 111,488 label tokens every 100 steps
run output:  runs/c06_a_dense_baseline_500/
```

| step | train loss | valid loss |
|---:|---:|---:|
| 100 | 2.799328 | 2.839161 |
| 200 | 2.608856 | 2.622286 |
| 300 | 2.567548 | 2.570573 |
| 400 | 2.510901 | 2.542316 |
| 500 | 2.498796 | 2.503219 |

The 500-step run exited 0. Independent `eval_cli` on its final checkpoint returned the identical
logged validation loss `2.5032187701640254` and `eval_tokens=111488`.

### Reproducibility check / boundary

- A same-config, same-seed 500-step repeat had identical checkpoint data-generator and trainer
  states, but not a bitwise-identical CUDA bf16 loss trajectory or final weights. First logged
  difference was step 100; first tensor difference was `token_embedding.weight` with maximum
  absolute difference `0.00875788927`.
- This proves batch provenance, not bitwise CUDA execution determinism. No deterministic-kernel
  setting was added in C06-A.

### Stop point

The C06-A data and Dense baseline handoff evidence is now available. No MSA replacement, Routing
KL, Coverage, FULL/SPARSE switch, synthetic K/V task, or later-chapter feature was implemented.

## 2026-10-13 — Learner-operated Dense continuation prepared (not run)

- Added pre-clipping global gradient norm to step metrics so optimization health and clipping
  frequency can be observed together with train/validation loss.
- Added `configs/c06_a_dense_continue_5000.json`: resume the observed step-500 Dense checkpoint,
  run 4,500 additional steps, evaluate/log every 100 steps, and checkpoint every 500 steps.
- Focused model/config tests reported `12 passed`, exit code 0. The saved checkpoint and continuation
  config passed resume-compatibility validation (`500 + 4500 -> target global step 5000`).
- The continuation training was deliberately not started; the learner will run and monitor it.

## 2026-10-13 — Learner Dense run to step 5000; open-ended monitoring prepared

- Learner ran the prepared continuation through global step 5000. At step 5000, observed
  train loss `1.607476`, validation loss `1.789795`, and pre-clipping gradient norm `0.867732`;
  validation was still improving rather than showing a sustained overfitting reversal.
- Added caller-controlled unbounded training (`steps: null`). The CLI handles the first SIGINT or
  SIGTERM as a graceful stop request, exits after the current complete step, and writes the final
  checkpoint; a second interrupt remains a forced stop.
- Added TensorBoard `2.21.0` as a pinned dev dependency and standard scalar logging for train/valid
  loss, pre-clipping gradient norm, learning rate, step time, and token throughput. JSONL remains
  the auditable source log.
- Seeded the open-ended run's TensorBoard directory with 50 historical loss points covering steps
  100–5000 and 45 gradient-norm points covering steps 600–5000.
- Added `configs/c06_a_dense_until_stopped.json`, resuming from the learner's step-5000 checkpoint
  with no predetermined terminal step. At this 2026-10-13 checkpoint it had not been started; its
  later execution and closure are recorded in the 2026-10-16 entry below.
- Focused config/model tests reported `14 passed`; TensorBoard event write/read and local HTTP
  serving were both observed successful.

## 2026-10-16 — C06-A frozen; C06-B1 fairness plumbing frozen

### Dense open-ended run closed

- The previously prepared open-ended continuation was actually run and stopped safely at global
  step 320,716. The final checkpoint records 1,313,652,736 tokens and no trainer process remained
  active during the audit.
- The JSONL contains 3,157 validation points. The lowest observed validation loss was `1.630521` at
  step 27,200 (`train_loss=1.304114`). At step 320,700, train loss was `1.059066` while validation
  loss was `1.958195`, establishing a clear later overfit region.
- C06-A is now complete/frozen: the pinned corpus, tokenizer, shifted labels, deterministic split/data
  provenance, held-out token-weighted scan, Dense trainability and learning/overfit curve all have
  observed evidence.

### C06-B1 integration and fairness contract

- Added selectable one-layer MSA construction in `TinyCausalLM`, while leaving FFN, residual, head and
  non-selected Dense blocks unchanged.
- Added `build_model_from_dense_anchor`: Dense and MSA arms start from the same seeded Dense parameter
  state; MSA only adds deterministically initialized Index projections. Layer-0 and layer-1 replacement
  candidates receive identical Index initialization, and FULL-mode initial logits match Dense.
- Added exact Main/Index parameter partitioning, separately named AdamW groups, independent optional
  Index learning rate/clipping, and separate pre-clipping gradient-norm metrics.
- Wired FULL/SPARSE mode and `LM loss + lambda_kl * routing_kl` through the tiny trainer without
  reopening C01-C05 semantics.

### Observed verification

- Focused C06 suite: `18 passed`, exit code 0.
- Full repository suite: `56 passed`, exit code 0.

### Frozen boundary / next action

C06-B1 proves replacement architecture, initialization parity, parameter ownership and one-step
optimizer plumbing. It does not prove real-text MSA learning or Router quality. C06-B2 is next:
predeclare the first replacement layer, common run horizon/evaluation cadence and Routing-KL settings,
then run a real-text FULL experiment. Coverage/Oracle, sparse transition, Router fault, no-warmup and
multi-layer promotion remain unopened execution work.

## 2026-10-16 — C06-B2 monitoring landed; open-ended layer-1 run active

### Implementation

- Added explicit `scheduled`/`full_only` Main-mode policy. `scheduled` preserves C05 semantics;
  `full_only` never crosses into SPARSE and is part of exact-resume compatibility.
- Added held-out Routing-KL to synthetic and real-text evaluation. Real-text aggregation weights each
  batch scalar by its actual routing-row count, so the smaller final validation batch is not overweighted.
- Added Q/K Index gradient norms, Q/K parameter deltas, `main_mode_is_sparse` and semantic run phase.
- Extended TensorBoard with train/held-out Routing-KL, Q/K gradient/delta and control-mode panels.
- Added layer-1 CUDA smoke and open-ended configs. The long run uses 10,000-step checkpoints to avoid
  the storage amplification of the earlier 500-step Dense cadence.

### Observed evidence

- Focused config/mode/eval/training suite: `40 passed`, exit code 0.
- Full repository suite: `64 passed`, exit code 0.
- Ten-step CUDA bf16 smoke: exit code 0; every expected JSONL/TensorBoard tag was read back.
- Open-ended run launched at `runs/c06_b2_msa_layer1_full_until_stopped/`; TensorBoard 2.21.0 is serving
  its event stream at `http://127.0.0.1:6007/` because port 6006 was already occupied.
- Early live snapshot at step 4,300: validation LM loss `1.810844`, held-out Routing-KL `0.134237`,
  `main_mode_is_sparse=0`. This is monitoring evidence only, not B2 completion.

### Boundary

The training process remains active and caller-controlled. Do not mark B2 complete, stop the process,
or advance to Coverage/SPARSE without learner direction or a later explicit monitoring decision.

## 2026-10-16 — B2 live metric diagnosis through step 88,600

### Observed evidence

- Read the growing JSONL log without stopping training. The held-out LM point minimum is step 16,500
  / `1.629519`; its 11-point trailing-mean minimum is step 18,900. At step 88,600, held-out LM loss
  is `1.720013`, train minibatch LM loss is `1.218827`, and held-out Routing-KL is `0.331532`.
- Reconstructed full held-out teacher/student probabilities at checkpoints 10k, 20k, 40k and 70k.
  Reconstructed KL matched the logged checkpoint values; teacher entropy decreased while Index
  entropy increased slightly.
- Confirmed nonzero Q/K Index gradients and continuing parameter deltas. The Index optimizer path is
  active even though both train and held-out Routing-KL trend upward.

### Interpretation boundary

The run now exhibits the requested clear degradation shape: LM generalization has reversed and
Router-teacher mismatch continues to grow. This supports a tracking/mismatch diagnosis, not yet a
causal claim about sparse execution quality. No process was stopped, no checkpoint was promoted, and
C06-C Coverage/paired FULL-SPARSE work was not opened by this read-only diagnostic.

## 2026-10-16 — B2 open-ended run safely stopped at step 138,900

- Sent one graceful interrupt after learner agreement that the failure shape was sufficiently clear.
- Trainer finished the current step and saved
  `runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_final.pt`.
- Observed terminal record: 568,934,400 tokens, train LM `1.113983`, held-out LM `1.765531`, train
  Routing-KL `0.343362`, held-out Routing-KL `0.354593`.
- Verified the training PID exited. TensorBoard remains available for inspecting the completed run.

### Evidence boundary / next decision

The first B2 characterization run and its stop point are now frozen as observed evidence. The result
supports a two-timescale optimization hypothesis but does not isolate learning rate from moving-target
teacher drift or Index capacity. Do not launch a higher-Index-LR joint run until the learner chooses
the next controlled diagnostic.

## 2026-10-16 — B2.5 monitoring and frozen-Main smoke implemented

- Replaced TensorBoard scalar names/layout with question-ordered, direction-explicit tags.
- Added teacher/student entropy and top-1 mass diagnostics without modifying the frozen C04
  Routing-KL Reference.
- Added model-only checkpoint initialization, `index_lr_multiplier`, and Index-only parameter update
  policy with Main effective LR explicitly logged as zero.
- Observed focused `22 passed`, full suite `68 passed`, and a successful 10-step CUDA bf16 smoke.
- Verified by direct checkpoint tensor comparison that no Main tensor changed and both Index Q/K
  tensors changed. Read back every expected TensorBoard scalar tag from the smoke event file.

### Next action

Launch the open-ended `1×` baseline arm from the same step-20k source and serve the complete multiplier
sweep directory on TensorBoard port 6007. Do not interpret the 10-step decrease as the final LR result.

## 2026-10-16 — B2.5 frozen-Main `1×` baseline launched

- Launched the open-ended formal arm at
  `runs/c06_b25_frozen_main_lr_sweep/index_lr_1x/` from the B2 step-20,000 model state.
- Repointed TensorBoard port 6007 to the complete `c06_b25_frozen_main_lr_sweep` directory with a
  five-second reload interval. The backend exposed the formal run and all six required question-level
  metric groups.
- At the first inspected window (through approximately step 4,000), validation LM loss and teacher
  distribution statistics remained exactly stationary, Main effective LR remained zero, and Index
  effective LR remained `1e-3`. This is live evidence that the frozen-teacher contract is active.
- Held-out Routing-KL moved from `0.244965` at step 100 to a lowest observed `0.243972` at step 3,800,
  then `0.244612` at step 4,000. This small early fluctuation is not convergence or an LR verdict.

### Active boundary

The `1×` process remains active and caller-controlled. Do not stop it, promote a multiplier, or compare
`3×`/`10×` until the learner judges the curve sufficiently characterized. Every later arm must restart
from the same B2 step-20,000 source checkpoint.

## 2026-10-16 — `1×` stopped; fixed-batch `10×` overfit probe active

- Safely stopped the formal `1×` arm at step 84,509 and saved `checkpoint_final.pt` after its
  train/validation Routing-KL remained effectively flat despite nonzero gradients and increasing
  Q/K distance from the experiment start.
- Added an explicit fixed-training-batch diagnostic restricted to frozen-Main Index-only runs. It
  samples one batch once, repeats the same tensors every step, and logs
  `06_execution/training_batch_is_fixed=1`.
- Focused config/training tests passed 22 cases; the full repository suite passed 69 cases.
- Launched `fixed_batch_index_lr_10x` from the same B2 step-20,000 source with effective Index LR
  `1e-2`. By step 100, fixed-batch KL had fallen to `0.206498` while held-out KL had worsened to
  `0.281442`; around step 2,500 they were approximately `0.20524 / 0.28892`.

### Live interpretation boundary

The probe has already exposed local-batch overfitting, while its fixed-batch KL also appears to retain
a substantial nonzero floor. Keep the process caller-controlled until the learner has inspected the
TensorBoard curve; do not yet turn this early plateau into a final capacity theorem.

## 2026-10-16 — Fixed-batch probe stopped and diagnostic playbook frozen

- Safely stopped the `10×` fixed-batch probe at step 245,550 and saved its final checkpoint. The last
  logged train KL was `0.205184`; the last held-out KL was `0.288360`.
- The full run preserved the early shape rather than revealing late improvement: train KL minimum
  `0.204814` occurred at step 16,200, while held-out KL reached `0.289082` at step 6,200 and remained
  near `0.288`.
- Audited checkpoint norms rather than inferring norms from distance-to-start. Q/K Frobenius norms
  changed from `7.5885 / 4.8333` at the source to `30.5038 / 19.3708` at the final checkpoint. Both
  grew by roughly four times while their ratio stayed nearly constant; reciprocal Q/K scale drift is
  therefore not established.
- Reviewed Google SRE postmortem practice, MLflow run tracking, Google's ML Test Score and Rules of
  ML, plus lightweight community ML report templates. Adopted a minimal evidence-card format that
  links raw artifacts and separates observation, support, exclusion, non-proof and next discriminator.
- Added `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` with metric cards, all three C06
  training signatures, inference boundaries, a next-experiment order and two explicitly deferred
  deep studies.

### Next action

Add parameter/output geometry monitoring, then compare matched fixed-batch `1×`, `10×`, and a
`10× -> 1× -> 0.1×` refinement schedule from the identical source and batch. Capacity changes remain
deferred until this optimizer ambiguity is resolved.

## 2026-10-16 — Traceable investigation case log added

- Separated stable diagnostic rules from the chronological C06 reasoning trail. The playbook remains
  concise; the then-separate case log (now merged into `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`) reconstructs each observation, intervention,
  belief update and next decision.
- Indexed the four relevant run directories and SHA-256 hashes of their exact config snapshots.
- Recorded a provenance limitation rather than hiding it: manifests contain the base Git commit but
  not the dirty working-tree patch used by historical runs.
- Defined the future minimum traceability contract as commit, dirty state/patch hash, config hash,
  command/environment, data provenance, metrics and checkpoint.

## 调试笔记合并整理

- 按 learner 确认的颗粒度，将方法与案例合并为一篇 Router tracking 调查笔记。
- 原独立 case log 的内容迁入现有文件后移除；原始 run 数据未变。
- 模板保留试用状态；收回将下一实验顺序当成冻结合同的表述。
- 更正 Index head 布局、聚合指标平台不能推出函数不变、hash 不能恢复源码等解释。
- 本轮仅整理文档，未启动训练或修改算法。

## 调试笔记读者版重构与图表化

- 将正文从审计清单改写为异常、竞争假设、最小实验、证据和判断更新的连续调查叙事。
- 把系统背景、指标口径、run 账本和溯源限制移至附录，正文只保留推动诊断的内容。
- 从三份原始 `metrics.jsonl` 生成四张可复核图：联合训练分离、frozen-main 平台、
  fixed-batch 局部过拟合、KL 平台后的参数与梯度运动。
- 新增 `scripts/plot_router_training_diagnostic.py`；图表数字以 JSONL 为源，不依赖
  TensorBoard 的平滑或截图。
- 本轮未启动训练，也未修改模型或训练算法。

## Matched fixed-batch 1× LR control launched

- Reconstructed the historical R3 fixed batch from seed 2026 and current corpus/sampler. The
  post-sample CPU generator state exactly matches R3's final checkpoint, while input/label hashes are
  recorded in the diagnostic playbook and findings.
- Added `configs/c06_b25_fixed_batch_index_1x_until_stopped.json`. A recursive config comparison
  against R3 found exactly two differences: `index_lr_multiplier` (`10.0 -> 1.0`) and `run_dir`.
- Launched the open-ended R4 control in
  `runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x/`. Main remains frozen, effective Index
  LR is `1e-3`, fixed-batch mode is active, and TensorBoard continues serving the sweep on port 6007.
- Early points are operational evidence only; the predeclared question is whether the lower LR moves
  the fixed-batch train-KL floor below the frozen R3 minimum `0.204814`.
- Correction: the launch occurred before the learner confirmed how to watch, compare and stop the
  experiment. On request, it was gracefully stopped at step 20,273 and wrote `checkpoint_final.pt`.
  No training process remains. Treat this directory as a premature pre-run, not as an automatically
  accepted formal control; return to the design gate before launching anything else.

## 2026-10-16 — 平台后降 LR 与离线精度对照

- learner 授权 0.1× 续训与离线 FP32 对照；seed/缩小 batch 等本轮观察后决定。
- `prepare_router_lr_decay.py` 从 formal final 218,111 生成独立干预 checkpoint，保留模型、
  Adam moments/step、trainer state，仅调整 LR 与 scheduler LR 元数据；保存 source SHA。
- 修正 Index-only resume 配置校验及 fixed-batch 恢复后的首次采样位置；distance 起点取恢复权重。
- 配置与 exact-resume 回归共 20 项通过。新训练日志 step 219,880 实际 LR `1e-4`，
  fixed-batch/index-only 标志为 1，Main LR/grad 为零，train KL `0.2048289`。
- TensorBoard 6007 已读回新 run `fixed_batch_index_lr_0p1x_decay/tensorboard`，面板未增加。
- `audit_router_precision.py` 已完成，同一 Router 输入、teacher、batch hash，关闭 TF32，
  只改变 Index projection 精度。final bf16/FP32 重算 KL 为 `0.2046182 / 0.2045975`；
  100k→final 的 centered-logit 相对变化为 `0.5918% / 0.2486%`。
  JSON 保存于 formal run 的 `fixed_batch_precision_audit.json`；这不是 FP32 训练实验。

## 2026-10-19 — 完整 32 条池上的 rotating microbatch8

- 按 learner 确认，batch8 与 random Index seed3101 安全停止于 step 79,084 / 81,600；
  两条 run 均生成 `checkpoint_final.pt`，TensorBoard 证据保留。
- 新实验保留原 formal `32×128` fixed pool，input/label SHA-256 分别仍为
  `9ff67fd5ea917c125f43dfb94015b785fb83818680059230ac5221e5d059043a` 与
  `482aa4af2983c81694b082d528b17fe77bac68fdbd0c9762d3d472e3239dffb6`。
- 每步按 A/B/C/D 四个连续 `8×128` 子组轮转并立即 Adam 更新，不做 gradient accumulation；
  每 100 step 在当前参数上重算完整 32 条 Routing-KL。新增 TensorBoard tag
  `02_router_tracking/full_fixed_pool_kl_main_to_index`，它是本实验的主读数。
- 配置与训练 focused tests 共 23 passed；轮转单测观察组号 `0,1,0,1`，所有 step 均产生
  full-pool KL。正式 run 为 `fixed_pool32_microbatch8_index_lr_1x`，Main 冻结、Index LR 1e-3、
  新 Adam、B2 step-20k 起点，开放式人工观察停止。
- 启动读回：full-pool KL 从 step 100 的 `0.216165` 到 step 3000 的 `0.205090`；
  validation KL 同期从 `0.260798` 到 `0.287026`。现阶段只证明运行合同与早期轨迹。
- `log_every=20` 与四组轮转周期对齐，所以普通 train-batch KL 日志固定采到 D 组；
  不用它代表完整 32 条，跨实验判断以 low-frequency full-pool KL 为准。
- 周末持续运行后，截至约 240k optimizer steps（约 60k pool passes），末尾 20k steps 的
  full-pool KL 均值为 `0.2048154`，formal batch32 `1×` 对应末段为 `0.2047993`；未突破平台。
- 同 checkpoint 离线逐组重算显示 formal final 与 rotating 240k 的 A/B/C/D 平均分别为
  `0.2047151 / 0.2047909`。A 略恶化、C 略改善，B/D 基本不变；完整池没有净收益。
- learner 确认收口后，通过首个 SIGTERM 请求安全停止；训练完成当前 step，在 step 378,000
  写出 `checkpoint_final.pt` 并退出。最终末尾 20k full-pool KL mean/std 为
  `0.2047953 / 0.0000340`，最后一个 validation KL 为 `0.2880089`。
- B2.5 现按“常规优化路径排查完成、唯一架构根因未定”冻结。下一 checkpoint 转入 C06-C
  的 Coverage/Oracle 与同 checkpoint paired FULL/SPARSE 设计；暂不直接启动扩维实验。

## 2026-10-19 — C 前补充 layer-position matched control

- 核对后确认所有 B2/B2.5 真实训练均为 layer 1；layer 0 只有 construction/parity tests。
- 新增 layer-0 smoke/open-ended config。正式配置相对 layer 1 只改变 `msa_layer_id` 与 run
  directory；Index 初始化、初始 FULL logits 和首批数据 provenance 已核对一致。
- 10-step CUDA bf16 smoke exit 0。正式 run `c06_b2_msa_layer0_full_until_stopped` 已启动；
  TensorBoard 6007 改为 `layer0/layer1` 并排视图，HTTP 检查通过。
- step 900 早期读数：held-out LM `2.27194 / 2.26228`，held-out Routing-KL
  `0.23825 / 0.05623`（layer0/layer1）。继续观察，不把早期差异写成收敛结论。
- 曲线随后交叉：step 5k/10k/17.5k 的 held-out KL，layer0/layer1 分别为
  `0.13557/0.15157`、`0.10916/0.19967`、`0.09480/0.23606`。layer0 从较差初值持续改善，
  layer1 则从近乎对齐逐渐落后于 moving teacher；训练仍开放，等待 learner 共同观察。
- step 50k matched readout：held-out KL `0.06836 / 0.29597`，held-out LM
  `1.66587 / 1.65656`。离线补算 layer1 分布统计后，teacher/student entropy 为
  `1.6097 / 1.9009`；layer0 为 `1.0341 / 1.0996`。layer0 teacher 更尖却更容易拟合。
- 同 checkpoint 的 GQA head disagreement：layer0/layer1 head-JS `0.2562 / 0.3605`，两个
  Q heads top-1 一致率 `43.99% / 22.64%`。这支持 layer1 probability-mean teacher 更异质、
  单个 group-level Index 分布更难拟合的解释；尚不作为唯一根因。

## 2026-10-19 — C06-C 评判标准候选稿

- 在 active task card 中补齐 selection -> local output -> LM consequence 的评判链。
- 预声明 FULL / ORACLE-SPARSE / ROUTER-SPARSE / FAULT-SPARSE 四个概念 arm，用 paired held-out
  evaluation 拆开 sparse budget、Router selection 与 task sensitivity。
- 主 selection 读数定为 Coverage Regret；top-k overlap、KL、entropy、参数/梯度统计降为解释项。
- 候选 checkpoint 为 layer0/layer1 matched 20k 与 50k；待 learner review 后冻结。
- 本轮只更新设计/规划文档；没有实现 Coverage、修改 learner-owned 核心源码或启动新训练。
- learner review 后进一步收缩首轮范围：核心面板只保留 KL、Attention Mass Loss、output
  relative RMS 与 paired NTP loss gap；Oracle/Fault 改为发现功能损失后的归因步骤。

## 2026-10-19 — 停止 layer0 并完成历史 paired audit

- 对 layer0 open-ended run 发送一次 SIGTERM；训练在完整 step `1,294,300` 后退出并写出
  `checkpoint_final.pt`。TensorBoard 历史保留。
- 新增透明 `routing_attention_mass_rows_gqa` 与手算 fixture；相关 compile/test 通过。
- 新增 `scripts/audit_sparse_functional_metrics.py`，只读回放 matched layer0/layer1 20k/50k，
  每个 checkpoint 在相同 held-out stream 上运行 FULL 与 ROUTER-SPARSE。
- 完整扫描生成四条记录；Coverage + Mass Loss 恒等式、token/row counts 和 event files 已核对。
- `tests/test_routing_diagnostics.py tests/test_msa_tiny_lm_training.py`: `8 passed`。
- TensorBoard 分成两个稳定服务：6007 保留训练 layer0/layer1，6008 展示 paired audit
  layer0/layer1；两者经等待后均返回 HTTP 200。当前不启动新训练，下一步与 learner 逐项分析原始表。

## 2026-10-19 — layer1 单层逐节点传播审计

- 按 learner 要求冻结切换与多层工作，只分析固定 layer1。
- 新增 `scripts/audit_single_layer_propagation.py`，对 20k/50k 完整 held-out sparse-active
  positions 采集九个 paired 节点，并计算 FFN delta cosine、block/residual delta ratio、最终
  output KL/top1/true-token log-prob/NTP gap。
- 运行时验证 block input/LN1 在 FULL/SPARSE 间 exact equal；attention delta 与 post-residual
  delta RMS 相等；true-token log-prob delta 与 NTP gap 符号相反且数值一致。
- 两个 checkpoint 均完成，JSON 与 TensorBoard event 已写出；6008 HTTP 检查通过。
- 本轮未启动训练、未修改模型 forward 或训练语义。

## 2026-10-19 — layer1-50k 逐 token 数据交付

- 新增 `scripts/audit_layer1_token_effects.py`，完整重放 FULL/ROUTER-SPARSE 并导出 38 列、
  83,616 行 sparse-active token 数据。
- 首次启动因直接执行脚本无法导入 `scripts.*` 而在模型计算前退出；将小型 autocast helper
  局部化后成功完成，没有复用失败动作或改变统计定义。
- 生成 25MB CSV、11KB summary JSON 与 `layer1_token_effects` TensorBoard histograms。
- CSV 行列、计数闭合、aggregate parity 和 NTP decomposition identity 均通过；focused tests
  `8 passed`，`git diff --check` 通过。
- 6008 现服务 layer0/layer1 aggregate、layer1 propagation 与 layer1 token effects，稳定 HTTP 200。
- 按 learner 明确要求，本轮只交付计算数据，不代做统计解释，也不启动新实验。

## 2026-10-19 — 单层 token effect 解释写入调查正文

- 与 learner 沿 Mass Loss -> attention/block/final norm -> centered logits -> token NTP 的因果链
  共同解释逐 token 数据，并将已确认判断写入 Router 调查笔记第 15 节。
- 新增 `scripts/plot_layer1_token_effects.py`，只读取冻结 CSV/summary，生成正文图
  `06_layer1_token_effect_chain.png`；图中同时展示节点 relative RMS 分位数、NTP-gap 主体分布
  与 FULL->SPARSE correctness 迁移。
- 明确记录：absolute delta 没有消失，relative delta 经 residual 被稀释后仍传到 centered logits；
  中间误差幅度与 signed token NTP gap 的 rank correlation 很弱，任务后果集中在尾部。
- 下一步仍是固定 checkpoint 的离线 cohort 分析，不启动训练、Oracle/Fault、扩维或多层切换。

## 2026-10-19 — 四类 token cohort 离线分析

- 在读取结果前冻结 A/B 的 population quantile 阈值以及 C/D correctness transition 定义；四组
  允许重叠并保存逐行 membership/provenance。
- 新增 `scripts/analyze_layer1_token_cohorts.py`，从既有 83,616 行 CSV 生成 summary JSON、
  compact table CSV、membership CSV 与报告图 `07_layer1_token_cohorts.png`。
- 核对每组 NTP 恒等式、成员计数、sign/outcome counts；membership 为 83,616 行，compact table
  为全体基线加四个 cohort。
- 首次 categorical enrichment 把 `True/False` 字符串按整数解析而退出；显式布尔解析后从未变的
  source CSV 成功重建所有产物，错误已记录在 task plan。
- 将聚合观察与边界写入调查笔记第 16 节。下一步才回放固定个案并增加 vocabulary competitor/
  margin，不启动训练或 Oracle/Fault。

## 2026-10-19 — 58 个异常 correctness/NTP 翻转回放

- 预声明并完整回放 30 个 C/NLL-improved 与 28 个 D/NLL-worsened 样本；普通 C/D 分别固定取
  signed-gap 中位数最近的 8 个作为对照，没有按文本或 logits 后选案例。
- 新增 `scripts/audit_layer1_odd_flips.py`，保存上下文、top-5 vocabulary、target/max-other/
  residual probability mass、margin、entropy 与原 sparse-support 字段；生成 JSON/CSV/casebook。
- 首次 strict-margin invariant 因 exact zero-margin ties 退出且未写 artifact；将正确合同改为
  nonnegative->nonpositive / nonpositive->nonnegative，并显式计数 strict crossing 与 tie 后完成。
- 新增 `scripts/plot_layer1_odd_flips.py` 与报告图 08，直观对照 odd/ordinary C/D 的 probability
  mass flow。调查笔记第 17 节记录机制、bf16 tie 边界与停止深入 token 考古的理由。
- 本轮仅固定 checkpoint no-grad replay；没有训练、optimizer step、Oracle/Fault 或模型修改。

## Formal matched fixed-batch 1× control started after design confirmation

- Learner confirmed the single-variable question, existing TensorBoard panel set, staged observation
  windows and sustained-window comparison rule. No new geometry/optimizer metrics were added.
- Started a clean run at `fixed_batch_index_lr_1x_formal`; it does not resume or append to the
  premature pre-run.
- Startup readback at step 100 showed effective Index LR `1e-3`, multiplier `1`, Main LR/gradient 0,
  fixed-batch and Index-only flags 1, source step 20,000 and FULL mode. Frozen train/validation LM
  losses remained `1.330803 / 1.653876`. This proves the launch contract, not convergence.
- At learner-requested inspection near step 56.7k, compared consecutive 5k checkpoints rather than
  inferring update cessation from distance-to-start. The latter was visually flattening, but the
  50k→55k Q/K changes remained about `2.88% / 3.06%` of parameter norm. Training continued.
- At a second inspection near step 140k, the formal `1×` last-20k and last-50k train-KL slopes were
  effectively zero. Its sustained mean is slightly lower and less noisy than `10×`, but both remain
  in the same approximately `0.205` fitting-floor regime. No stop was issued without learner approval.
- After learner authorization, safely stopped the formal run at step 218,111 and saved its final
  checkpoint. Added and ran `scripts/audit_router_checkpoint_function.py` on six checkpoints using
  the exact fixed batch. The generated JSON and report figure expose the parameter→`M_h`→logit→
  probability→row-KL chain; no new training was launched.

## 2026-10-19 — Mass-Oracle 选择上界与 16 个 mismatch 定向重放

- 新增 `scripts/audit_layer1_oracle_selection.py`：在 layer1 step-50k 的完整 held-out
  sparse-active population 上，从 FULL Main probability 构造同 `top_k=2`、local 必选的
  mass-Oracle，输出 Router/Oracle support overlap、Coverage 与 regret。
- Oracle Coverage 在全部 `167,232` 个 `[token,Hkv]` rows 上均不小于 Router Coverage；全体
  non-local exact match 为 `94.449%`，两组同时 exact 为 `89.638%`。
- 新增 `scripts/replay_layer1_oracle_mismatches.py`，只重放 58 个 odd flips 中 support 不同的
  16 个 token；其余 42 个因两个 group support identical 而不做冗余 Oracle forward。
- 16 个 Router replay 的 NTP gap 与既有冻结 token CSV 最大绝对误差为 `4.96e-9`；两个脚本
  均通过 `py_compile`，两个 JSON 产物均重新解析成功。
- 原始 JSON/CSV、口径、汇总与解释边界已写入 Router 调查笔记第 18 节。本轮无训练、无
  optimizer step、无 checkpoint 修改。
- Learner 确认这一分析支线已足够深入。C06-C 单层解释在此收口；label-leaking NTP-Oracle
  不作为进入下一阶段的前置条件，Fault control 仍保留给 C06-E1。

## 2026-10-21 — Attention block morphology 离线审计

- 新增 `scripts/audit_attention_block_morphology.py`：hook 固定 checkpoint 的 Main Q/K，以 FP32
  重建 causal FULL attention group teacher，并导出 local、peak-selected nonlocal、
  total-selected nonlocal 三类 block 的 absolute/length-normalized `N_eff`。
- 新增 `scripts/plot_attention_block_morphology.py`：只读 summary JSON，使用仓库已有 PIL 依赖
  生成 absolute N_eff、normalized N_eff 与 peak/total block identity 三联图；未安装新依赖。
- `py_compile` exit 0；单 batch smoke 生成 `6,144` 个 group rows，全部 invariant 通过。
- 完整 scan exit 0：28 batches、871 windows、167,232 group rows；和既有 83,616-row token
  audit 身份精确匹配，group probability 最大归一化误差 `2.38e-7`。
- 完整 scan 重复运行 exit 0；两次 JSON SHA-256 均为 `41c9ea4d...c680`，CSV 均为
  `fae9dcf4...75cf`。这验证相同环境/输入下 artifact byte-level 稳定。
- 本轮没有训练、optimizer step、checkpoint 修改、selection 修改、Coverage 或 NLL 计算。
  数据解释与是否追加 per-head attribution 留给 learner review。

## 2026-10-21 — Recency ranking follow-up

- 新增 `scripts/audit_attention_recency_ranking.py`，复用同一 FULL group teacher，取消
  forced-local 约束后分别计算 local 的 block-Peak / block-Total stable rank。
- 完整 held-out scan exit 0，生成 167,232-row CSV 与 summary JSON；概率归一化、rank 范围、
  公式行数与既有 token audit 行身份检查通过。
- 统计只回答 local 在 unforced top-2 中的位置；没有改 selection Reference、没有执行 sparse
  forward、Coverage/NLL 或训练。

## 2026-10-21 — Forced-local counterfactual（已完成）

- 冻结三臂离线回放：FULL、当前 forced-local Index support、相同 Midx 的 unforced top-2；
  advantage 统一为正数表示 forced 更好，并区分 Coverage 的 higher-is-better 减法方向。
- 新增 `scripts/audit_forced_local_counterfactual.py`；1-batch gathered smoke exit 0，所有
  support/unchanged-output invariants 通过。
- 已冻结 masked-dense Oracle 与 gathered Reference 的 11 个 parity tests 通过。相同 smoke 上
  两种 execution 的逐 token `ΔAttention/ΔBlock/ΔNLL` exact equal；因此完整离线回放改用
  masked-dense Oracle，避免透明 gathered Python 三重循环的无关耗时。
- 第一次完整 masked-dense scan 完成计算和 JSON 汇总后，在逐行 CSV 写出期间进程收到
  `SIGSEGV`（exit 139），无 Python traceback。JSON 显示 28 batches/871 windows 全部完成且
  invariants 通过，但 group CSV 仅写出 `142,604/167,232` 行，token CSV 未生成，二者不得视为
  formal row artifact。
- 下一尝试不原样重复：CSV 收缩为唯一有机制信息的 changed group rows 与 affected tokens，
  每 batch 打印进度；完整 population 的全局/offset 聚合仍保留在 JSON。
- 收缩导出后的首次 `py_compile` 在计算前发现 `row_exports` 缺少 dictionary key；已补为
  `summary`，没有启动 GPU forward 或覆盖 formal artifact。
- 修正后完整 28-batch/871-window scan exit 0；83,616 token 与既有 token audit 身份 exact
  match，未变化 support 的 forced/unforced attention、block、logits 均 exact equal。
- formal 导出为 5,215 changed group rows、4,681 affected tokens、完整 JSON 聚合；新增
  `scripts/analyze_forced_local_counterfactual.py` 将 group Coverage 汇合到 token identity，生成
  三层 winner transition、逐 offset summary 与 progression 图。
- 首次中断产生的 142,604-row 不完整 `_by_group_row.csv` 已明确删除；formal changed/affected/
  progression CSV 行数分别为 `5,215 / 4,681 / 4,681`，所有 close checks 通过。
- `py_compile`、`git diff --check` exit 0；gathered/masked semantic parity tests `11 passed`。
  本轮未修改冻结 Reference、selection 语义或 checkpoint，也未启动训练。

## 2026-10-22 — 破案过程沉淀与课程 gate 更新

- 将 block morphology、recency ranking、forced/unforced counterfactual 及其与既有 B2/B2.5、
  paired propagation、token cohort、mass-Oracle 的关系写入 Router 调查笔记第 19–22 节。
- 在笔记顶部增加按主体组织的调查地图，主顺序固定为：学习性排查 → 功能后果 → selection
  attribution → support policy → 当前决策。
- 根据已有自然敏感性与合法 support 反事实，legal non-local fault 从 C06 required gate 降为
  optional stress probe；同步更新 CURRENT_STATE、active task、handoff、P2→P3 计划与课程索引。
- 本轮只改文档；没有训练、fault 注入、checkpoint/Reference/source 修改，也没有 commit/push。

## 2026-10-22 — C06-D 分叉准备启动

- 冻结“准备但不启动”边界：正式 FULL/SPARSE `+100/+1k/+5k` 续训仍需 learner 再确认。
- 新增 `scripts/prepare_c06_d_switch.py`，从 layer1 step-20k source 生成显式 SPARSE policy
  intervention checkpoint；没有改 source，也没有放宽普通 exact-resume 校验。
- 准备脚本逐项 exact 比较模型、Adam、scheduler、scaler、trainer、global RNG 和 data-generator
  state；FULL/SPARSE config 均通过原有 resume compatibility 检查，run directories 独立。
- source SHA-256 为 `46c0cdc8...2140ce`，SPARSE intervention SHA-256 为
  `eb890afe...8ae7`；preparation manifest 状态为 `prepared_not_started`。
- 新增两个正式但尚未启动的 config，均每 100 step log/eval/checkpoint；FULL 直接 exact resume
  source，SPARSE 从 intervention checkpoint 在 global step 20,000 进入 scheduled sparse。
- 新增 review checkpoint 离线审计脚本：同权重 FULL/SPARSE NTP、full-/selected-support KL、
  step-20k support churn、BF16/FP32 support disagreement 与 nonlocal boundary margin。
- 两个脚本 `py_compile` exit 0；准备脚本 exit 0。尚未创建正式 run directory 或 optimizer step。
- readiness audit 在 source checkpoint 上完成一批 CUDA replay并写出 JSON/TensorBoard；固定 probe
  的 BF16/FP32 support disagreement 为 `0.00146484375`，step-20k baseline churn 正确为 0。
- focused config/warmup/resume/training tests 共 45 项通过（exit 0）。随后在临时目录各执行一个
  CUDA optimizer step：FULL/SPARSE mode、global step、tokens、LR、resume source 与共同
  data-generator state 全部符合合同；临时目录自动清理，正式 run 未启动。
- 当前完整仓库回归 71 项通过（exit 0）。修正 audit 的实际 processed-batch 账本后，又对
  SPARSE intervention checkpoint 完成 1-batch CUDA replay（exit 0）；数值与 source replay
  完全一致，证明 intervention 只改变恢复后的 mode 合同，没有改变 step-20k 函数。
- 正式第一阶段冻结为 FULL/SPARSE 各 `steps=100`，而不是 open-ended run。最终 config diff 只有
  `main_mode_policy`、`warmup_steps`、独立 `run_dir` 和对应 `resume_from`；step-20k 首 mode
  readback 为 FULL/SPARSE。两个 formal run directory 均不存在，状态已更新为等待 learner 启动。
- 最终 preflight 再次核对 source/intervention SHA、两个 resume contract、manifest
  `prepared_not_started`、正式目录不存在、无 C06-D trainer 进程；`git diff --check` exit 0。
  准备阶段完成，停止在 learner launch gate；未 commit/push。

## 2026-10-22 — C06-D Stage-100 正式执行与审计

- learner 授权启动后，preflight 确认无其他 compute process、正式目录不存在、source/intervention
  manifest 与 SHA 未变；在单张 RTX A4000 上先 FULL 后 SPARSE 串行运行，各 100 steps。
- FULL 于 step 20,100 正常退出，末训练 batch loss `1.3407633`；SPARSE 于 step 20,100 正常退出，
  末训练 batch loss `1.3428493`。两者均为 `82,329,600` tokens，终点 data-generator state 一致。
- 两份 checkpoint 的完整 paired audit 均 exit 0，各处理 28 batches / 111,488 held-out tokens；
  结果保存在 `runs/c06_d_review_stage100/`。SPARSE-trained endpoint 在共同 full 与 sparse execution
  下均低于 FULL control，且 execution gap 从 `0.013903` 缩至 `0.004663`。
- TensorBoard 在独立端口启动并经 HTTP 200 检查。逐 event/tag 读回确认 FULL/SPARSE 每个 scalar
  均只有 step 20,100 一个点，因为 stage-100 config 的 log/eval cadence 都是 100；不是数据丢失。
- 当前停止在 learner review gate；没有准备或启动 `+900`，也没有改 frozen Reference。

## 2026-10-22 — C06-D 5-step support 轨迹准备

- learner 选择从共同 step-20k 重新运行 100 steps，并每 5 step 采样，以区分 endpoint 漂移与
  `A→B→A` 式 support 反复切换；该实验不是从 step 20,100 继续的 `+900`。
- 新增独立 FULL/SPARSE trajectory config；相对已完成的 stage-100 config 只改变
  `log_every=5`、`checkpoint_every=5` 和 `run_dir`，`eval_every=100` 保持不变。
- 新增只读 `scripts/audit_c06_d_support_trajectory.py`，在固定 probe 上跨 checkpoint 计算相对
  起点/相邻 churn、ABA flip-back、回到 baseline、累计 transition、BF16/FP32 disagreement 和
  boundary margin；未修改 trainer、模型或 frozen Reference。
- 两份 config 的 exact-resume compatibility 通过；脚本 `py_compile` 与 `git diff --check` exit 0。
  用已有单 endpoint checkpoint 完成 consumer smoke（exit 0）；重算 endpoint churn 与既有 audit
  精确一致，JSON/CSV/TensorBoard 临时产物可解析。正式训练尚未启动，下一步做 GPU/process/目录
  preflight 后按 FULL→SPARSE 串行启动。

## 2026-10-22 — C06-D 5-step support 轨迹完成

- preflight 后在单张 A4000 上从共同 step-20k 重新顺序运行 FULL/SPARSE 各 100 steps；两支均
  正常到 step 20,100，保存 20 个 5-step checkpoint 与 20 个 JSONL/TensorBoard points，终点
  data-generator state exact equal。没有启动 `+900`。
- support consumer 对 baseline + 两支各 20 个 checkpoint 的同一 fixed probe 做只读重放，生成
  起点 churn、相邻 churn、ABA flip-back、累计 transition、BF16/FP32 disagreement 与 margin。
- 累计 ABA unique rows 为 FULL `359/6144`、SPARSE `288/6144`；至少两次 transition 为
  `468/6144` 与 `407/6144`。SPARSE endpoint drift 较大但 temporal transition/ABA 较低，未见
  sparse switch 放大震荡。
- 累计统计补丁后的两次启动出现瞬时 native exit 139；最小 CUDA allocation 和单 checkpoint
  probe 均 exit 0。第三次使用 faulthandler、新输出、无 writer 的隔离运行完整 exit 0；v1/v2
  共有字段逐点 exact，随后晋升 v2 并单独写出 TensorBoard。错误与处置已记录在 task plan。
- TensorBoard 6009 保持 HTTP 200；`TRAJ5_FULL`、`TRAJ5_SPARSE` 和
  `TRAJ5_SUPPORT/{full,sparse}` 均可查看。正式 support event 每 tag 20 points 已读回。

## 2026-10-23 — C06 learner review and closure

- learner review 了 endpoint 与 5-step trajectory，并确认以“是否存在阻止继续推进的病态切换”
  作为本章结束问题；不再把穷尽 loss/support/gradient 分解当作完成条件。
- 结论冻结为：当前单层 FULL→SPARSE 有小的初始 approximation cost，100-step 内出现适应；
  未观察到训练发散、execution gap 扩大、SPARSE 放大 support ABA 或 BF16 主导失稳。
- `+900`、逐 token loss decomposition、layer0 gradient microscopy 均未启动。它们与 BF16 全
  FP32 replay、forced-local 深模型复验、legal fault、Router 参数化研究一起按触发条件登记，
  不作为当前 backlog。
- C06 单层闭环由 learner 确认关闭；下一动作切到 C07 多层 mode/interface design gate。
- 本轮为文档收口与章节交接，没有修改 learner-owned source、冻结 Reference、checkpoint，
  没有启动训练、commit 或 push。
