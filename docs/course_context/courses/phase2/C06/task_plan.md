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
active: P2-C06 closure complete
design: real-text single-layer contract closed at the actual-switch decision boundary
implementation: C06-A/B1 and diagnostic tooling preserved; frozen References unchanged
evidence: A-C attribution plus D stage-100/trajectory5 switch evidence reviewed
next: activate P2-C07 minimal two-layer interaction design; do not auto-launch +900
```

## 2026-10-23 — C06 decision boundary and closure

本章回答的决策问题是：在当前两层 tiny LM 中把 layer1 从 FULL 切到 SPARSE，是否出现足以
阻止课程继续的病态行为。停止条件由这个问题决定，而不是由“是否还能继续拆指标”决定。

- [x] 训练未发散，短程实际模式 held-out gap 为 `+0.000680`。
- [x] SPARSE-trained endpoint 的同权重 FULL/SPARSE execution gap 从 FULL-control endpoint 的
      `+0.013903` 缩至 `+0.004663`，表明权重在适应 sparse execution。
- [x] SPARSE endpoint support drift 较大，但累计 transition/ABA 低于 FULL control；当前证据
      不支持 sparse feedback 放大切换震荡。
- [x] BF16/FP32 support disagreement 很小；BF16 仍是低-margin 离散边界的候选机制，但不是
      当前训练失稳的主导证据。
- [x] checkpoint、data cursor、mode、优化器状态和 paired held-out replay 均可审计。
- [x] learner 确认不再用逐 token loss、layer0 梯度显微分析或 `+900` 延长作为 C06 关闭前置。

因此 C06 在“存在小且可适应的稀疏化代价，未见阻塞性病态行为”处关闭。这里没有证明长期
SPARSE 优于 FULL、四层同步切换安全、长上下文能力或 kernel 性能；这些不属于本章结论。

### 条件性重开入口（不是当前待办）

| 入口 | 只有何时重开 | 首个最小读数 |
|---|---|---|
| NTP loss 细分 | 后续出现有意义的 overall/active loss spike，聚合均值无法定位 | 同权重逐 token NLL delta；all-visible/sparse-active；target-logit 与 logsumexp 分解 |
| 非切换层冲击 | C07/R 中出现上游层漂移、梯度异常或后层输入失稳 | 公共 checkpoint/同 batch 的 `dL/dh`、参数梯度 cosine/relative RMS，并与自然 batch 波动比较 |
| 更长单层适应 | `+100` 结论与 C07 或真实 kernel 回归相矛盾 | 先说明新增窗口要区分的假设，再决定是否恢复 `+900` |
| BF16 完整反事实 | correctness flip 或 support churn 在低 margin population 集中并影响决策 | 固定权重 FP32 logits+selection replay，不只重算 Index score |
| forced-local policy | 更深模型或 sparse-trained checkpoint 显示周期性 boundary hole | 同预算 forced/unforced paired replay；不先改冻结 Reference |
| legal Router fault | 自然 mismatch 与真实切换结果矛盾，或需要校准 corruption severity | 保持 causal/local/budget 合法的单变量 support corruption |
| Router 参数化/LR/seed | 功能性 selection regret 成为真实下游瓶颈 | 先复现功能 gap，再选择一个单变量，不因 KL 平台自动重开 |

这些入口保留诊断路线，但没有任何一项自动阻塞 C07/P3。

## 2026-10-22 — C06-D 启动前准备（正式训练须 learner 再确认）

目标：把 layer1 step-20k 共同状态准备成可审计的 FULL/SPARSE 双分支，完成配置、最小 plumbing、
固定 probe 监控和短 smoke；本阶段不得启动正式 `+100/+1k/+5k` 续训。

- [x] 审计 checkpoint 内容、resume facts、policy/schedule 和训练入口，确认哪些状态可原样恢复。
- [x] 冻结单变量合同：FULL control 与 SPARSE branch 只允许 Main mode 不同；第一轮保持 forced-local。
- [x] 设计并实现最小切换监控：实际 NTP、低频同权重 FULL、full/selected-support KL，以及
      固定 probe 的第 k/k+1 block-score margin 与 support churn；不把 vocabulary tie 混入其中。
- [x] 准备两个独立 run config/目录和启动命令，验证来源 checkpoint/hash、future data cursor、
      optimizer/RNG/global-step/LR 一致，policy 差异显式可读。
- [x] 运行 CPU/最窄测试与短 CUDA smoke；确认不会写入正式 run 目录或越过正式启动边界。
- [x] 更新 findings/progress、启动前 readback 与人工观察清单，然后通知 learner 决定是否启动。

停止边界：任何 smoke 只验证状态与指标接线，不作为训练趋势证据；不自动进入正式分支。

### Stage-100 启动与 readback 清单

单卡 A4000 不并发两个分支。learner 确认后，先 FULL、后 SPARSE，各自自动运行 100 step 并退出：

```bash
.venv/bin/python -m msa_lab.training.cli \
  --config configs/c06_d_layer1_full_control_stage100.json

.venv/bin/python -m msa_lab.training.cli \
  --config configs/c06_d_layer1_sparse_switch_stage100.json
```

启动前必须再次确认：GPU 占用可接受、无同名训练进程、两个 formal run directory 均不存在、
preparation manifest 仍为 `prepared_not_started`，source/intervention SHA 与本节记录一致。

每条 run 完成后先读取 `metrics.jsonl` 最后一行与 `checkpoint_step_20100.pt`：global step、tokens、
phase、`main_mode_is_sparse`、两组 LR、resume source 和 checkpoint state 必须符合合同。两条都完成
后再运行：

```bash
.venv/bin/python scripts/audit_c06_d_switch_checkpoint.py \
  --checkpoint runs/c06_d_layer1_full_control_stage100/checkpoint_step_20100.pt \
  --output runs/c06_d_review_stage100/full_checkpoint_audit.json \
  --tensorboard-dir runs/c06_d_review_stage100/tensorboard/full

.venv/bin/python scripts/audit_c06_d_switch_checkpoint.py \
  --checkpoint runs/c06_d_layer1_sparse_switch_stage100/checkpoint_step_20100.pt \
  --output runs/c06_d_review_stage100/sparse_checkpoint_audit.json \
  --tensorboard-dir runs/c06_d_review_stage100/tensorboard/sparse
```

到这里停止并共同 review；不自动准备或启动 `+900`。若出现 non-finite、mode/readback 不符、
data provenance 不一致或 checkpoint 缺失，立即停止当前阶段，不用另一分支“补齐”表面结果。

### Stage-100 执行结果（2026-10-22）

- [x] 单卡顺序完成 FULL control 与 SPARSE branch，各自从 step 20,000 到 20,100。
- [x] checkpoint readback：两支均为 `tokens_seen=82,329,600`，phase 分别为
      `msa_full` / `msa_sparse`，终点 data-generator state 一致。
- [x] 在同一 28-batch / 111,488-token held-out stream 上完成两份 paired audit。
- [x] 固定 probe 保存 support churn、BF16/FP32 disagreement 与 boundary margin。
- [x] 核实 TensorBoard 每个 scalar 每支只有 step 20,100 一个点：`steps=100` 且
      `log_every=eval_every=100`；这是 endpoint gate，不足以观察切换震荡。
- [x] learner 共同 review 后选择 5-step 短轨迹，并在 2026-10-23 确认不启动 `+900`。

停止边界继续有效：本轮未启动 `+900`，不得由 endpoint support churn 推断时间上的反复震荡。

### 5-step support 轨迹实验（2026-10-22 learner 已确认）

目标：从同一个 step-20k 分叉重新运行 100 steps，以 5-step cadence 区分单向 support 漂移与
反复切换；不是从已完成的 step-20,100 endpoint 继续训练，也不是 `+900`。

- [x] 核实现有 logger/checkpoint/audit 接口，冻结最小采样合同。
- [x] 新建独立 FULL/SPARSE trajectory config：`log_every=5`、`checkpoint_every=5`，完整
      held-out `eval_every=100`，避免每 5 step 运行透明 sparse validation。
- [x] 增加只读 fixed-probe trajectory consumer，逐 checkpoint 保存 support identity、相邻 churn、
      相对 step-20k churn、flip-back/transition count 与 boundary margin；不修改 frozen Reference。
- [x] 最窄 compile/config/probe smoke 后，在 A4000 上先 FULL 后 SPARSE 串行执行。
- [x] 读回 20 个时间点及 TensorBoard scalar steps；生成 paired trajectory artifact 后共同分析。

解释边界：这里的 support 是每个 `[batch, query, Hkv]` Router row 最终选中的合法 block-ID 集合。
`top_k=2 + forced-local` 下通常由当前 local block 和一个最高分 non-local block组成。相对起点
churn 只表示集合改变；震荡需由相邻时间点反复切回或 transition count 证明。

Errors encountered：

| error | attempt | resolution |
|---|---:|---|
| trajectory smoke shell command 因末尾包含 `rm -rf` 被工具策略在执行前拒绝 | 1 | 不再原样重试；改用 `mktemp -d` 并保留临时目录，训练/模型尚未启动 |
| consumer 已写出 smoke JSON/CSV，但摘要打印对 `/tmp` 调用 `relative_to(ROOT)` 失败 | 1 | 输出字段改为可接受仓库外路径的绝对字符串；重新做全命令 exit-code smoke |
| 累计 ABA 补丁后的首次正式重放在 PTY 下 0.2 秒 exit 1 且无 stderr | 1 | 不原样重试；先查目录/GPU/进程，再用非 PTY 捕获诊断输出 |
| 非 PTY 复现为 native exit 139，无 Python traceback，且在 artifact 写入前退出 | 2 | 隔离最小 CUDA allocation 与单 checkpoint probe；避免再次直接运行 41-checkpoint 全流程 |
| 最小 CUDA 与单 checkpoint probe 均正常；第三次隔离运行加入 faulthandler、改用新输出且暂不创建 writer | 3 | 完整 41-state 重放 exit 0；v1/v2 共有字段逐点 exact，native failure 判为瞬时且未污染正式结果 |

## 2026-10-21 — Attention block morphology 离线审计

在 fault 之前先检验 `BlockMax + forced-local` 的形态假设；用户已确认启动。

- [x] 冻结问题：只看 FULL Main attention distribution，不看 Coverage/NLL/Index 拟合。
- [x] 冻结对象：layer1 step-50k、确定性完整 held-out scan、sparse-active rows。
- [x] 计算 local / peak-nonlocal / total-nonlocal 的 `N_eff=sum(p)/max(p)` 与长度归一化值。
- [x] 按 query block offset 报告形态，并报告 peak/total nonlocal block identity 一致率。
- [x] 保存 row-level CSV、summary JSON 和最小图；验证概率、范围、行身份与重复运行稳定性。
- [x] 数据已由 learner 共同解释；结论进入调查笔记，本轮未修改 selection 或启动训练。

统计使用 GQA group teacher：每个 Q head 独立 softmax 后在 group 内平均，和现有 Router teacher
语义一致。若 group 分布显示 diffuse，尚不能区分单个 head 内 diffuse 与不同 heads 选择不同
峰值；只有该区分影响下一决策时才追加 per-head attribution。

### Recency ranking follow-up

- [x] 纠正形态读数：`2.x` 是均值而非 worst case；保留 p90/p99/max 尾部边界。
- [x] 取消 forced-local 后，以 FULL teacher 分别按 block Peak / Total 对所有 visible blocks 排名。
- [x] 按 query block offset 报告 local top-2 rate、Peak miss / Total include 与 Total 排除 local。
- [x] 已解释 partial-local 机会数偏差；forced-local 保留为有结构动机但尚无净收益的设计选项。

本 follow-up 仍不读取 Index Midx，不计算 Coverage/NLL。`Total top-2` 只是 attention-mass
ranking 对照；它排除 local 不等于 forced-local 对任务有害。

### Forced-local vs unforced Index-BlockMax paired counterfactual

learner 已确认继续。固定 layer1 step-50k、完整 deterministic held-out scan、相同 Q/K/V 与
Index scores，只交换 support policy：

```text
FULL reference
FORCED = {local, best nonlocal from Index BlockMax}
UNFORCED = Index BlockMax top-2 without local override
```

统一优势符号：正数表示 forced-local 更好。具体为
`ΔCoverage = Coverage_FORCED - Coverage_UNFORCED`，而 error/NLL 使用
`Δ = metric_UNFORCED - metric_FORCED`；不能对 higher-is-better 与 lower-is-better 指标
机械使用同一个减法次序。

- [x] 冻结递进关系与主指标：support difference -> ΔCoverage -> Δattention error -> ΔNLL。
- [x] 构造合法 unforced metadata，验证未受影响 rows 的 support 与输出 exact equal。
- [x] 完整回放并保存 token/group-row 数据；主分析同时报告 affected population 与全局 population。
- [x] 按 block offset 展示发生率、三层 paired delta 与 forced win rate。
- [x] 观察到 task projection 大量 winner flip；用 block output 定位翻转主要发生在 block→NLL，
      暂不增加 contribution/logit 主面板。
- [x] learner 已读数据；forced-local 的结构动机与当前离线净效果分开记录，不修改 Reference。

Coverage 使用 FULL Main group probability；attention error 使用 `o_proj` 后、residual 前的
per-token relative RMS，并以相同 FULL output 为 reference；NLL 使用同 token target。
group support 交换与 token-level attention/NLL 后果必须分开：一个 token 任一 Hkv group
变化即为 affected token，不能把 group rows 直接当作 NTP 样本。

## 2026-10-20 修订后的执行队列

课程合同见 `docs/learning/P2_TRAINING_TO_P3_PLAN.md`，新 C07 尚未激活。

- [x] E1 gate 退役：现有 paired、Oracle 与 forced/unforced 证据已回答当前敏感性问题；
      legal non-local fault 仅作未来可选 stress probe。
- [x] D：step-20k 状态分叉设计、低频 FULL 诊断、TensorBoard、短 smoke。
- [x] D 设计中区分两种离散边界：vocabulary argmax tie 与 Router `top_k` support tie；在固定
      probe 上保留第 k/k+1 block-score margin 和相邻 review 点 support churn，BF16 仅作待验证假说。
- [x] D：FULL/SPARSE `+100` 短配对续训与 5-step trajectory；没有新增可区分假设，因此不延长。
- [x] 核对 C06 证据和既有 Oracle/parity fixture，形成单层闭环，由 learner 确认关闭。
- [x] 随后按新 C07 合同进入多层接口、两层四组合与 SS 短续训。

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
- [x] C: mass-Oracle selection audit and targeted replay; Fault later retired as a required gate.
- [x] D: FULL warmup→SPARSE training, selected-support KL and low-frequency Full diagnostic.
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
- [x] Enter the C06-D design gate: freeze the switch point, control arm, monitoring cadence and
      stop/interpretation rules before launching FULL-warmup -> SPARSE training.

Mass-Oracle closure: Router non-local selection matches Oracle on `94.449%` of group rows, and mean
Coverage can rise only `0.004720` under the same budget. This is a Coverage upper bound, not an NTP
upper bound; targeted replay contains both improvements and degradations. Exhaustive label-leaking
NTP-Oracle is deferred because the learner chose to return to the course spine. Router fault was
subsequently retired as a required C06-E1 gate after the forced/unforced support-policy counterfactual.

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
- [x] E1: required Router fault retired; retain only as an optional severity stress probe.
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
| 2026-10-22 | 一次把大型 step-20k checkpoint 整体 `read_bytes()` 后又串联多份源码输出的只读审计没有返回可用输出。 | 不重复组合操作；改用 `sha256sum` 流式 hash、单独 `torch.load` 摘要和分段源码读取。 |
| 2026-10-22 | 首次 CUDA readiness replay 等待 30 秒后未返回 stdout，调用结果也未给出可用完成摘要。 | 不原样重跑；先检查进程、artifact 与系统日志，再决定是等待、修复还是缩小 smoke。正式训练未启动。 |
| 2026-10-23 | C06 closure 的首个跨文件补丁使用了不精确的 findings 尾部锚点，写入前整体拒绝。 | 拆成逐文件 patch，并只使用已读回的稳定标题/行作为落点；没有发生部分写入。 |
