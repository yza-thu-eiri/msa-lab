# P2-C07 Findings — 最小两层稀疏交互

## 2026-10-29 — Investigation notebook information architecture

- 主笔记的读者问题不是“某天跑了哪个 run”，而是“当时面对什么异常、哪些解释在竞争、哪项证据
  改变了判断”。时间和 run id 应降到证据账本，正文按判别逻辑组织。
- 每一案使用同一套字段，但允许相邻小实验合并成一个 hypothesis-elimination stage，避免把几十个
  run 机械拆成几十张重复模板。
- 总览必须先分开四个层级：Router 拟合、support 质量、任务后果、多层动态；否则 KL、Coverage、
  token accuracy 与 robustness 会继续被误称为同一个“正确率”。
- 最终正文收束为七宗主案；每案都补齐触发现象、当前问题、竞争假设、判别实验、primary readout、
  controls、关键数据、判断更新、结论边界和下一案。原24节保留为案内证据，避免丢失推导细节。
- 新增假设总账与固定写作协议；后续只有改变判断的证据进入正文，新 run/config 只进入附录账本。
- 外部分享版不应暴露 `file://` 或仓库绝对路径；PDF 保留 artifact 显示名称和公网引用，将8张本地图
  以 data URL 嵌入中间 HTML，再由 Chromium 生成自包含 PDF。

## 2026-10-23 — Activation boundary

- C06 已回答单个末层 FULL→SPARSE 是否出现阻塞性病态；C07 不重复逐 token loss、BF16、
  forced-local 或单层 `+900`，除非出现 C06 plan 中预先登记的重开条件。
- C07 的新增因果链是：`layer0 execution -> layer1 input -> layer1 Router/support -> layer1 Main
  output -> NTP`。只比较总体 loss 不能区分这条链。
- 当前课程候选 anchor 保留已有 layer1 Index，并为 layer0 新增 Index；Main-first frozen fitting
  是诊断准备，不是训练策略公平比较。
- 第一设计问题是让两层都拥有 MSA 的 FULL/SPARSE 双路径，并把全局 scalar mode 改造成逐层
  schedule/state。旧单层 checkpoint 不能原样 exact-resume 成新增 layer0 Index 的结构；需要
  显式迁移，但共同 Main 参数必须保持 exact。

## 2026-10-23 — Existing ownership audit

- `ModelConfig.msa_layer_id: int | None` 是结构 authority：`TransformerBlock` 只在 id 相等时构造
  `CausalMSAAttention`，因此当前模型结构上最多一个 MSA block。
- `TinyCausalLM.forward(main_mode: str)` 把同一个 scalar mode 传给所有 blocks；Dense block 忽略它。
  这在单 MSA 层时无歧义，但不能表达 SF/FS。mode 是一次 forward 的 execution control，不是
  Parameter，也不应持久化进 module state；训练 policy/config 才决定每一步传什么 mode。
- MSA aux key 已按 `layer_{id}.*` namespace 输出。这一层接口天然支持逐层 KL/diagnostic 汇合，
  不需要把两个 Router 的 Tensor 拼成一个新语义对象。
- `split_main_index_parameters` 已遍历所有 blocks 收集 Index 参数，集合正确性检查也适用于多层；
  但返回的是聚合 Index list，engine 又只保存一个 `msa_attention`、一组 q/k gradient/delta，因而
  逐层 observability 尚不存在。
- engine 的 KL consumer 用 `config.model.msa_layer_id` 读取单个 aux key，并直接优化
  `L_NTP + lambda * KL_layer`。多层后必须先冻结 reduction；不能仅把两个 key 相加而不讨论
  layer count 对梯度尺度的影响。
- `main_mode_policy/warmup_steps` 当前解析成一个全局 scalar mode；phase 与 TensorBoard 也只有一个
  `main_mode_is_sparse`。四组合离线 replay 与 SS 训练需要区分“显式 per-layer execution modes”
  和“训练 schedule 如何产生这些 modes”两个层次。
- 初始化 helper 从 Dense anchor 预期只缺唯一层的一对 Index weights，并用 `seed+2` 初始化；扩成
  两层时需要稳定、逐层可复现且互不复用 generator stream 的初始化合同。
- exact resume 直接要求完整 `ModelConfig` 相等，并冻结 `main_mode_policy/warmup_steps`。因此旧单层
  checkpoint 的兼容首先是“旧 config 能被解析并重建旧结构”；不能把单层 checkpoint 直接
  exact-resume 成结构上新增 layer0 Index 的两层模型。后者应是显式 initialization/intervention。

## 2026-10-23 — Learner correction: all layers are dual-path MSA

- C07 两层都应是 `CausalMSAAttention`：每层共享同一组 Main Q/K/V/O，在 FULL mode 使用全部
  causal keys，在 SPARSE mode 使用该层 Index 选择的 support。FF/SF/FS/SS 是同一模型的四个
  execution states，不是四种模型结构。
- 因此核心 control state 不是“哪个 layer 是 MSA”，而是每层的 switch time。抽象语义可写为
  `mode_l(step) = FULL if step < switch_step_l else SPARSE`。离线四组合 replay 则显式覆盖当前
  modes，不需要伪造四套 schedule 或四份权重。
- 旧 layer1-only checkpoint 升级时，layer0 Dense Q/K/V/O 可 exact 复制为 layer0 MSA Main；新增的
  只有 layer0 Index。只要两层都以 FULL execution 重放，模型 logits 应与迁移前一致，这应成为
  最窄迁移 parity evidence。
- 固定两个 MSA 层时，`KL_sum` 与 `KL_mean` 仅差常数 2，可通过 `lambda` 完全重参数化；不把它们
  当作算法分叉。合同只需固定一个 canonical reduction、保存逐层 KL，并明确每层的有效系数。
- 真正可能产生新语义的是不同 layer 使用不同 `lambda_l`；当前没有证据需要这一自由度，因此
  C07 第一版保持共享系数。

## 2026-10-23 — Schedule decision is a compute-to-quality question

- learner 的真实决策不是单纯观察层间作用，而是比较某一时刻集体切换和逐层慢慢切换的效率。
  两层模型中逐层只有两个有意义的次序：layer0 先切得到 SF 中间态，或 layer1 先切得到 FS；
  同步方案直接从 FF 到 SS。
- 设一层每 step 的 FULL/SPARSE 总成本分别为 `C_F/C_S`，逐层方案保持一个中间态 `W` steps。
  与“立即同步切到 SS”相比，逐层方案必然多付
  `W * (C_F - C_S)`；这是为降低联合扰动购买的过渡成本。若逐层没有带来 loss spike、恢复步数
  或最终质量的改善，同步切换更有效率。
- 反过来，与“等到过渡窗口结束才同步切换”相比，逐层方案又节省同样的
  `W * (C_F - C_S)`。所以“逐层更省还是更贵”没有脱离 comparator 的绝对答案；课程决策采用
  “现在全部切，还是现在开始逐层切”的真实选择，统一从共同 checkpoint 开始。
- 当前训练每层无论 FULL/SPARSE 都可能支付 Index/routing-KL 和 FFN 等共享成本。切换一层直接
  改变的是该层 Main execution；因此 `(C_F-C_S)` 不能用整步成本机械按层数平分。
- 当前透明 gathered-sparse Reference 含 Python/gather overhead，wall time 可能不体现未来 kernel
  的算法收益。C07 同时记录三种口径：累计 FULL/SPARSE layer-steps、当前实现实测 step time、
  以及 loss/稳定性相对消耗计算的结果。
- 最小 schedule evidence 为同步、layer0-first、layer1-first 三臂；不在两层阶段做更多 switch
  window 或全排列 sweep。中间窗口长度在 pilot/readback 后冻结，正式比较前不得按结果挑选。

## 2026-10-23 — Efficiency corrected to time-to-final-convergence

- 前文的“节省”只指一次 training step 中，把某层 Main 从 FULL 换成 SPARSE 后少支付的
  execution work，即 `C_F-C_S`；它不是 schedule 的最终训练效率，而且当前透明 Reference 的
  wall time 甚至可能不下降。
- learner 真正关心的是：从共同 FF checkpoint 出发，立即同步切到 SS，或先收敛一个 SF/FS
  中间态再切到 SS，哪一种更快达到最终 SS convergence。逐层策略的第一阶段训练必须计入总时间。
- primary quantities 因而是 `steps/tokens-to-final-SS-convergence`、`wall-time-to-final-SS-convergence`
  和累计 compute proxy。per-mode step time 只解释为什么相同步数的实际成本不同。
- “收敛”至少需要拆成两个可审计概念：切换后恢复到可接受质量区间，以及之后进入稳定平台；
  具体 rolling window、容差、持续点数须在看正式结果前冻结。只看瞬时训练 batch loss 不够。
- 保留共同 FF continuation 用来区分 schedule 影响与 checkpoint 后自然训练/过拟合趋势。若三种
  schedule 差异接近 CUDA 非 bitwise/validation 波动，再决定是否补 seed；不把重复 seed 预设为
  所有明显差异的前置成本。
- learner 的思考角度已经覆盖核心决策；当前真正缺少的不是更多指标，而是统一的 final-state
  convergence definition、共同起点和逐层中间阶段的切换规则。

## 2026-10-23 — Joint savings/T2C accounting and replayable switching

- per-step execution savings 与 T2C 的统一量是累计 compute-to-final-SS-convergence。若从首次切换
  计步，同步为 `N_sync_SS*C_SS`；layer0-first 为
  `N_SF*C_SF + N_after_SF_SS*C_SS`；layer1-first 对称。逐层是否值得取决于它减少的恢复 steps
  能否抵偿中间态较高的单步成本。
- 另报相对同样总 steps 的 FF continuation savings：
  `S = N_total*C_FF - C_actual`。它解释 execution sparsity 节省了什么，但不能脱离 final quality
  单独选 schedule。
- learner 选择 stability-triggered sequential policy：第一层切换后，等 SF/FS 稳定再切第二层。
  不要求训练时人工实时判断；固定 cadence 保存完整 checkpoint 后可以离线 replay stability rule，
  再从选中的 checkpoint exact continue。
- 在线 replay 选择必须 prefix-causal；但 learner 随后明确第一目标是性能极限，因此完整未来信息
  可以合法用于单独标注的 offline timing oracle。两者不能混名，但也不应禁止 oracle。
- checkpoint 必须包含 model、optimizer、scheduler/scaler、trainer step、global RNG 与 data cursor；
  现有 C06 exact-resume 机制已有这些 state，C07 需要验证结构迁移后的同等合同。
- adaptive monitoring 的 evaluation 本身有运行成本。训练 compute 与 evaluation overhead 分开报告，
  同时给出包含监控的 operational wall-time-to-convergence。

## 2026-10-23 — Offline timing oracle before online policy

- 正确研究顺序是先测 schedule family 的极限，再测可部署收益。对 layer0-first 的每个 SF
  checkpoint `t_j`，从该完整状态切到 SS 并训练至共同 final target `Q`，计算：
  `C_0(t_j,Q)=C_SF(0..t_j)+C_SS(t_j..Q)`；layer1-first 对 FS 同理。
- offline oracle 允许看所有 `C(t_j,Q)` 后选择最小值。candidate grid 若包含 `t=0`，立即进入 SS
  就是同步切换，因此 oracle envelope 不会因被迫等待而劣于 sync；若最优仍在 `t=0`，说明当前
  证据不支持逐层过渡。
- Oracle gain 定义为 `C_sync(Q)-min_order,t C_order(t,Q)`。它回答“完美知道切换时机时最多能省
  多少累计成本”。只有 gain 足够大，才值得开发基于 slope/variance 等历史量的 online detector。
- 在线 arm 的差距可写为 timing regret：`C_online(Q)-C_oracle(Q)`。这样能区分“逐层策略本身
  没价值”和“策略有价值，但在线稳定检测器没抓住时机”。
- 未来信息只用于选择 switch time。共同 `Q`、final convergence rule、candidate grid、cost model
  必须预先冻结；否则连 oracle 上界的比较对象也会移动。
- 若不同 candidate 收敛到不同 quality，不能只比较 plateau 时间。应在若干共同 quality targets 上
  报告 compute frontier，或报告 plateau quality 与 cost 的 Pareto，而不是强行压成一个赢家。

## 2026-10-23 — Oracle scope reduced to one hindsight checkpoint per order

- learner 不需要求最优 timing oracle，只要大致估计逐层策略的潜在收益。前一版要求从多个 SF/FS
  checkpoints 分叉 SS，会把一个 gate 实验升级成昂贵的 optimal-stopping search，超出当前边界。
- 修订后的最小实验：完整运行一条 SF 和一条 FS 中间轨迹，按固定 cadence 保存；查看未来曲线后，
  每条各选择一个“已进入持久稳定区间”的 checkpoint；每个顺序只从该点启动一次 SS continuation。
- 得到的是 hindsight-assisted coarse estimate，不是 `min_t C(t,Q)`，因此不能称全局最优上界。
  它足以回答收益是否大到值得开发 online detector。
- 若粗估差异明显，直接形成方向性结论；若同步/逐层接近且邻近切换点可能改变判断，才在选中点
  附近补极少数 sensitivity branches。多点 refinement 是条件性诊断，不是默认 gate。
- 仍保留共同 final target `Q` 和 cumulative compute-to-convergence；简化的是 switch-time 搜索，
  不是比较口径。

## 2026-10-23 — Stability numbers deferred until dual-layer pilot

- learner 指出当前没有可靠依据预先确定 SF/FS 的稳定阈值或最长训练窗口。这个判断正确：C06
  只有 layer1 单层切换证据，不能把其时间尺度直接升级为双层合同。
- C06 可作为先验：单层 `+100` 内 execution gap 从 `0.013903` 降到 `0.004663`，训练差距收窄且
  未失稳。因此第一段双层 pilot 可以从约百步量级开始 review；这只是观察尺度，不是“100 步收敛”。
- 当前冻结的是过程而不是数值：固定 cadence 保存 SF/FS trajectory；若首个窗口没有足够形态就
  延长同一轨迹；看到完整曲线后做明确标注的 hindsight 稳定判断，并记录不确定性。
- 因而现在停止讨论 slope/window/tolerance，返回 per-layer switch state、双层结构迁移和完整
  checkpoint ownership。在线判据只有在粗估收益存在后才设计。

## 2026-10-23 — Four paths and segment ownership frozen

- learner 冻结最重要的四条路径：`FF→FF` control、`FF→FS→SS`（layer1 first）、
  `FF→SF→SS`（layer0 first）、`FF→SS` synchronous。它们共享同一个 dual-MSA 模型结构；字母只
  表示当段 execution state。
- hindsight 切换点在运行前未知，因此把完整 path 编进静态 `switch_steps` 不是当前最小需求。
  更清楚的 ownership 是：model forward 接收当前 per-layer modes；单个 training run/segment 固定
  为 FF/FS/SF/SS；外层 orchestration 用 checkpoint intervention 串接 segments。
- C06 `prepare_c06_d_switch.py` 已证明 intervention 可以只修改保存的 mode policy，同时对 model、
  optimizer、scheduler、scaler、trainer、RNG 和 data-generator state 做 exact preservation。C07
  可以复用这一模式，但需要把 scalar policy 扩成两层固定 mode contract。
- exact resume 只允许同一 segment contract；FS→SS、SF→SS 是显式实验干预，不伪装成普通 resume。
  intervention manifest 应保存 source hash/global step、旧/新 modes 与 preserved-state exact check。
- 这比现在实现通用 adaptive scheduler 更符合边界。若粗估解锁 online policy，再增加 runtime
  controller；不提前让 model 或 checkpoint 持有尚未需要的稳定检测逻辑。

## 2026-10-23 — Dense GQA and MSA FULL migration parity

- 当前 `CausalGQAAttention` 在 `attention_backend=dense_sdpa` 时通过 registry 构造
  `DenseSDPABackend`；`CausalMSAAttention.full_backend` 也直接是同一个 `DenseSDPABackend`。
  因而在当前 C07 配置中，Dense 与 MSA FULL 不只是数学语义一致，Main operator 代码路径也一致。
- 两者的 Q/K/V/O parameter names、shapes 和 output reshape/o_proj 语义相同。MSA 额外拥有
  q_idx/k_idx；FULL diagnostics/KL 可以计算 Index，但 support 不控制 FULL Main。
- 已有 `test_dense_anchor_is_shared_and_index_initialization_matches_across_layers` 对共同 Main/LM 参数
  做逐元素 exact check，并验证替换 layer0 或 layer1 后 FULL logits 与 Dense logits close。
- 因此旧 layer0 Dense→新 layer0 MSA 的 correctness gate 可收缩为：load 后只允许新增
  `q_idx_proj/k_idx_proj`；双层 FF logits parity；必要时补一次 NTP/Main-gradient parity。不重讲或
  重测完整 GQA 数学。
- 边界：若未来 `attention_backend` 不再是 `dense_sdpa`，当前 MSA FULL 的 hard-coded backend 可能
  不再与 Dense backend 同路；这是后续 backend 集成问题，不阻塞当前 C07。
- 当前迁移的真实未决点只剩：新增 layer0 Index 如何初始化/受控拟合，以及旧 Adam state 如何对
  原参数保持、对新增参数扩展。它们影响共同训练 anchor，但不改变 FULL forward 语义。

## 2026-10-23 — First dual-layer implementation evidence

- 双层计算路径首轮窄测试没有暴露 FF parity 或 FS/SF/SS 前向错误；唯一失败是异常消息的旧合同。
- 这轮结果尚不能证明 checkpoint/optimizer migration，也不能证明训练器能固定执行四种 segment；
  它只把模型级接口和 dense-anchor 初始化推进到了可测试状态。

## 2026-10-23 — Per-layer trainer contract

- C07 segment 现在由 `fixed_per_layer` 和长度为 `n_layers` 的 `main_modes` 表达；mode 是 execution
  control，仍不进入模型权重或由模型自行调度。
- 多层 routing objective 采用各 MSA layer KL 的 arithmetic mean，并保留逐层 KL。固定两层时，
  mean 与 sum 只对应 routing lambda 的常数缩放，不构成新的研究变量。
- aggregate `routing_kl` 保留给 loss/旧 dashboard；`layer_{id}_routing_kl` 用于定位 layer0/layer1
  各自变化。gradient、parameter delta 与 distribution diagnostics 同样按层拆开。
- 现有 38 项配置、mode、单层训练回归通过；这仍未证明双层 optimizer/checkpoint migration。

## 2026-10-23 — Existing layer0/layer1 checkpoints are not mergeable as exact anchors

- C06 两条 step-20k FULL runs 的 trainer state、RNG、data-generator state、scheduler 和 scaler exact，
  但共同 Main weights 与 Main Adam state 不 exact；因此它们不是可直接拼成双层 checkpoint 的同一
  optimization state。
- 可以保留 layer1 checkpoint 作为唯一 Main/optimizer authority；layer0 checkpoint 最多只能提供
  layer0 Index initializer。是否采用需用 layer1 Main 上的 held-out routing KL 与随机初始化对照，
  不能因训练步数相同就假定可迁移。

## 2026-10-23 — Dual anchor migration evidence

- 在 layer1-authority Main 的完整 held-out stream 上，随机 layer0 Index 的 KL 为 2.989763；移植
  C06 layer0 Index weights 后为 0.224693，仅为随机初始化的 7.515%。layer1 KL 仍为 0.248996，
  FF LM loss 仍为 1.653876。
- 因此独立 layer0 Index 只作为高质量 initializer，不作为“同 trajectory 匹配”的证据。Main、
  layer1 Index、Main/layer1 Adam、scheduler/scaler/trainer/RNG/data cursor 都以 layer1 checkpoint
  为唯一 authority；layer0 Index 不移植 Adam moments。
- prepared dual FF checkpoint 的 FF logits 对 layer1 source max-abs diff=0；30 个旧参数的 optimizer
  state 按 parameter name 保留，新增两块 layer0 Index 的 optimizer state 为空。
- 一步 CUDA resume 从 global step 20000 正常到 20001，说明扩展后的两组 optimizer state 可被真实
  engine 加载和更新。该 smoke 不计入正式 trajectory。

## 2026-10-23 — Deferred opening: depth-aware switch control

- learner 希望未来研究切换动态是否可以优化，以及深层模型是否应使用逐层不同的 readiness 标准。
  该问题成立，但不扩入当前两层 C07 gate。
- 统一 raw threshold 很可能不合适：不同层的 Router margin、local sparse error、下游传播增益、
  恢复时间和单步计算收益都可能不同。未来应使用逐层归一化指标，而不是假设所有层共享一个 KL
  或 loss 阈值。
- 候选 controller state 包括：该层 local FULL↔SPARSE error、support/margin stability、切换后对
  下游的 amplification、恢复时间，以及切换该层带来的实际 compute saving。切换顺序不应仅由
  layer id 决定。
- 需要区分 one-way schedule 与 mode flapping：当前路径每层只 FULL→SPARSE 一次；未来在线控制若
  允许回退，才需要 hysteresis/minimum dwell time 防止 mode 来回切换。即使 one-way，support 本身
  仍可能在低 margin rows 上震荡。
- 重开条件：C07 观察到明确的层间 amplification/恢复差异，或 P3 高效 backend 后进入四层回访。
  到时比较统一阈值、逐层阈值、同步/分组/逐层次序；当前不实现 controller 或新增长跑。

## 2026-10-23 — CPU smoke for local-vs-propagated interaction audit

- 新诊断在同一 dual anchor/fixed held-out batch 上重放四状态。FF→SF 保持 layer1 Main FULL，故其
  layer1 node deltas 是上游输入传播；FF→FS 与 SF→SS 分别给出 layer1 在原始/扰动输入上的 local
  switch effect。脚本强制验证 FF/FS 与 SF/SS 的 layer1 inputs exact。
- CPU FP32 batch1 smoke 中，layer1 input delta RMS=0.215908；LN1/attention/post-residual/FFN/block/
  centered-logit 相对该输入 delta 的 gain 分别约 0.179/0.700/1.207/1.490/1.898/0.773。这展示了
  “中间节点放大、task-facing logits 再收缩”可以同时成立。
- 同一 probe 的 layer1 support change rate=0、token-support Jaccard=1；coverage 从0.94005到0.94119。
  因而该例中连续 hidden/output 扰动存在，但没有跨越 layer1 top-k 边界。
- 边界：这里只是 CPU FP32、batch1、step20k common anchor 的 smoke。它证明 measurement decomposition
  可执行且 invariant 成立，不证明 population robustness，也不能代替训练时 CUDA BF16 replay。

## 2026-10-23 — Exact Main logical-work accounting

- 四状态 probe 已从最终 token support 直接计数 Main query-head×key-token pairs；GQA support 的
  `Hkv` 轴乘以 `G=Hq/Hkv`，避免把 KV-group row 误当成单个 Q-head work。
- 当前 `B=1,N=128,Hq=4` 时，每层 causal FULL 为33,024 pairs；每层当前 top-k/block policy 的
  SPARSE 为11,520 pairs，density=0.348837。两层 FF/FS/SF/SS 的 Main pair ratio 分别为
  1.0/0.674419/0.674419/0.348837。
- 这些比例只含 Main QK/AV。projection、softmax、Index Router、FFN、LM head 和 kernel efficiency
  未混入。当前 Index Reference 每层物化32,768个 token pairs，再 causal mask；逻辑 causal Index
  pairs 为16,512，且使用 didx=16而非 Main head_dim=32。

## 2026-10-23 — SS stage100 endpoint and length crossover

- SS 100-step continuation 完成。相同数据游标的20个五步采样中，`loss_SS-loss_FF` 全为正，首点
  0.019704、末点0.003325、均值0.009617；说明训练 batch 代价持续存在但总体缩小，不是单点噪声。
- held-out endpoint 为 FF 1.644766、SS 1.644956，gap仅0.000190。它支持“100步后 held-out quality
  几乎贴合”，但单 endpoint 尚不足以定义 final SS convergence；仍需与 SF/FS→SS 比较共同目标。
- SS 的逐层 routing KL 低于 FF 不能解释为 Router 更好：FULL KL 使用完整 causal support，SPARSE
  KL 只在 selected support 上归一化，两者 measurement domain 不同。
- forward FLOP proxy（multiply-add=2 FLOPs）显示当前 d_model=128、d_ff=256、didx=16、block16/top2
  下，未来部署合同（FF 不跑 Router、SPARSE 跑 logical causal Router）的整数 crossover 为 N=104。
  N=128 时 SS/FF=0.9812，Main-only 65.12% savings 被 dense projections/FFN/LM head 与 Router 稀释
  到 whole-model forward 的约1.88%。N=512/2048 时比例降为0.7552/0.4304。
- 该 proxy 未计 LayerNorm/GELU/softmax/BlockMax/top-k、memory traffic、launch、backward；N>128 是
  geometry extrapolation，不是当前 checkpoint 的可运行性能证据。它用于 compute-normalized T2C，
  不能冒充未来 kernel wall time。

## 2026-10-23 — Endpoint replay: preliminary adaptation toward sparse robustness

- 在同一个 CPU FP32、batch1 held-out probe 上，对 common anchor、FF stage100 final 和 SS stage100
  final 分别做四状态 replay。这里每个 checkpoint 内部比较 FF/SF/FS/SS；不同 checkpoint 的权重
  已经不同，不能把跨 checkpoint 的绝对 loss 当成同一函数的 execution-mode parity。
- layer0 从 FULL 切到 SPARSE 后，传入 layer1 的 input delta RMS 从 anchor 的0.215908降到
  FF-final 的0.097175和 SS-final 的0.106010；对应 centered-logit delta RMS 从0.166872降到
  0.094602和0.112932。两条训练路径都降低了该 probe 上的上游扰动，因此这一部分不能归因于
  sparse-specific adaptation。
- 更直接的 layer1 local switch effect 在 SS-final 上较小：原始输入上的 FF→FS block-output delta
  RMS 为0.640897，低于 FF-final 的0.753901和 anchor 的0.838068；centered-logit delta 为0.243550，
  也低于0.299485和0.402239。扰动输入上的 SF→SS 亦呈同方向。
- 四状态 tensor non-additivity 衡量“layer0 切换后，layer1 自身切换效应改变了多少”。在
  centered logits 上，anchor/FF-final/SS-final 的 RMS 分别为0.034501/0.073467/0.019258；相对各自
  FF centered-logit RMS 为0.004838/0.010495/0.002790。这个单例支持 SS 训练后两层切换更接近可加、
  layer1 对上游 mode 改变更稳健，但尚不能证明 population-level robustness。
- support 离散边界在该 probe 上几乎未触发：anchor 与 SS-final 的 layer1 support change rate 为0，
  FF-final 仅0.005208（约一个 active row）。因此这些结果主要描述连续表示与输出吸收，不能回答
  大规模低-margin support flip 的发生率。
- 下一正式判据仍由 SF/FS 完整轨迹及其 SS continuation 决定；在此之前不冻结 convergence threshold，
  也不因一个 probe 追加长序列训练。长度 crossover 只告诉我们收益随 N 增长的方向和 N=128 的
  计算稀释程度。

## 2026-10-23 — Analysis completeness audit

- 四条训练路径齐全不等于 schedule 证据齐全。第二次切换后的首个训练日志已经包含5步适应，必须
  在所选 SF/FS checkpoint 上补 zero-update replay，才能分离瞬时函数冲击与训练吸收。
- FS 只在 step20100 最后一个 pilot 点落入“初始冲击减半”阈值；单点没有未来 persistence，故按
  修订合同视作 endpoint fallback。FS→SS 将到 step20200，因此需要同步 SS 20100→20200 tail，
  才有相同数据游标与相同 horizon 的 control。
- training engine 的 step20100 evaluation 正确使用 per-layer modes，并扫描完整111,488-token
  validation stream。旧 standalone `eval_cli` 却仍解析 scalar mode，且未进入配置指定的 BF16
  autocast；直接使用会同时改变 execution state 和数值精度。两项均已修正并加入最窄回归。
- 正式 interaction evidence 冻结为 CUDA BF16、4个互不重叠的 held-out batches、每批8条序列；
  checkpoint 集合覆盖 anchor、两个 switch point、同步/逐层的可比 SS 状态。它用于 population
  descriptive evidence，不伪装成跨 seed 置信区间。

## 2026-10-27 — Preliminary schedule signal before population audit

- SF-first 在 step20010 切第二层后，与同步 SS 的相同步 paired training loss 很快贴合：18点平均
  仅高0.000236，step20100低0.000419；完整 held-out loss 也低0.000433。当前只能解释为“未观察到
  持久质量代价”，差异量级不足以在成本和 population evidence 前排序优劣。
- FS 中间态恢复明显慢于 SF：相对 FF 的100步平均 gap 为0.008459 vs 0.001733，说明“先切后层”
  在该两层模型上更难由当前残差/训练动态吸收。这是顺序不对称的首个明确迹象。
- 单 batch zero-step replay 显示相反的局部权衡：等待到 step20100 的 FS→SS 第二次切换 jump 仅
  0.002788，小于 step20010 SF→SS 的0.008180。即更久等待降低了第二次瞬时冲击，却支付了90步
  较差中间态；schedule 决策必须联合两段成本，不能只看 switch spike。
- 两个 checkpoint 的 layer1 upstream-switch support change rate 均为0、Jaccard=1，centered-logit
  four-state interaction RMS 为0.01898与0.01118（相对 FF RMS 0.00270与0.00161）。该单例更接近
  连续、近似可加扰动，尚未观察到 support-boundary 引起的强非线性耦合。

## 2026-10-29 — Evidence boundary after queue completion attempt

- 同步 SS tail、三个 endpoint eval 和 schedule analysis 已完成；C07 现在具备训练动态与
  compute-to-quality 的回顾材料。
- population interaction audit 在第一项 CUDA BF16 batch 上收到 SIGILL，尚无聚合文件；因此
  “两层切换在 held-out population 上是否稳定/近似可加”仍是未闭合问题，不能由已有 CPU FP32
  batch1 replay 代替。
- schedule analysis 在共同 step20100 上给出 SF→SS 相对同步 SS 的 held-out loss gap
  `-0.00043318`，代价为 Main pairs `1.09333×`、全模型 forward proxy `1.00631×`；差异不足以支持
  用额外过渡计算换取明确质量收益。
- FS→SS 到共同 step20200 的训练内 eval gap 为 `-0.00016937`，但 Main pairs 为同步 SS 的
  `1.46667×`、forward proxy 为 `1.03155×`；即使暂时接受该微小质量差，FS-first 也没有显示有利的
  compute-to-quality 权衡。
- 三个 standalone endpoint eval 与训练内 eval 不完全一致；FS→SS 的差约 `5.96e-4`，已经大于
  路径间声称的微小优势。因此最终小数排名保持未决，需先核对 checkpoint/eval replay 口径。
- 口径差根因已定位：训练循环的 token-stream eval 未包在 `_autocast_context` 中，故训练日志是
  FP32 eval；修正后的 standalone `eval_cli` 会按 config 进入 BF16 autocast。step20200 periodic 与
  final checkpoint 的所有 model Tensor exact equal，排除了不同权重。后续比较必须固定同一精度，
  不能把训练内 FP32 与 standalone BF16 数字混合排序。
- learner 将后续规模假设分成两类：宽度增大可能通过更大的潜在表示空间和冗余自由度吸收切换扰动；
  深度增加则更可能累积传播与离散 support 级联。该假设不由当前两层数据证明，留到深层任务以
  同步切换优先的最小实验验证；当前不继续优化逐层切换 schedule。

## 2026-10-29 — 调查材料的双层信息架构

- 完整探案笔记继续承担 evidence ledger：保留24个证据节点、控制变量、run/artifact 与逐案边界，
  不再要求它同时成为快速教学材料。
- 新阅读版按四个决策问题组织：Router 是否学会、不完美 routing 是否伤任务、forced-local 的
  结构动机与机会成本、真实/多层切换是否需要逐层 schedule。内部 chapter/run 名称不进入主叙事。
- 阅读版只保留会改变判断的数字，并在首次出现时解释 block、support、Coverage、execution gap 等
  术语；核心因果链保持为 Router score → support → attention/residual/logits → token task result。
- 两份材料交叉链接：阅读版用于恢复心智模型，查账版用于核对结论来源。这一拆分避免“证据完整”
  和“容易阅读”互相破坏。

## 2026-10-29 — 切换动态应同时观察 train 与 held-out

- learner 指出：判断切换后的“恢复”时，train trajectory 与 held-out trajectory 应使用可对齐的
  时间视角。train 回落说明优化器适应了当前数据流；held-out 同步回落才支持适应具有泛化性。
- C07 已有每5步 paired train trajectory，以及少数完整 held-out endpoint；因此可以判断短程冲击、
  endpoint quality 和 schedule cost，但不能重建同 cadence 的 held-out recovery curve。
- 本轮 population audit 是冻结 checkpoint 上的 held-out 四状态横截面，用于检验传播/support/token
  robustness；它不补写历史上的 held-out 时间序列，也不能把 endpoint 证据改称动态泛化证据。
- 未来深层切换实验默认在切换前、zero-update、早期恢复窗口和终点同步记录固定 train probe 与固定
  held-out probe。完整 held-out sweep 可低频运行，但至少要有可对齐的轻量 held-out cadence。

## 2026-10-29 — Population interaction final judgment

- 28/28 CUDA BF16 audits 完成，覆盖7个冻结 checkpoint、每个4个 held-out batches和3,072个
  sparse-active tokens。原 SIGILL 未再出现，不构成代码级稳定故障证据。
- 上游 FF→SF 引起的 layer1 support changed-row rate 仅0.228%–0.488%，Jaccard
  0.99597–0.99822；当前两层中连续输入扰动很少跨过下一层的离散 top-k 边界。
- centered-logit interaction/FF RMS 为1.068%–1.454%，mean loss interaction 绝对值最多0.001164；
  两层切换并非严格可加，但没有观察到相互作用产生新的量级放大。
- FF→SS 的 top-1 changed rate 为3.678%–5.176%，仍明显大于净 accuracy change，继续体现双向
  correctness migration。同步 SS 权重在 step20100/20200 的 SS-vs-FF accuracy gap 为
  +0.065/-0.065 percentage point，与短程适应判断一致。
- 结论限于固定 held-out population、BF16、单 seed、两层 tiny model。它足以关闭 C07，但不能证明
  深层无级联；深层回访若观察到 support change、interaction 或恢复时间随层数增长，再重开分组/逐层策略。
