# P2-C07 Progress — 最小两层稀疏交互

## 2026-10-29 — Investigation notebook restructuring started

- 读取 active state/task/coaching protocol 与 planning skill，确认本轮只重构
  `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`。
- 已冻结统一案件模板和三层文档结构：执行摘要 → 按假设排查的正文 → 配置/artifact 附录。
- 尚未启动训练、population replay 或 learner-owned 源码修改。
- 已完成主笔记重构：增加一页回顾、指标字典、假设总账、七宗主案案卡，以及未来排查的必填模板/
  启动门槛/结果写作规则。
- `.venv/bin/python` 本地链接核对：68个 Markdown links，缺失本地目标0；七宗正文案卡和24个编号
  证据小节齐全。`git diff --check` exit 0。
- 新增 `scripts/render_router_playbook_pdf.py` 并生成
  `docs/learning/exports/MSA_Router_Investigation_Playbook_zh.pdf`。产物为A4、40页、约3.4MB；8张图片
  全部加载，封面/中段公式与图表/末尾附录已做浏览器视觉抽查。

## 2026-10-23 — Chapter activated

- learner 确认 C06 的 decision boundary 并要求继续主线。
- 创建 C07 active task 与 chapter-local planning workspace。
- 当前只进入 architecture/ownership design gate；尚未读取实现接口、修改源码、启动训练或声称
  两层 evidence。

## 2026-10-23 — Single-layer ownership readback

- 读取 `config.py`、`tiny_lm.py`、`initialization.py`、engine 与 parameter groups。
- 确认当前结构 authority 是单个 `msa_layer_id`，execution authority 是 forward 的单个
  `main_mode`；engine 的 KL、梯度、delta、phase 和 eval consumer 也都假定唯一 MSA 层。
- aux namespace 与参数集合拆分已有多层可复用部分，但逐层 mode、KL reduction、逐层 metrics、
  初始化和结构迁移仍需共同设计。
- 本轮仍是只读审计，没有源码修改、测试或训练。

## 2026-10-23 — Learner corrected the C07 model

- learner 明确：两层都应拥有 FULL/SPARSE 双路径，区别只在各层何时切换；FF/SF/FS/SS 是同一
  权重的 execution states，不是 MSA layer placement 对照。
- learner 同时指出固定两层时 KL sum/mean 仅等价于缩放 `lambda`。文档已去除伪设计分叉，
  后续只冻结 canonical logging/reduction 与有效系数。
- 下一步缩小为逐层 switch time 的 config/runtime ownership；没有源码修改或训练。

## 2026-10-23 — Schedule efficiency question added

- learner 将 C07 的决策问题明确为同步切换与逐层切换的 compute/quality 效率比较。
- 合同收缩为三臂：FF→SS、FF→SF→SS、FF→FS→SS；共同 checkpoint、数据顺序、优化器状态和
  token horizon，同时记录累计 layer-mode work 与 wall time。
- 当前只完成设计更新；尚未冻结窗口、实现多层接口或启动 schedule 实验。

## 2026-10-23 — Efficiency target corrected

- learner 澄清目标是比较同步/逐层策略到最终 SS 收敛的总时间，而不是单个 sparse step 的执行节省。
- C07 primary readout 已改为 total steps/tokens/wall-time/compute-to-final-SS-convergence；逐层中间
  SF/FS 阶段全部计入成本，并保留 FF continuation control。
- 下一设计动作只冻结 convergence 与第二层切换判据，不继续扩展指标或实验臂。

## 2026-10-23 — Replayable stability-triggered schedule agreed

- learner 要求把 per-step savings 与 T2C 联合为 cumulative compute-to-final-SS-convergence。
- 逐层策略确定为中间 SF/FS 稳定后再切下一层；通过固定 cadence 的完整 checkpoint 轨迹离线
  运行 prefix-causal stability rule，再从最早 eligible checkpoint 继续。
- pilot 可用于标定稳定阈值，但与 formal evidence 分开；尚未冻结具体 cadence/window/tolerance，
  未修改训练源码或启动实验。

## 2026-10-23 — Oracle/online split corrected

- learner 明确性能实验允许未来信息，目标是先测逐层切换的极限收益；在线策略作为下一层单独评估。
- C07 改为先对 SF/FS checkpoint grid 分叉 SS continuation，选择 cumulative cost-to-common-quality
  最小的 offline oracle switch time；只有 oracle gain 有意义时再设计 prefix-causal detector。
- 此项修正撤销了“formal replay 一律禁止未来信息”的过度限制，但 final target、candidate grid 与
  cost definition 仍须预先冻结。没有启动训练或源码修改。

## 2026-10-23 — Hindsight estimate simplified

- learner 明确只需 Oracle 收益的粗估，不需要为每个 checkpoint 启动 SS 分支寻找最优 timing。
- 主合同收缩为 SF/FS 各一条完整轨迹、各选一个 hindsight-stable checkpoint、各一次 SS continuation，
  再与同步切换比较 cumulative compute-to-final-quality。
- 只有结果接近且 timing sensitivity 影响结论时才补邻近点；未修改源码或启动实验。

## 2026-10-23 — Numeric stability rule deferred

- learner 不接受在无双层数据时预设精确稳定阈值；C06 单层 `+100` 只作为首个 pilot window 的先验。
- 下一步回到多层接口与 checkpoint migration design；SF/FS 真实轨迹出现后再做 hindsight 判断。
- 本轮只修正文档，没有修改源码或启动训练。

## 2026-10-23 — Four-path experiment and staged execution

- learner 冻结 FF→FF、FF→FS→SS、FF→SF→SS、FF→SS 四条最小路径。
- 读取 C06 intervention/checkpoint 机制，确认可以 exact 保留完整训练状态并显式改变 mode contract。
- C07 设计改为每个 segment 固定 per-layer modes，hindsight 选点后用 intervention checkpoint 进入
  下一 segment；不预建通用 adaptive scheduler。仍未修改源码或启动训练。

## 2026-10-23 — FULL Main equivalence readback

- 读取 Dense/MSA attention 与已有 parity tests；确认当前两者 FULL Main 均调用
  `DenseSDPABackend`，并共享 Q/K/V/O layout。
- 已有测试覆盖共同参数 exact 与单层替换 FULL-logit parity；C07 只需增加双层迁移 FF parity，
  不重开注意力语义调查。
- 下一设计点缩小为 layer0 Index preparation 与 optimizer-state extension；未修改源码或跑测试。

## 2026-10-23 — Dual-MSA substrate implementation started

- `ModelConfig` 已可显式声明多个 MSA layers；`TinyCausalLM.forward` 已可接收 per-layer fixed modes；
  dense-anchor 初始化已扩展到多层。
- 新增 FF/FS/SF/SS 前向、双层 FF↔Dense parity、配置 round-trip 与 mode-authority 测试。
- 第一轮窄测试共 23 项：21 passed，2 failed。两个失败都只是旧测试要求异常文本保留
  `msa_layer_id` 字样，不是计算或 parity 失败；已恢复兼容措辞，等待同组复验。
- 兼容措辞修复后模型级窄测试 25/25 passed。
- 训练配置新增 `fixed_per_layer + main_modes` segment 合同；engine/eval 已从单一 MSA ownership
  扩展为逐层 modes、逐层 KL/gradient/delta/diagnostics，并保留单层旧指标别名。
- 双层 aggregate routing objective 采用 per-layer KL mean；每层原值独立记录。配置、warmup 与现有
  单层训练回归 38/38 passed；尚待新增双层真实 train-step 测试。
- 新增双层 FS 真实 train-step 测试后，窄回归 40/40 passed；确认逐层 KL、Q/K gradient、parameter
  delta 和 aggregate mean 均由真实训练产生，optimizer 仍为 `main/index` 两组。
- 审计 C06 layer0/layer1 step-20k checkpoints：trainer step、RNG、data cursor、scheduler、scaler
  exact，但 Main weights 与 Main Adam 并非 exact。因此不能把两条 run 当作同一个共同训练状态直接
  拼接；正在评估 layer0 已训练 Index 能否作为只读 transplant initializer。
- 在 layer1-authority Main 上做完整 held-out audit：随机 layer0 Index KL=2.989763，移植 C06
  layer0 Index 后 KL=0.224693（ratio=0.07515）；layer1 KL 保持 0.248996，FF LM loss 不变。
- 生成 `runs/c07_prepared/checkpoint_step_20000_dual_ff.pt`：Main、layer1 Index 与其 Adam state
  以 layer1 checkpoint 为唯一 authority；仅移植 layer0 Index weights，故意不给它继承另一条
  trajectory 的 Adam state。FF logits 与 source max-abs diff=0，其他训练状态 exact。
- 从该迁移 checkpoint 完成 1-step CUDA exact-resume smoke：step 20000→20001，loss=1.337486，
  exit 0。正式四路径尚未启动。
- FF/FS/SF/SS 三个 intervention checkpoint 与四份 stage100 config 已生成并验证；40/40 窄回归
  再次通过。所有 switch checkpoint 只改 `main_modes`，其余训练状态 exact。
- 正式 stage100 已启动并按 FF→SS→SF→FS 串行执行，避免 GPU contention。FF 已完成至 step20100，
  final train loss=1.341180；SS 正在运行，SF/FS 已进入 tmux queue。
- SS 首个记录点 step20005：loss=1.336542，layer0 KL=0.171003，layer1 KL=0.232611，
  Reference step time=27.83s；FF step time≈16.7ms。该 wall-time 差异只属于透明 Reference。
- TensorBoard port 6009 已启动；FF 有 20 个 5-step points，SS 已有首点，逐层 KL 与逐层 mode tags
  均已由 EventAccumulator 验证存在。
- 等待 stage100 时新增 CPU-only `scripts/audit_c07_layer_interaction.py`，在固定 held-out probe 上
  同权重重放 FF/SF/FS/SS，并拆出 upstream、layer1-local-on-original-input、
  layer1-local-on-shifted-input 与 total effect；同时记录逐节点 RMS、support/Jaccard、coverage、
  boundary margin、loss/tensor non-additivity。未占用训练 GPU。
- 该脚本在 common anchor 的 CPU FP32、batch1 smoke exit 0。上游 layer0 切换造成 layer1 input
  delta RMS=0.21591；相对该输入扰动，layer1 block-output delta gain=1.898，而 centered-logit gain
  回落到0.773。单 probe 的 layer1 support change rate=0、Jaccard=1；这些只验证诊断与展示一种
  robustness 形态，不是正式 population 结论。
- interaction probe 已补齐 LN2/final-norm 和两次 residual-add 的 delta cosine，并加入 exact Main
  pair accounting。当前 FF/FS/SF/SS Main pair ratio=1/0.674419/0.674419/0.348837；明确排除
  Router/shared model/kernel wall-time，供后续 T2C 使用。
- SS stage100 已完整结束并保存 final checkpoint。20 个 paired train samples 中 SS loss 全部高于 FF；
  gap 首点0.019704、末点0.003325、均值0.009617。held-out eval 为 FF=1.644766、SS=1.644956，
  endpoint gap=0.000190。该 endpoint 接近不等于已冻结共同 convergence target。
- 原 tmux queue 在 SS 完成后退出且没有启动 SF；未把它误报为 active。GPU 空闲后已手动启动 SF，
  首个 step20005 点 loss=1.323689、Reference step time=14.76s；FS 尚未启动。
- 新增 `scripts/analyze_c07_work_crossover.py`：分开 Main、mode-invariant projections/FFN/LM head、
  logical/current-Reference Router 与 routing-KL dot work。部署 forward proxy 的 SS/FF 精确整数
  crossover 为 N=104；N=128 时 SS/FF=0.9812，N=512为0.7552，N=2048为0.4304。
- 新增 `scripts/analyze_c07_stage100.py` 并生成 `runs/c07_prepared/stage100_summary.json`；它按 global
  step 与 FF 严格配对，允许 SF/FS 尚未完成时安全读取 partial run，并附上 Main/experiment/deployment
  三种工作量口径与解释边界。
- 已对 common anchor、FF stage100 final、SS stage100 final 各完成一次 CPU FP32、batch1 四状态
  interaction replay。SS-final 在该 probe 上的 layer1 local sparse error 与四状态 non-additivity
  都低于 FF-final；两条训练路径又都降低了上游 input delta。当前将其登记为 sparse-robustness
  hypothesis 的机制证据，不提升为总体结论。
- SF 当前手动进程仍正常运行；最新已落盘3个五步采样点至 step20015，paired loss gap vs FF 从
  0.006851降到0.001120。样本太少，不据此判断 SF 已稳定；FS 仍未启动。

## 2026-10-23 — Remaining schedule experiments queued

- SF stage100 已完成20个采样点和 final checkpoint；paired gap 首点0.006851、末点0.000192、
  均值0.001733，held-out eval 为1.642998。FS 随后已启动并确认首个 step20005 采样点落盘。
- learner 要求避免 pilot 结束后因无人及时启动而让 GPU 空闲。新增
  `scripts/run_c07_remaining_queue.py`，在独立 tmux `c07_remaining_queue` 中等待 FS 完整结束，
  然后自动完成 SF→SS 与 FS→SS 两条100步 continuation。
- hindsight 粗稳定规则冻结为：令 `g(t)=L_intermediate(t)-L_FF(t)`，选择最早一个 checkpoint，
  使其后整个 pilot 的 `|g|` 持续不超过 `max(0.5*|g_first|, 0.002)`；若不存在则显式 fallback
  到 step20100。该规则只寻找“冲击持续减半”的粗稳定点，不按 continuation 最终收益搜索最优时机。
- SF dry run 选中 step20010：阈值0.00342566，后缀最大绝对 gap 0.00342250。FS 选择要等完整
  未来轨迹落盘后由同一规则计算，避免人工漏启动或临时改口径。
- 每个 mode intervention 都只把 per-layer modes 改为 SS，并逐项 exact 验证 model、optimizer、
  scheduler、scaler、trainer、RNG 与 data-generator state；两条 continuation 串行运行，避免 GPU
  contention。队列当前状态由 `runs/c07_prepared/sequential_queue_status.json` 持久化。
- 队列完成100步 continuation 后停在人工分析 gate；共同 final-quality/convergence 是否需要延长是
  条件性决策，不自动追加无限训练，也不把固定100步 endpoint 预先称为 convergence。

## 2026-10-23 — Post-analysis evidence queue prepared

- FS stage100 已完成。旧选择器在 step20100 最后一点将其标成 criterion satisfied，但该点只有一个
  suffix sample，不能证明持续稳定；实验解释修正为 endpoint fallback，选择器源码也已要求至少3个
  persistence samples。既有 FS→SS intervention 仍从同一个保守 endpoint 启动，不需作废训练。
- endpoint fallback 触发同步 SS control tail：从同步 SS step20100 exact resume 到20200，与
  FS→SS 使用相同 data cursor/horizon。该 tail 已由独立 post-analysis queue 排在两条 continuation 后。
- standalone evaluator 已按 checkpoint/config 解析 per-layer modes，并使用与训练引擎一致的 dtype
  autocast；新增2项最窄测试，连同相关训练测试共10项通过。
- 新增 schedule analyzer：SF-first 在 step20100 对同步 SS；FS-first 在 step20200 对同步 SS tail；
  分别累计 Main pairs、experiment forward proxy，并保留 paired training-loss trajectory。不会把
  不同 horizon 的成本误用同一个100-step分母。
- interaction audit 新增 held-out batch index；post-analysis queue 将对冻结 checkpoint 集合运行
  CUDA BF16、4个不重叠 batch×8 sequences，并聚合 zero-step loss jump、local/cumulative node error、
  support/Jaccard/Coverage 与 four-state non-additivity。
- post-analysis tmux 已启动并等待 sequential queue；当前 SF→SS continuation 正在运行。两个后台
  队列状态分别持久化到 `sequential_queue_status.json` 与 `postanalysis_queue_status.json`。

## 2026-10-27 — Control-tail recovery and preliminary readback

- 出差间隔期间 sequential queue 已完整结束：SF→SS 与 FS→SS 均有20个采样点及 final checkpoint。
  首次 post-analysis queue 在启动同步 SS 20100→20200 control tail 时以 exit `-11` 失败，因此
  endpoint eval、schedule summary 与 population audit 没有执行；未把队列失败误报为分析完成。
- 恢复检查确认 GPU 可用、PyTorch/CUDA 可重新加载、同步 SS step20100 checkpoint 与 tail config
  resume-compatible，失败目录没有 partial metric/checkpoint；故按 transient native-runtime failure
  处理，而非重建 checkpoint 或改变实验合同。
- 同步 SS control tail 已从原 checkpoint 重新启动并确认 step20105 首点落盘：loss=1.280910，
  step time=28.34s。post-analysis queue 已修成能等待外部 active tail、识别完整产物并继续，不再重复
  启动同一训练。
- 初步 paired readback：SF→SS 相对同步 SS 在20015–20100共18点的平均 gap=0.000236，末点
  gap=-0.000419；共同完整 held-out step20100 为1.644523 vs 1.644956（gap=-0.000433）。差异很小，
  在 population/T2C 完成前不宣称 SF-first 胜出。
- FS 中间态相对 FF 的20点平均 gap=0.008459，明显大于 SF 的0.001733；其切换点只在 endpoint
  达阈值，继续按 fallback 解释。FS→SS step20105 相对同步 SS control 同 batch gap=0.003039。
- 两个 switch checkpoint 的 CPU FP32 batch1 zero-step replay 已完成：SF→SS 瞬时 loss jump
  0.008180，FS→SS 为0.002788。较长 FS 等待买到更小第二次切换冲击，但是否抵偿90步额外中间态
  成本仍等待 control tail 与正式 cost analysis。

## 2026-10-29 — Resumption audit after travel/illness gap

- 同步 SS control tail 已完整到 step20200：`metrics.jsonl` 有20个采样点，final checkpoint 与完整
  held-out eval 均存在；step20200 eval loss 为1.6487452480。
- 三个 endpoint eval 与 `schedule_analysis.json` 已生成，因此训练路径和 schedule/cost 汇总已经完成。
- post-analysis queue 未完整结束：它在 population interaction 的第一项
  `anchor_20000/batch_0` CUDA BF16 audit 上以 exit `-4`（SIGILL）失败；
  `population_interaction_summary.json` 不存在。当前不能把单 batch CPU smoke 提升为 population 结论。
- 当前未观察到 C07 training/audit 进程。下一步先读回已完成的 schedule evidence，再决定是否诊断并
  重跑 population audit；不因缺失 audit 自动重启训练。
- 已读回 `schedule_analysis.json`：SF-first 在 step20100 仅以 `4.33e-4` held-out loss 差换来
  `+9.33%` Main pairs / `+0.63%` forward proxy；FS-first 在 step20200 仅有 `1.69e-4` 训练内
  eval 差，却支付 `+46.67%` Main pairs / `+3.15%` forward proxy。
- 发现 standalone endpoint eval 与训练内 eval 存在小幅不一致，FS→SS 差约 `5.96e-4`；该量级
  足以改变微小路径排序，故正在做只读口径核验，不把当前排名升级为结论。
- 只读核验确认 step20200 periodic/final checkpoint 的 model state exact equal。差异来自 evaluation
  precision：训练内 token-stream eval 实际为 FP32，standalone endpoint eval 为 BF16。未修改训练
  源码；当前把两套数字保留为不同 precision views。
- 2026-10-29 以原参数最小重放失败项 `anchor_20000/batch_0`：CUDA BF16、batch size 8，exit 0，
  JSON 完整生成；未修改代码或 checkpoint。原 SIGILL 当前判断为未复现的瞬态 native/runtime failure，
  剩余 population batches 尚未自动启动。

## 2026-10-29 — 阅读版与查账版交付

- 新增 `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md`：255行，按四个核心问题给出术语、关键证据、
  判断边界、下一步与30秒记忆卡；5个 Markdown 引用均可解析。
- 将 `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 明确标记为查账版，并与阅读版互链；查账版现有
  69个引用均可解析。
- 泛化 `scripts/render_router_playbook_pdf.py` 的封面参数，并允许短文档不包含查账版专用公式；
  同一 renderer 已生成阅读版与查账版 PDF。
- 最终 PDF 为阅读版11页/1.8MB、查账版40页/3.4MB。HTML visual QA 确认三张图片全部加载，
  9张表、9个二级标题存在，并抽查封面、术语表、forced-local 正文与末尾记忆卡；未发现中文字体、
  表格或正文截断。

## 2026-10-29 — Population interaction audit resumed

- `audit_c07_layer_interaction.py` 已增加 sparse-active token 的四状态 accuracy/mean NLL，以及
  FF→SF/FS/SS 的 top-1 changed、correct→wrong、wrong→correct；CPU FP32 batch1 真模型 smoke 通过。
- 原失败项 `anchor_20000/batch_0` 已用正式 CUDA BF16、batch8 参数再次运行，exit 0；768个 active
  tokens 上 layer1 support changed-row rate=0.4557%、Jaccard=0.99657，centered-logit interaction
  / FF RMS=1.1237%。新增 token readout 完整落盘。
- post-analysis queue 已增加 `--population-only` 与逐 batch 可恢复跳过，避免重跑训练、endpoint eval
  或 schedule analysis。独立 tmux `c07_population_audit` 已启动，正在续跑剩余27个 batch。

## 2026-10-29 — Population audit complete and C07 closed

- 7个冻结 checkpoint×4个互不重叠 held-out batches 已全部完成，28/28 exit 0；每个 checkpoint
  汇总3,072个 sparse-active prediction positions，聚合文件为
  `runs/c07_prepared/population_interaction_summary.json`。
- layer1 support changed-row rate 的 checkpoint 均值为0.228%–0.488%，mean token Jaccard 为
  0.99597–0.99822；上游切换很少跨过下游 Router top-k 边界。
- centered-logit interaction/FF RMS 为1.068%–1.454%，checkpoint mean loss interaction 为
  -0.001164至+0.000107；没有观察到新的量级放大。
- FF→SF/FS/SS top-1 changed rate 分别为1.986%–2.507%、2.767%–4.655%、3.678%–5.176%，
  correct→wrong 与 wrong→correct 双向存在。同步 SS 权重在 step20100/20200 的同权重 SS-vs-FF
  accuracy gap 仅+0.065/-0.065 percentage point。
- 证据支持“两层中无 support 级联、同步切换为当前默认、逐层 schedule 无净收益”。C07 按预定
  evidence contract 关闭；缺失的 train/held-out 同 cadence recovery curve 作为未来深层实验设计
  约束记录，不用事后昂贵重放阻塞 Gate P2。
