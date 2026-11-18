# P2 训练研究到 P3 执行验证：修订课程安排

修订日期：2026-10-29。2026-10-20 learner 已确认渐进扩展路线；2026-10-29 Gate P2 review
通过。本文维护 C06/C07 closure、模型回访 R 与 P3 的交接合同；当前进度仍以
`docs/course_context/CURRENT_STATE.md` 为准。课程规划不等于训练已启动。
跨阶段课程见 [AI Infra 课程](AI_INFRA_CURRICULUM.md)。四层与完整 no-warmup 从 P2
硬门槛迁入正式模型回访窗口 R，不取消研究，也不允许无声延期。

## 为什么调整

C06 已形成独立的研究经验：Router KL 平台不直接等于任务失败；误差经过 residual/FFN 到达
logits 后，幅度与真实 token NLL 弱耦合；mass-Oracle 是 Coverage 上界而不是 NTP 上界。
这些结果主要来自两层模型中的末层稀疏，没有覆盖前层扰动改变后层 Router 输入的反馈。

P2 因而需要覆盖单层切换、两层交互和短续训。P3 复用这些证据验证 GPU execution，
不在更换 backend 的同时重新选择模型、数据和训练策略。

## 课程边界与顺序

| 章节 | 核心问题 | 最小完成证据 |
|---|---|---|
| C06：单层训练与诊断 | Router 学习和单层切换造成什么功能后果？ | 已有诊断与 support 反事实、真实切换与续训 |
| 新 C07：最小多层稀疏交互 | 前层扰动如何改变后层选择，联合路径是否可信？ | 两层四组合、后层输入效应、SS 短续训与状态检查 |
| P3：GPU 执行与数值行为 | 更快的执行是否保留上述语义和任务行为？ | kernel parity、成本测量、冻结模型 replay、短训练回归 |
| 模型回访 R | 四层传播与训练策略表现怎样？ | P3-C06 后测成本；可承受即执行，否则 P5-C02 后于 P5-C03 执行 |

新 C07 使用原先已退役的编号，但主题是多层交互；不是恢复旧的 Dense→MSA CPT 章。
真正的预训练模型迁移、更多语料和长上下文研究仍为可选专题。

## 2026-10-29 Gate P2 verdict

Phase 2 **PASS**。C01–C07 已覆盖 Index/Selection/Main、Routing-KL gradient ownership、
mode/exact resume、单层功能后果与真实切换、两层 FF/SF/FS/SS 和 population interaction。
完整回归 `77 passed`。

C07 最终 population audit 为7个冻结 checkpoints×4个 held-out batches；layer1 support
changed-row rate 的 checkpoint 均值为0.228%–0.488%，centered-logit interaction/FF RMS 为
1.068%–1.454%。同步 SS 权重在 step20,100/20,200 的同权重 SS-vs-FF accuracy gap 为
+0.065/-0.065 percentage point。它支持“两层无广泛 support 级联、同步为默认”，不支持
“任意深度均安全”。

训练动态的证据边界同时冻结：C07 有每5步 train trajectory、少数完整 held-out endpoint 与
多 checkpoint held-out population 横截面，但没有同 cadence held-out recovery curve。未来回访 R
必须从设计起点对齐固定 train/held-out probe，不用事后重放继续阻塞 P2。

正式 artifact/source/reproducibility 交接见
[Gate P2 handoff](../course_context/courses/phase2/GATE_P2/HANDOFF.md)。

## C06 收口：已有敏感性证据与单层切换

> 2026-10-23：以下收口已完成。learner 以“是否存在阻塞性病态切换”为结束问题；`+100` paired
> endpoint 与 5-step trajectory 支持继续推进，未启动 `+900`。更细分解按触发条件保存在 C06 plan。

1. 敏感性前置证据已经满足：paired FULL/SPARSE 给出真实 NTP/top-1 后果，Router/Oracle 给出
   自然 selection mismatch，forced/unforced 给出合法 support-policy 反事实。legal non-local
   fault 不再是 gate，只在需要校准更强破坏、验证工具或解释冲突结果时作为 stress probe 重开。
2. 从 layer1 step-20k 保存状态分出 FULL 与 SPARSE 短续训。保留共同模型、Adam、RNG、
   数据游标和 LR；policy 改变作为显式干预记录，不放宽正常 exact-resume 校验。
   历史 FULL 轨迹作参照，新短 FULL 对照用于判断细小差异。
3. 先测无更新的切换 gap，再在 +100、+1k、+5k step review。窗口用于复盘，不是自动停止
   上限；继续运行须说明下一窗口要区分什么。停止由 learner 观察决定。
4. 记录 train/held-out NTP、同权重 FULL/SPARSE gap、Coverage/Mass Loss、Main/Index 更新与
   mode。训练 selected-support KL 和低频 full-support KL 分开显示。

完成条件：能解释切换瞬间、适应趋势、相对 FULL control 的变化，且 checkpoint/训练状态可靠。
不要求恢复到 FULL 精度，也不要求 KL 趋零。若存在训练 correctness 问题，先局部修正。
无更新 replay 和必要的小型 Oracle 手算检查属于验证准备，不再展开 token 全量考古。

## C07-A：两层交互，先得到可解释的最小证据

先共同设计多层配置、每层 mode、KL ownership 与 reduction；兼容旧单层 checkpoint。
第一版保持每层同 didx、block size、top_k。各层 KL 分别记录，优化 loss 的跨层 reduction
明确冻结；避免层数增加无意改变 loss 尺度，并记录它对每层 Index 更新尺度的影响。

从一套现有两层 Main 权重出发，保留已有后层 Index，为前层新增 Index；固定全部 Main，
在同一 teacher 上训练新增 Index，直到预声明窗口内 selection 指标可评估。
不将另一条 independently trained run 的 Router 直接搬来作匹配证据。
这一步是受控诊断准备，包含额外 Router 拟合成本，不能用于 no-warmup 的公平比较。

固定同一权重和 held-out 数据，评估四个 mode：

| 名称 | layer0 | layer1 |
|---|---|---|
| FF | FULL | FULL |
| SF | SPARSE | FULL |
| FS | FULL | SPARSE |
| SS | SPARSE | SPARSE |

除 NTP gap、逐层 coverage 和局部输出误差外，检查后层选择在 FF 与 SF 输入下如何变化。
交互读数 `I = L_SS - L_SF - L_FS + L_FF` 衡量 loss 的非加性，不单凭符号断言补偿机制。

多层指标必须区分：

- 同输入局部误差：在当前实际输入上比较该层 FULL/SPARSE，隔离这一层新增的扰动；
- 累计误差：实际路径与全 FULL 路径对应节点比较，包含之前各层的传播；
- Coverage：用实际路径上的该层 q/k 重算 FULL teacher；全 FULL 路径 teacher 另行标注。

完成条件：四组合可重放、能读出交互与输入变化；交互接近零也是结论。无需为四种 mode
各跑一条长训练。两层 SS 短续训验证梯度、mode、KL aggregation 与保存恢复。
至此可验收 C07；正式策略比较集中在回访窗口 R。

## 模型回访 R1：四层受控验证（不阻塞 Gate P2）

四层作为计划内的深度验证，补足早层、中间层、末层的传播观察。它不是深模型代表性证明。
默认保持 d_model=128、Hq/Hkv=4/2、didx=16、block=16、top_k=2、N=128 与原语料不变。
深度增加同时增加参数量，因此不把四层与两层的 loss 差异解释成纯深度因果效应；
主要比较都在同一个四层模型内部进行。

P3-C06 后先测实际 step 时间、峰值显存和评估耗时，冻结可接受预算。hybrid backward
若仍使成本不可接受，则在 P5-C02 后于 P5-C03 执行。成本检查时记录执行位置与原因；
“四层长期适应未验证”保持为明确缺口，不能用 smoke 冒充完成或把回访变成无限期储备。

建立新的四层 FULL+Index 基线，不复制两层权重当成成熟四层 checkpoint。无需重做 C06
全部诊断。切换点依据四层自身预声明的学习/路由窗口选择，不机械继承 20k。

在固定 checkpoint 上运行六种离线模式：全 FULL、逐层单独 SPARSE（4 种）、全 SPARSE。
保存各层选择与传播、overall/active NTP gap；避免展开全部 16 种组合。
从共同保存状态分叉 FULL control 与全层同时 SPARSE 续训，观察冲击和适应。
低频 replay 中，同权重 FULL loss 只是诊断；训练后的模型是否变好，要比较独立 FULL control
和 SPARSE 分支的实际 held-out NTP，不能仅凭同权重 gap 缩小判断。

## 模型回访 R2：warmup 的实际价值与条件性修复

默认在四层实验架构上补一条从共同随机 anchor 直接 SPARSE 的 no-warmup run。
比较同数据顺序、总训练 token 预算、LR 规则及评估网格，计入 warmup 消耗；
记录各层 Index 初始状态，不复用 C07-A 额外拟合后的 Router。
这回答两种训练策略在当前预算下的区别，不保证 warmup 胜出。

若实际执行预算要求改在两层完成该对照，须为两层建立同样公平的两种策略，并限制结论范围。
共同随机种子用于机制研究；微小优势需要重复种子验证，不能作为普遍优越性结论。

仅当同步切换显示持续、可测的失败时，增加一个最小干预：

- 上游切换后下游选择明显变化：测试一个预声明的分阶段切换方案；
- 全支持诊断恶化而 selected-support KL 很小：检查未选区域盲区，讨论低频全支持监督；
- 功能损失与 Router selection regret 一致：才考虑 didx 单变量扩容。

每次只选一个干预。切换顺序造成 FULL 计算量不同，要同时记录稀疏层数随 step 的变化和时间，
不能把训练 token 数相同称为计算预算相同。NTP 改善而 Coverage 不动，只能称为整体适应，
不能直接归功于 FFN。冻结模块归因须有真实问题后才增加。

## P2 的关闭证据

- C06 单层诊断、自然敏感性/support 反事实和真实切换闭环；
- 多层 mode/gradient/KL aggregation 正确，两层四组合与后层输入效应可解释；
- 两层 SS 短续训的梯度、mode、聚合与恢复检查；
- 四层/no-warmup 已登记为正式回访，不作为 P2 通过证据；
- 保存配置、源码版本/dirty patch、checkpoint、样本身份、主要指标、结论与未决问题。

得到稳定失败模式也可以形成研究闭环，但实现错误必须处理。每次 review 问：
“继续这个实验会改变哪个判断？”只有待区分假设且指标有辨识力时再延长。
数字阈值在 pilot 后、正式比较前确定；同时考虑重复评估波动和实际任务影响。

## 交给 P3 的内容

| P3 环节 | 本轮经验带来的真实消费者 |
|---|---|
| GPU/profiler | 区分 Index、Main、FFN、评估成本；报告形状、dtype、support 与测量边界 |
| Index BlockMax | score 误差是否跨越 Top-k 边界，记录 tie 与选块变化 |
| Sparse Main / GQA reuse | 固定相同 support 做 O/LSE 与梯度 parity，再看动态选择的端到端误差 |
| Hybrid Autograd | 冻结 checkpoint 短训练回归，检查更新方向、loss、状态恢复 |
| 模型级复验 | 复用 P2 单层/多层和 BF16 低 margin 案例，比较 logits/NTP/tie，避免只看 allclose |

P3 不要求逐 token argmax 全相同；按量化刻度和 margin 区分边界敏感性与实质性分布改变。
实际精度合同和容差在对应章节冻结。更长 N 的 kernel 性能测试不等于长上下文语言能力。

## 研究储备与重开条件

NTP-Oracle、Q/K 参数化、更多 seed/LR、不同层 didx/top_k、全面 schedule sweep、
模块冻结归因、长文本与 CPT 均登记为储备。只有当前证据影响下一决策，或进入专门研究阶段
时重开。已有 C06 调查保留为一篇完整案例，C07 按“层间交互与适应”组织新材料，
不按每个 run 拆一篇。
