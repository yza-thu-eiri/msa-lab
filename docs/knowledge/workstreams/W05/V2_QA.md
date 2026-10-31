# W05 · V2_QA｜Round 3 定点收尾来源核验

> **核验对象**：历史短卡、当前 `REVIEW_CANDIDATES.md` v4.1 与成熟 Router Review 的**文本一致性和可恢复性**，不是历史 GPU 实验复现。对应对照结论见 [V2_COMPARISON](V2_COMPARISON.md)。仅在 W05 分支新增本文件与对照文件，旧主稿、44条 [CLAIMS](CLAIMS.md)、旧 [QA](QA.md) 和图像不修改。
>
> W05 主类型 = **M 数学机制/功能实证**，D 受控反事实为辅；决策 = **`KEEP_EXISTING`**。技术事实源固定 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；审查时的 W05 主稿 HEAD = `a84010ce9fea859b80ae1880816c995c59a15192`。本轮实际上读取了冻结 `findings.md` 的相关 C06-C/D 段落、`progress.md` 的 stage100/trajectory5、`ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` §15–23、成熟 Reader 问题二至四，以及早期短卡的两个历史 Git 版本。

## 1. 来源级高风险检查：16 项，均列明 denominator、horizon 与证据等级

**证据口径**：以下“通过”表示（a）该主张在固定 Git 文档中确有明确记录，或（b）在注明前提时可由定义直接代数推导；**不等于**本次读取了本地原始 CSV/JSON、复跑 GPU 或已做真实读者测试。`document-reported` 是对原实验报告的阅读；`derived-algebra` 是我们从其定义推演的数学关系，不把后者伪装成实验统计。

| # | 高风险事实/约束（待检） | 粒度、条件与证据性质 | 审查判定 | 来源 |
|---|---|---|---|---|
| 01 | 公式前提与含义 | 同一 query 与 FULL Main Q/K attention scores；只改变保留的 support，保留位置原始 logits 不变，0<m<1；μ_S、μ_¬S 是各集合按本集合 mass 归一化的 Value 均值。于是 ΔO=m(μ_S−μ_¬S)。 | 文档的**机制性代数推导**；源文指出 Value 方向和 renormalization，未原文逐字出现该封装式。 | 通过（由注意力加权平均可直接重组，未当实验观测） |
| 02 | Residual 幅度与相对比例 | token-level p50 attention relative RMS 2.78%，block p50 0.68%；平均绝对 delta RMS 则分别 0.313 与 0.528。残差后 relative RMS 降低≠绝对误差消失。 | 固定 layer1 step-50k、83,616 active tokens 的 token-level 汇总；不要与 paired node audit 的均值相对 RMS 15.089% / block 2.501% 混用。 | 通过（分别保留不同统计量与 population） |
| 03 | 目标 token 的 NLL 关系 | ΔNLL=Δlogsumexp(z)−Δtarget_logit；历史 token CSV 恒等式最大残差 3.81e-6。signed gap 中位数7.09e-6，p01/p99 −0.552/+0.920。 | 同权重、同输入、逐 token 的目标分数；公式是代数恒等式，不说明任意 NLL 都下降。 | 通过（区分 NLL 与 logits RMS） |
| 04 | Population 分母 | 全部 held-out 为111,488 targets；83,616 sparse-active token positions；167,232 sparse-active [batch,query,Hkv] rows。 | 不能用所有 held-out targets 当 top1 flip 分母，也不能将 group-row 与 token 粒度互换。 | 通过（源文精确列示） |
| 05 | Top-1 与净正确率 | 3,951/83,616=4.73% top-1 changed；correct→wrong 1,175，wrong→correct 691；净减少484个正确预测=0.579百分点。 | 同一 layer1-50k、83,616 token；3,951 不全是 correctness flip。 | 通过（数值与方向一致） |
| 06 | NLL 与排名反向个案 | C 中30个 correct→wrong 但NLL改善；D 中28个 wrong→correct 但NLL恶化；odd C仅5/30、odd D仅18/28严格 signed margin crossing，其他存在exact-zero tie。 | 58 个 odd cases，30/28 是两组方向冲突计数；BF16 和 argmax tie 是部分原因，不能称全部3,951个 top1改变都由BF16造成。 | 通过（反例属于历史 subset，非一般定律） |
| 07 | Mass-Oracle 定义与上界 | FULL Main probability 按 KV group/block 汇总，固定 top_k=2且 current local 必选，优化 Coverage 而非 target NLL；Router/Oracle mean Coverage 0.957631/0.962351，差0.004720。 | 83,616 sparse-active tokens；nonlocal match 94.449% 用167,232 group rows；local共同必选不计入主命中率。 | 通过（相同预算/local 约束，与下一条 unforced 不是同一对照） |
| 08 | Mass-Oracle 的尾部 | 平均 coverage gap=0.004720，group-level coverage regret median/p90=0，p99=0.15866，max=0.91170。 | 同预算 Coverage 选择误差的 group-row 尾部；平均相近≠所有行都接近，也不等于训练总体损失界。 | 通过（v4.1 有均值/尾部界限，未详列尾数也未失真） |
| 09 | Oracle 与 task loss 的冲突 | 58 odd flips 中42个双组 support 与 mass-Oracle 完全相同、16个不同需重放；odd C 4个中 mean NTP gap −0.07331→+0.50025，odd D 12个 +0.12655→−0.02288。 | 只在16个 mismatch 子集的定向 replay 下可得；Mass-Oracle 不是 NTP-Oracle。 | 通过（区分选择上界与损失上界） |
| 10 | forced-local vs unforced | 固定同一 layer1-50k、Index scores 和预算；强制保留 local 与两个 slot 自选，仅support policy不同。Coverage 0.957631/0.961279；NLL 1.656358/1.653112。 | 83,616 tokens 上的均值；override 改变5215/167232 group rows =3.118%，影响4681/83616 tokens=5.598%；**与 Mass-Oracle 的 local 必选比较不同**。 | 通过（无跨政策冒充同一上界） |
| 11 | 局部块边界效应 | block16 在 query offset0 仅1 causal-visible token；FULL teacher 的 local top2 概率按 Peak/Total 在offset0为66.475%/57.262%，offset15为99.369%/99.464%。 | FULL teacher rank 的离线形态，不等同 Index Router 的真实命中率；forced-local 有结构动机，不等于平均 NLL 更低。 | 通过（动机与功能判断分离） |
| 12 | 真实训练的状态对照 | FULL 与 SPARSE 来自同一 step20k model、optimizer、scheduler/scaler、RNG、data cursor；SPARSE 是显式 policy intervention；每支单卡各100步，到step20100。 | 2个训练 branch 不是model-only init，也不是随意放宽普通 exact-resume；每份终点评估28 batch/111,488 targets。 | 通过（训练干预与普通恢复分开） |
| 13 | 同权重 execution gap | g(θ)=L(θ,sparse)−L(θ,full)。θ_F 处 NLL=1.645637/1.659541→g=0.013903；θ_S 处 1.640796/1.645459→g=0.004663；约下降66.46%。 | 每份权重内部、同一28-batch/111,488 held-out；跨branch actual-mode loss差同时混入参数与执行差异，不可替代g。 | 通过（训练适应是100步短程结论） |
| 14 | 两个独立 endpoint 实验 | Stage100 fixed-probe endpoint churn=FULL3.2715%/SPARSE4.1667%；trajectory5 是另外从step20k重跑100步，端点=3.337%/3.988%。 | 前者是单次终点对照；后者含起点与20个5-step checkpoints；不能合并成同一 run。 | 通过（两个horizon同100步但运行独立，采样cadence不同） |
| 15 | support transition/ABA | 5-step 固定6,144个 [query,Hkv] group rows：mean transitions FULL0.3298/SPARSE0.2847；至少一次严格A→B→A 359/6144 vs288/6144；SPARSE endpoint drift稍大但重复回切少。 | 严格 ABA 是整段时序，不能从单个 endpoint 算；两支都有少量回切，不能说完全无振荡。 | 通过（恰当区分时间序列和端点） |
| 16 | 数值精度与推广边界 | 单次 stage100 BF16/FP32 support disagreement FULL0.1790%/SPARSE0.0488%；不能用SPARSE端点变动更大推出BF16失稳。100步单层单seed不能推广到长期/多层，也无Kernel性能证明。 | 与完整 FP32 logits odd-flip 反事实仍未执行区分；不把学员closure当本轮重新验证。 | 通过（否定条件完整） |

## 2. 关键数学语义的额外自检（不算新运行证据）

**公式 1**：`m=Σ_{j∉S}p_j`；`μ_S=(Σ_{j∈S}p_j V_j)/(1−m)`，`μ_¬S=(Σ_{j∉S}p_j V_j)/m`。同 query/scores 且 `0<m<1` 时，`O_full=(1−m)μ_S+mμ_¬S`，`O_sparse=μ_S`，相减得 `m(μ_S−μ_¬S)`。此推导属于 `derived-algebra`；实际 attention 不满足“选中 logits 不变”时不可照搬。读者可用 `m=0.2`、不同 `μ_¬S` 自己构造可算反例；**本次没有把自编例子当历史数据**。

**公式 2**：`NLL(y,z)=logsumexp(z)−z_y`，在固定目标 `y` 的 paired execution 中差分得到 `ΔNLL=Δlogsumexp−Δz_y`。正确答案 logit 上升但竞争者提升更多，可能出现“目标概率上升且 top1 变错”。历史 30/28 是针对特定 correctness subgroup 的条件计数，不是全量预测的 30/28。

**公式 3**：`g(θ)` 必须在**同一 θ、同一验证样本**分别运行两种 execution；比较 `g(θ_S)` 与 `g(θ_F)` 能检验短程适应。不能把 `L(θ_S,sparse)−L(θ_F,full)` 写成单纯 execution gap；它同时改变 θ 与 mode。

## 3. 源证据覆盖与本轮没有做的工作

| 层级 | 本轮实际证据 | 可以说什么 | 不可以说什么 |
|---|---|---|---|
| **冻结 Git 文本** | 已读 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的 C06 findings/progress、Router Playbook §15–23、成熟 Reader 问题二至四；以及 W05 当前 Review、Claims、旧 QA | **本轮文本交叉核对**，原历史报告确实记录上述数据和限制 | 不能直接写 `runtime-reproduced` / “我重算了本地83,616行CSV” |
| **历史 W05 短卡** | 已从 Git 历史读取 `5cbdd288aa3350e8c1583b157adef172d8a85d8a` 初版 S1 与 `b557fc74cffca1e7a2cbcb757c782411a0e08a4e` 三卡版本 | 可以逐条比较实际存在的旧稿，不构造不存在的早期对照目标 | 不从 git 提交推断用户当时是否通过无提示测试 |
| **本地 runs / checkpoint** | 本轮**未访问**本地 `runs/c06_c_historical_paired_audit/`、`runs/c06_d_review_stage100/`、`runs/c06_d_review_trajectory5/`；也**未阅读**另一分支 Stage G 的具体原始文件 | 可引用冻结历史 Findings/Progress 的 `source-reported` 实验与运行轨迹 | 不可以因其他 worker 的 “PASS” 自动声称本 W05 已独立复算；目前 `raw_artifact_coverage=PARTIAL` |
| **GPT/Codex 历史对话** | 本轮没有完整的10月19–23日逐字对话或独立 learner 作答；仅有冻结文档关于当时 learner review 的叙述 | `learner_retention=UNCONFIRMED` | 不得认定用户当前已掌握 |
| **新一轮迁移题** | 本轮仅审查材料能否支持三类任务，**没有执行人类测试，也没有实际跑未见过的新实验** | `recoverability_self_check` 是文档结构上的人工自评 | 不得把它写成真实跨周记忆效果或新场景的通过率 |

## 4. 去重、权限和链接自检

- **去重**：成熟 [Router Review §问题二至四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 已承担完整调查闭环。v4.1 的独有增量是三处数学/实验推理条件；不会将其整篇复制到正式 Review，也不制造 W04 路由拟合平台或 W06 多层策略的重复正文。
- **已有图与主文**：当前 v4.1 使用 [local slot 示意图](figures/local_budget.svg) 与 [训练分叉/终点对照图](figures/paired_training.svg)；本次没有创建新图、`V2_MAIN_REVIEW` 或 `V2_QUICK_RECALL`，未编辑 `REVIEW_CANDIDATES.md`、`CLAIMS.md` 或旧 `QA.md`。
- **相对 W00 变更界限**：由最后一轮 Git compare 检查相对 `f533c6411a0b5c4b16f5eac7087618a733769321` 仅 W05 专属目录发生修改；本轮本身仅创建这两个 V2 文件。GitHub 连接器的 contents API 写入将形成对应 commit 并推送到当前 W05 分支。
- **交叉引用**：本 QA 的 `V2_COMPARISON.md` / `CLAIMS.md` / `QA.md` / `figures/*.svg` 与对照稿的早期历史提交 / 冻结源锚点，均以具体分支树或源文件行号为核对对象。最终 Git 检查另核实相对链接存在。

## 5. 用户验收前的结论与停止点

- `decision=KEEP_EXISTING`：本轮未发现足以推翻 v4.1 的来源级矛盾，不因旧 V2 模板而再造一篇主稿。原有主稿优点与弱点在对照文件中并列保留。
- `source_fidelity=PASS (frozen-document-scoped; original-run-unverified)`：16 项检查对应已有源文和有明确前提的代数推导，**不是本轮实验结果的真实重算**。
- `type_fit=M_PRIMARY_D_SECONDARY`，`recoverability_self_check=PASS_WITH_LIMITS`：文字具备恢复推理的关键要件；是否真能解决未见过问题仍待独立 reviewer。
- `source_coverage=PARTIAL`：冻结 Git 文本覆盖任务关键范围；本地原始 artifact / 完整 GPT 对话未核验。若后来出现真实数据矛盾，应单独开启**最小点修**，优先注明 SHA 与影响段落，不静默改旧稿。
- `user_acceptance=PENDING`、`learner_retention=UNCONFIRMED`、`merge=NO`。

**STOP**：提交与最终分支/链接核验后，不自动进入 W90，不更改其他 worker/课程文件，不执行新 GPU 训练。
