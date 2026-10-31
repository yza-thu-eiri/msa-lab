# W05 · QA｜S1/S2/S3 分阶段文档一致性验收

> **整体状态：内容整理已完成，等待用户验收；本地 runs 与完整 learner 对话证据仍为 PARTIAL/UNKNOWN。** 下文保留各阶段 QA，不把之前“仅 S1 已完成”的历史状态误作最终状态。

> **自验收对象是本次写入的 SOURCES、CLAIMS 和 REVIEW_CANDIDATES 与冻结 C06 原文是否一致。** 不是对原训练结果的复现，也不是验收完整 W05。原始 source SHA：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 一、逐条原文一致性审查

抽检覆盖 CLAIMS 中全部 15 个 ID，合并为 12 组对照；其中含公式、数值、负面结论、cohort 定义、有限精度的反例和历史失败/恢复轨迹。

| 核对 ID | 本次整理的核心断言 | 原始出处 | 核对结果 |
|---|---|---|---|
| C01/C02 | 相同 checkpoint / held-out、83,616 active、111,488 全部标签、167,232 Hkv rows | [findings.md L357](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L357) | 相符；保留不同分母，静态回放不属于训练实验。 |
| C03 | mass-loss 1.29%/4.24%/35.33%；attention rel RMS 2.78%/70.39% | [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L486](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L486) | 相符；没有把 probability mass 与向量误差视为同量。 |
| C04/C05 | 残差相对缩小≠绝对变化消失；centered logits 仍变 | [findings.md L385](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L385) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L501](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L501) | 相符；未误写成 FFN cancellation。 |
| C06 | NLL 差 = logsumexp 差 - target logit 差；残差 3.81e-6 | [findings.md L417](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L417) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L515](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L515) | 相符；恒等式用于归因，不把归一化项当非 target 单个竞争者。 |
| C07 | token signed gap median 7.09e-6、p01/p99 -0.552/+0.920、最大 rank 0.069 | [findings.md L435](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L435) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L515](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L515) | 相符；限定为**有符号 gap 的幅度相关**，不主张所有 loss 无害。 |
| C08 | 3951 changed；1175 伤害、691 修复，净差484≈0.579百分点 | [findings.md L435](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L435) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L537](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L537) | 相符；未将 changed top1 全解释成 correct→wrong。 |
| C09 | 预冻结阈值与 A/B/C/D 2021/112/1175/691 | [findings.md L462](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L462) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L573](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L573) | 相符；允许组重叠，不改为互斥分割。 |
| C10 | A prob 99.29% / B prob 1.79%；A output KL0.00101、B |gap|0.1773 | [findings.md L462](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L462) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L589](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L589) | 相符；组统计是 median，不外推每个 token。 |
| C11/C12 | odd C 30 NLL变好却变错，odd D28 NLL变差却变对；各组 mean 概率流动 | [findings.md L481](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L481) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L644](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L644) | 相符；均值是组均值，不能冒充任意一个个例。 |
| C13 | strict signed crossing odd C 5/30、odd D 18/28；余样本含 exact ties | [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L682](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L682) | 相符；保留 BF16 与数学 argmax/NLL 的区别。 |
| C14 | D 空格222/691，C 正确 target 空格612/1175 | [findings.md L481](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L481) · [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md L693](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L693) | 相符；防止误写为单向纠正空格过估。 |
| C15 | bool parse 与 strict-margin 首轮错误后修正并完成 | [progress.md L591](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/progress.md#L591) · [progress.md L604](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/progress.md#L604) | 相符；历史中间失败不代表最终数据失败。 |

**校验结果**：本批未发现新文档把历史观测的数值、符号、条件或结论强度改成另一含义。保留了对 source-reported 数据和本轮阅读核查的分级。

## 二、整合价值与重复检查

原 [MSA Router 调查阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 已有完整“问题二：不完美 Router 伤害了什么”的短解释和主要数字。新候选**不再创建新的 C06-C 教材**，只增加一张迁移到 P3 数值 parity 的机制卡，以及可以明确溯源的 15 条主张。

三个被保护的原意：

1. 误差传播存在，但**相对**误差变小不等于**绝对**差异消失。
2. NLL（目标概率）与 top1（排名）并非一致的结果变量；即使 logits RMS 大，某个 target 的 signed NTP gap 也可能接近零。
3. 本小阶段只能判断**冻结 layer1 checkpoint 的静态功能后果**；不能冒充 Oracle 的任务上界，也不能提前回答 forced-local 是否有益或 FULL→SPARSE 训练是否震荡。

## 三、遗漏与后续工作（不属于本次 QA 失败）

- **W05-S2**：C06-C 第 18–22 节的 mass-Oracle / block morphology / recency / forced-local / legal fault 降级。必须另做一次主张提取与原文比对。
- **W05-S3**：C06-D 100-step 真实训练分叉、endpoint paired gap、5-step transition 和 ABA 轨迹；不能用本阶段静态 gap 猜测。
- **本地 Codex 附件**：来源记载有 CSV/JSON/casebook 位于本地 `runs/c06_c_historical_paired_audit/`。尚未读取或重算，必须在本地环境确认后才可标 `runtime-observed`，不可要求公开上传全部 token 数据。
- **用户个人学习状态**：当前没有这一段的完整原始用户问答，故不把“learner review established”升级为“现在无提示掌握”。

## 四、本阶段结论与停机

- `stage_id = W05-S1`
- `material_quality = PASS`（本阶段 15 条整理主张的逐条来源对照、简明候选与去重）
- `source_coverage = PARTIAL`（W05 的 Oracle/Policy/C06-D 尚未处理；原始本地 runs 未核验）
- `workstream_acceptance = NOT_READY`（整个 W05 尚未完整；不得送 W90）
- `learner_retention = UNKNOWN`
- `integration = NONE`
- `STOP_AFTER_STAGE = YES`（小步走：本阶段完成就停，待下一阶段按原始来源继续）

检查项：允许修改范围仅 `docs/knowledge/workstreams/W05/`，固定 W00 parent `f533c6411a0b5c4b16f5eac7087618a733769321`；后续在 Git diff 中重新核对。

## S2 · Oracle / support-policy 单独验收

本节完成后再进入 S3；以下按冻结 Playbook §18–22 与 Findings L505–614 做**整理文本一致性**检查，检查 13/13 条新增主张。前者提供逻辑重述，后者提供源报告数值。

| 主张 | 原文 vs 整理逐项对照 | 判定 |
|---|---|---|
| C16 | Oracle 使用 FULL teacher block total mass、相同 local+1预算；正确地限制为 Coverage Oracle | PASS |
| C17–18 | 94.449% nonlocal、89.638% token、0.957631→0.962351、0.004720 和当前 mass floor 的 11.1/88.9% | PASS |
| C19–20 | 42/58 support 不变、16 个回放；odd C 与 D NTP 方向不同、mass Oracle 非 NTP Oracle | PASS |
| C21–22 | N_eff 定义、均值和尾部；Peak/Total 同块率不偷换为 Index match | PASS |
| C23 | FULL block Peak/Total local top-2 在 offset0/15 的比例，注明不是实际 Midx | PASS |
| C24–26 | forced/unforced 同 model/index/budget；改变的 group/token 分母、Coverage/NTP/affected win share 及单 checkpoint 范围 | PASS |
| C27 | 首轮 CSV 写出 SIGSEGV，正式结果来自收缩导出后的完整 scan，未把 partial CSV 当正式产物 | PASS |
| C28 | fault gate 降级只改变 C06 的下一步研究决策，不等于原实验或工具无效 | PASS |

**S2 material_quality=PASS（阶段限定）**。S1/S2 技术事实仍受原来的 local-runs provenance 约束。本批没有改变旧 Reader、Findings、Progress 或硬件测试，W05 仍须做 S3 才能整体验收。

## S3 · 真实分叉 / endpoint / 时序轨迹的独立验收

本阶段对照 Playbook §23、C06 Findings L614–726 与 Progress L713–797，检查新增 16/16 条主张。**两个实验是“stage100 endpoint 对照”与“重新从20k出发的5-step轨迹”，不可把读数混成一条时间序列。**

| Claim | 文档对原文的一致性检查 | 结果 |
|---|---|---|
| C29–30 | 共同完整状态（非 model-only init）；显式 intervention checkpoint 改 policy/warmup、保留 resume contract；单卡 A4000 各100步 | PASS |
| C31 | 两支都到20,100/82,329,600 tokens，held-out 28 batch/111,488 labels，数据状态一致；原文报告而非本轮复跑 | PASS |
| C32–34 | 两 checkpoint 各自 FULL/SPARSE execution 的 1.645637/1.659541 和1.640796/1.645459；0.013903→0.004663；适应证据与不同权重比较明确分离 | PASS |
| C35–36 | stage100只有一个日志点不等于 event 丢失；endpoint churn 和 BF16/FP32 disagreement 保留各自定义 | PASS |
| C37 | 另一次从step20k配对重跑，20个5-step snapshots，固定6,144 row probe；不是续训+900 | PASS |
| C38 | 轨迹 endpoint 3.337/3.988 与 stage100 3.2715/4.1667 不混用；两类统计分账 | PASS |
| C39–40 | transition至少两次与严格ABA不是同一统计；FULL的359/6144与SPARSE的288/6144、events/row 分清 | PASS |
| C41 | train前/后5点差距与endpoint actual-mode held-out gap 0.000680不代表同权重 execution gap | PASS |
| C42 | 上游layer0的forward输入不变、后续gradient可分叉；这属于正常联合训练可能性，非异常证据 | PASS |
| C43 | Native exit139的两次中断与第三次无writer隔离运行成功均在源文；不隐藏失败或把最终run误标无效 | PASS |
| C44 | 退出条件是没见阻塞单层病态，不是SPARSE优于FULL或四层/未来kernel已验证；+900未运行 | PASS |

**S3 material_quality=PASS（限定范围）**。存在性和数值均从原文交叉核对，不意味着 JSON 被本次重新解析、训练被独立复现或 learner 当下可以无提示解释。

## 全工作包最终整合验收（W05）

**文档内容已完整覆盖 W05 委派的 C06-C/D 三组机制**：S1 token 影响、S2 Oracle/Support policy、S3 同源训练分叉与 support 轨迹。**这个 PASS 指文本整合，不代表用户已经认可或本地原始 runs 已验证**。

| 验收项 | 结果 | 依据和保留边界 |
|---|---|---|
| W05 委派的文档主题覆盖 | PASS | S1 15条 + S2 13条 + S3 16条，合计 **44条** source-bound 主张；均有固定 Git 来源 |
| 原意/数值/否定条件 | PASS（文本一致性） | S1 合并12组、S2 13条、S3 16条按原文逐项核查；未把 mass-Oracle 当NTP oracle、未把 sparse endpoint drift 当 ABA、未混两次跑的 churn |
| 旧文去重 | PASS | Router 阅读版已经有四大问题与主叙事；本 W05 的 `REVIEW_CANDIDATES` 仅保留三张跨阶段机制恢复卡，供 W90 **择优吸收**，不新增第二份 C06 读者教材 |
| 审核报告可访问性 | PASS | `SOURCES` 列明每阶段已读取的具体章节；本地 runs 实际文件不在这里也不会被虚报为已读 |
| 个人掌握证据 | NOT ESTABLISHED | 只发现历史 Findings/Progress 的 learner-review 陈述，未获得 C06-C/D 的完整 GPT 逐字对话；不得写“用户现在记得/会解” |
| 运行证据独立验证 | NOT EXECUTED | 本轮没有读取实际 JSON/CSV/checkpoint 或运行 GPU；`LOCAL_CODEX_EXTRACTION_TASK` 给出 S1–S3 后续一次性只读核对清单 |
| 文档编辑隔离 | 待最终 Git diff 再验 | 只允许新增/更新 `docs/knowledge/workstreams/W05/`，不修改源课程、源码或其它 WID |

### 五项容易在最终集成中失真的信息

1. **分母**：全部 held-out labels 111,488；sparse-active tokens 83,616；group rows 167,232。不能将它们无标注替换。
2. **Mass Oracle**：0.004720 是同预算的 coverage headroom；不是 target-NLL 上界，也不能由此证明 Router 选块没有任何缺陷。
3. **forced-local**：其 boundary 结构动机与这个 frozen checkpoint 的平均 NTP 净亏必须同时保留；不能二选一。
4. **adaptation**：只按**同一个 endpoint checkpoint 内** FULL/SPARSE paired replay 才能说 execution gap 从 0.013903 缩到 0.004663；不同 branch 的 actual-mode loss gap 不可替代。
5. **时间**：stage100 单点 churn 和重新跑的20个5-step轨迹不同；endpoint drift、相邻 transition、累计 ABA、BF16/FP32 同权重选择分歧各自回答不同问题。

### 最终状态（给 W90）

- `workstream=W05`, `material_quality=PASS`（**文本范围限定**），`document_topic_coverage=COMPLETE`。
- `raw_runtime_source_coverage=PARTIAL`，`verbatim_learnermessages=NOT_AVAILABLE`，`learner_retention=UNCONFIRMED`。
- `branch_user_acceptance=PENDING`；**不能**自动纳入 staging 或课程分支。
- 本轮默认不再启动 GPU、不追溯全部 token 原始数据；除非本地只读审计真的发现关键数值/来源矛盾，否则无需改写 44 条已核对的历史文档主张。

## 复习可读性整改与第二次验收（用户反馈）

**触发原因**：用户看过 W05 手机验收稿后指出，缩略语与技术黑话过多，降低了隔一段时间重新进入问题的效率。先前 `material_quality=PASS` 只检验了**和原文的一致性**，不足以代表**可读、可记、能复习**；因此这次增加第二个独立验收维度。

**已实施**：`REVIEW_CANDIDATES.md` 重写为三个直接问题：

1. 模型少看部分历史，最后预测会不会变差？先解释注意力权重、内部变化和预测正确性，再讲 83,616 个位置的观测。
2. 强制保留最近一段历史，为何可能有利也可能有害？先解释两个名额的机会成本，再交代不同策略的损失。
3. 切换为稀疏训练后误差会不会累积？先区分固定参数的对照与训练后的参数，再解释 100 步短期适应及时间轨迹。

**可读性自检**：

- [x] 标题和段落先写清楚真实疑问与判断意义，而非先抛 `mass-Oracle / NTP / endpoint drift / ABA`。
- [x] 核心正文采用中文意义表达；必要的技术术语移到末尾对照表，源码查阅时才用。
- [x] 先讲直观因果，再给来源数字；强调损失数值越低越好，并区分教学用假设例子与实验数据。
- [x] 保留所有原先的三个结论边界：中间误差不直接等于任务损失、forced-local 的结构动机不等于净收益、100 步短期适应不等于长期稳定。
- [x] 不改写 `CLAIMS.md` 的 44 条技术溯源记录；它仍保留精确术语用于证据审计，而非日常复习。
- [ ] **用户复核待进行**：用户是否认为三问结构比旧版本更容易在几周后重新理解，需要看新的手机验收稿后确认。

**验收状态拆分**：`source_text_fidelity=PASS`（此前原文逐条对照的范围）；`readability_self_check=PASS`；`user_readability_acceptance=PENDING`；`learner_retention=UNCONFIRMED`；`integration=NO`。文本风格改写不应被算成用户已经掌握。

## v3：技术深度与可读性的第二次修订（用户反馈）

用户指出 v2 “通俗版”过度去技术化，读起来像扫盲或基础入门，**未通过用户阅读体验验收**。原本的改写原则“少用缩略语”不能演变为“删掉必要技术概念与公式”。因此该版本现已被 v3 技术手稿替代，**不再把 v2 的 readability_self_check=PASS 当成用户认可**。

v3 `REVIEW_CANDIDATES.md` 保留并解释 support、attention mass、NLL、Coverage、Mass-Oracle、checkpoint、execution gap、support transition 等术语；恢复 attention 输出误差、NLL 恒等式、同权重执行差距三个公式，明确三个实验的控制变量、两份不同来源的 support 时间数据与适用边界。每部分采用技术问题→变量定义/机制→实验设计→数值证据→可推导结论，不是口语化故事。

**重新核查重点**：

- [x] 公式 `O_sparse−O_full=m(μ_S−μ_out)` 明确限定在选中 logits 不变且正常重归一化；mass 只给权重比例，不单独决定向量误差。
- [x] `ΔNLL=Δlogsumexp−Δtarget_logit` 与 top1 排名分开，保持 30/28 个反例和 BF16 tie 的限定。
- [x] Mass-Oracle 为同预算 Coverage 上界，非任务损失上界；forced/local 的机会成本限于冻结 checkpoint/预算。
- [x] 训练对照定义 `g(θ)=L(θ,sparse)−L(θ,full)`；+0.013903→+0.004663 仅表明100步短程适应，不能推导长期优势。
- [x] 重新每5步采样的固定行轨迹与先前仅终点测量的运行分开；transition 与 A→B→A 回切定义独立。
- [x] W05 `CLAIMS.md` 44 条来源主张与本地 Codex 提取任务保持不变，供完整查账。
- [ ] `user_readability_acceptance=PENDING`：v3 仍需用户抽样阅读确认技术密度和叙述结构适当。

最终状态：`source_text_fidelity=PASS`（限定在历史源文的抽检范围），`technical_depth_restored=YES`，`user_style_acceptance=PENDING`，`learner_retention=UNCONFIRMED`，`merge=NO`。

## v4：公式与配图的功能性筛选

本次修订基于用户新的接受标准：W05 是**给自己反复使用的技术手册**，不是论文形式化陈列、也不是基础扫盲。**是否写公式/画图由其对理解问题的贡献决定**，不是追求无公式、全图解或最大数学密度。

| v3 候选 | v4 处理 | 保留/删减理由 |
|---|---|---|
| 完整注意力 softmax 定义、损失概率质量 m 的逐行求和、完整输出加权分解 | 合并为一句变量定义与一个核心关系 | 已掌握的基础定义可用文字回忆，不重复推导数行 |
| 输出扰动 \(\Delta O=m(\mu_{S}-\mu_{\bar S})\) | **保留** | 明确“丢失的概率质量”与“Value 内容差异”是两个独立因素 |
| NLL 的定义式和 NLL 差分式 | **保留差分式，定义写进正文** | 只有差分恒等式直接解释为何 logits 改变与正确 token 损失可能不同 |
| Coverage 的单行求和式 | 改成一句严格定义 | 一般求和并不提供新的判断能力 |
| 同权重 execution gap \(g(\theta)\) | **保留** | 确保实验里确实固定模型参数，避免混入训练参数变化 |
| local/远端选择示意 | **新增 1 图** | 显示 top-2 预算下强制 local 如何挤占远端块，是文字较难快速恢复的空间关系 |
| 从共同训练状态分叉、终点两模式对照 | **新增 1 图** | 显示真实训练干预与同权重评估的两层实验设计，是避免错误因果归因的关键 |

**排版与语义校验**：v4 PDF 经过 XeLaTeX 重排，检查了5页的页眉页脚、公式及两幅图的完整显示；图是明确标注的**概念示意**，不是本次实际绘制的历史数据结果。完整精确数据仍以44条固定来源 `CLAIMS.md` 为准，历史设备和用户长期保持状态不因此变化。

**验收状态**：`source_text_fidelity=PASS`（原 W05 已核来源范围）；`formula_diagram_edit=SELF_CHECKED`；`user_utility_acceptance=PENDING`；`learner_retention=UNCONFIRMED`；`merge=NO`。用户最终验收须检验**复习时是否好用**，不以排版形式本身作为通过依据。

## v4.1：实用性精修复核

本轮审核的是已经经过用户初步认可的 v4 **个人技术手稿**，而不是重做 44 条历史证据。逐页核对 PDF（4页）和 Markdown，明确只处理以下四点：

1. `μ_S / μ_{¬S}` 明确为**在各自集合总概率质量下归一化的 Value 条件均值**，公式附 `0<m<1` 适用条件；防止读者把未归一化概率加权和代入输出误差恒等式。
2. “Mass-Oracle 与 Router 平均 Coverage 相近”的论述加入**尾部误差不被均值控制**的限制；来源 C06 Findings 仍报告若干 group rows 的较大 coverage regret。本次没有更改 `0.957631/0.962351` 数字。
3. 在 support 时间轨迹小节明确 `block support` 是块编号集合，不同于前文展开后的 token-level support；保留终点偏移、相邻 transition 与 ABA 的不同含义。
4. 合并第一公式后的重复结论；让两张图明确是解释固定预算/训练干预的**示意图**，其中 local 只有1个可见 token 是 offset0 的演示，不是全局条件。

三条公式、两幅已有示意图保留，没有额外引入新公式、实验结果或装饰性配图。手机版 PDF 重新排版至4页，已渲染核对，无图像裁切或公式缺字。PDF 可能因换页导致个别表格跨页，但完整可读。

**W05 v4.1 只做精度与使用体验的有限改进**，未改变 `CLAIMS.md` 的44条事实、旧运行结果或最终研究判断。状态仍为 `source_text_fidelity=PASS (historical text)`、`user_utility_acceptance=PENDING`、`learner_retention=UNCONFIRMED`、`merge=NO`。
