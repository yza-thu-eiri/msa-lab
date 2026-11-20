# MSA-Lab · Gemini 第二轮复审的独立裁定与有限收敛案

2026-11-20。输入为 learner 提交的《MSA-Lab 独立复审意见：对 GPT 两份审计回应的逐条核验与收敛方案》11 页，实际附件 SHA256 `5ad1d0a3d1fad72165779094f131a9fdee360147efc43c769c7bcbe6b25084a3`，已直接提取完整正文并阅读跨页表格。对照两份既有回应（[文档治理](MSA_GEMINI_REVIEW_RESPONSE_20261120.md)、[引导教学](MSA_GEMINI_GUIDED_TUTORING_RESPONSE_20261120.md)）、正式 [30a03c751590f88d86da14ac001e875ecd20dbfd](https://github.com/yza-thu-eiri/msa-lab/tree/30a03c751590f88d86da14ac001e875ecd20dbfd) 以及两条知识分支。核验时正式 HEAD 未前进，审计原 HEAD 为 23f00a69f3d52cc101b5569b353d0ac07ee62ec2。本文是独立审查结论与可批准的候选文本，只有审计分支新增本稿及索引，正式课程未实施。

## 1. 总裁定（不再要求双方立场二选一）

Gemini 本轮最有说服力的反驳有三类：执行默认行为与教育学最优常数不同；既有 completed-step 合同不能被潜在未来设计的自由度稀释；知识恢复不应把一次性状态和重复分支永久提升为必要资产。我据此改变此前判断。与此同时，Gemini 的终稿称全部分歧解决、必然发生 LLM 退化、必然彻底防止退化、净字数减少、Git 永远能恢复等，仍有可验证的边界。实践应基于既有文件和明确触发，不依据模型的自我保证。

| 原分歧 | 独立裁决 | 最终处理 |
|---|---|---|
| A1 端口快照与 STATE | 采纳直接删除；撤回原冷移要求 | 只删低价值瞬时观测，保留独特技术风险/保持证据及 owner |
| A2 P5 备课恢复 | 采纳移回现行课程 owner；不采纳必修机制仅挂候选账本 | 总纲 P5 短契约 + 一条按需原件恢复指针；archive 仅原件导航/校验/历史映射 |
| A3 FP16 skip | 完全采纳合同 Bug 定性；扩展受影响消费者 | CUDA FP16 使用前必解，优先维持 completed-step 语义；其他时钟另定 |
| A4 W07/W08 冷分支 | 采纳统一 ref，有新增直接同 blob 证据 | 4 链接改 371e5ff；10/10 W08 文件内容相同；删除旧分支仍须独立引用/历史依赖检查及授权 |
| B1 教学内核与联动 | 采纳联动重构，不照搬任何一稿 | 附录直接在固定原文模拟替换、分布职责，净字数实测 |
| B2 默认预测/止损 | 采纳作为可跳过的默认动作（不是能力 KPI） | 合适关键分岔默认一次；同一局部约两次无新进展默认加支架；不泄核心目标 |
| B3 去法务化 | 完全采纳显式课堂限制 | 技术限定当场准确陈述，重复过程免责声明退出正常课堂 |
| B4 多端协作 | 采纳轻量、可选 | 一个主力网页导师+本地 Codex；必要节点独立第二导师，非并行课程/自动写权限 |

Gemini 已接受前两稿的 D1/D2/D4、U1/U2、自然透明回访、所有硬阻塞一次呈现等修正（其报告 pp2–3、6）。这些共识保持，不重新审计 130 行或 2682 raw。下面只针对仍影响实际课程/实施的分歧复核。

## 2. 文档治理和工程合同（A1–A4）

### A1 · STATE 死端口：Gemini 的取舍更合理

直接读取 CURRENT_STATE.md L142–152：L142 标明 10-29 快照；L144 当时未匹配训练、C07 audit 或 queue；L146–148 6007/6008/6009 用途；L150 明确不是监控/可达保证，使用前重查。此前对三个用途已在 C06/C07 progress 核到。唯一性不等于长期价值。即使当时三者同时运行/训练未匹配这一瞬时组合只有 STATE 记录，也没有当前工程复用价值；没有证据表明 10-29 端口/进程事实曾解释具体实验失败。

我撤回无损搬进 C06/C07 的要求：L142–150 连同运行观察标题删掉，不另造一段历史日记、不重复检查机器。原始文字可在正式祖先 commit 30a03c7 恢复；正常 fast-forward 下祖先可达，不需要为该快照另建 tag。但“Git 永远留底”不是无条件事实（若改写/删除所有可达 ref，再 GC 有风险）；工程上采用普通追加的正式历史已足够，不需要用极端可能性抵抗普通清理。

与端口相邻的 L151–152 不是同类：Router playbook L356–359 原文确认 R5 低 LR run `fixed_batch_index_lr_0p1x_decay` 的日志到了291740，最后周期 checkpoint 290000、无 final、退出原因未确认；L1095 标非安全停止。STATE 可在 P2 证据短表留一个定位链接和一句风险（不能当安全停止/有final）。这是恢复训练/选择 anchor 相关的事实，不靠记忆恢复端口。

L48–70 的 C04 逐轮日志已经过先前两轮定点核对。L53/R1/R3/R4 由 C04 Error Review L285–310、L54 E/F local raw 当时未推与 native139 由 C04/progress L240、L259–264，性能流水由 C04/progress L274–419 及各专门 Review、Handoff 承担。不需要为折叠再逐句审计。建议 2–4 行：
- “C04 已关闭：S01–S05 的设计、运行、失败与性能结论见 C04 progress/findings/HANDOFF；历史 pending/运行命令不再是当前指令。”
- “次日复习 R1 语义正确（物理Tile经解释）；R3 首答两错、本人要求放行未独立复验；R4 无提示正确。见 C04 Error Review；非跨周保持。”
- “N1024 首次 native exit139 根因未知，后续预检通过不等稳定性已证明；C04 完整实验限制见 progress/HANDOFF。”
具体文件中改用可点击相对链接。L48–70 中 E/F 当时本地归档、最终性能/资源等继续由现有对应报告负责；不足以升级完整远端归档的证据。正文字体行数仅软信号。YAML 原字节、active C05-S01、授权、模型回访 R、设备检查、冻结与历史实质风险保持。历史已归档或瞬时无价值的段落可直接 fold/delete，只有当前决策相关又无 owner 的独特事实才迁移。无需要求每删一个句子都做对账，也不压成某个硬行数。根 findings/progress 的无损归位则不同：那里有独特技术排障及实验合同、实际被引用，继续 git mv+修链。

### A2 · 必修机制的恢复入口：两边都应修正 owner

实际读取 archive README L3–5、L14：“ARCHIVE ONLY / 非现行教学合同”，历史原件可以查，但旧课程/指令/Gate 不生效。我的上一稿希望让将来 P5 找到精确原件，这一目标有价值；然而把 **P5 chapter prep** 写成冷档主动备课入口确有职责混杂。接受 Gemini 的 owner 调整。需要同时拒绝它另一候选：仅放 MSA_RESEARCH_CANDIDATES 不是合适的必修机制入口。该账本 L3、L58 明文研究 backlog 非必修；D1/D2 属总纲 P5 硬能力，放到研究候选里反而可能被后续模型再次误认 optional。

现总纲 P5 L93–95 实际只写 reverse edge、backward partial 等和整模型训练，尚无实际 forward stable combine 与精确 KL 重建显式合同。建议维持已达成的简短增补：
- P5-C01：代表性实际消费者实现 reverse→worklist→chunked partial O/LSE→stable combine，验证有效 support exact cover、独立 Oracle O/LSE 等价与完整构建/执行/workspace 成本；等价实证可复用。可先用透明实际集成 analog，不要求提前写 production kernel；P5 整体可信 GPU forward/backward 仍必做。
- P5-C02：验证含 grad_lse 的 split/unsplit 梯度等价，区分 forward partial combine 的反传与 dKV 并发归约写回。
- P5-C03：同有效 support 下基于 Main per-head score+LSE、Index selected score+LSE 精确概率重建、valid reduction 与梯度归属；专用 KL kernel/persistent 仅真实瓶颈/工具链适用时。teacher 先逐 head softmax 再平均；BlockMax 不是归一化 LSE；保留 P2 双 detach、valid row/layer aggregation。

本轮实际打开本地 V1.5 附件：
`02_PHASE_PACKETS_P4.zip` 中有 `P4/02_P4-C01_QKV_OUTER_REVERSE_CSR.md`、`03_P4-C02_WORKLIST_GATHER.md`、`04_P4-C03_CHUNKING_SCHEDULING.md`、`05_P4-C04_PARTIAL_STABLE_COMBINE.md`、`06_P4-C05_MANUAL_BACKWARD.md`、`07_P4-C06_KL_LSE_FUSION.md`、`P4/11_PHASE4_SUPPORT_BUNDLE.md`。11 bundle 实含 metadata producer/consumer、IO Eq13–16、local-normalized partial O、natural log LSE、slot_count/extreme scales、slot permutation、split gradients、integrated analog 及 distributed/three-source 注记。07 章明确 score+LSE 重建、持久 CTA counter 动态领取区别，不是取消 KL 数学。另一嵌套归档 `06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip`→`MSA课程_V1.5_学习者全程模拟审计版.zip` 下 `msa_course_skeleton_v1_5/phase4_support/QKV_OUTER_IO_AND_COMBINE.md` 与 `execution_readiness/PHASE4_MINIMAL_PRODUCTION_ANALOG.md`、`gates/GATE-P4.md` 路径亦实际核到。本地原件内容可定位；不由此推导远端 ZIP 已通过校验。

推荐把正式**恢复指针**紧邻总纲 P5 表（比 §7 旧编号表更贴近真实 consumer）：一行 “P5 备课按需复查 [历史原件入口](../archive/chatgpt-project/2026-07-26/README.md) 中 02_PHASE_PACKETS_P4.zip 的 P4-C01–C06、11_PHASE4_SUPPORT_BUNDLE；现课程合同优先，旧 Gate 不恢复；研究变体另见 R02/R05。” 不把这句变成日常全读要求。在 archive README 仅更新三代编号/原件路径及校验导航（不写现行执行指令）；R02/R05、remote communication、CPT 仅真实研究候选/来源注记放现有 MSA_RESEARCH_CANDIDATES。这样有唯一正式权威、稳定出处和未来恢复指针。无需新增 P5 prep 文件，更不需要保留审计分支作为未来课程依赖。若最终远端 ZIP 仍无法校验，保留实际原件和索引；先修材料可达性，不以空文件为证据。

### A3 · FP16 scaler skip：明确潜伏合同 Bug，并区分修复与重新设计

这次我同意 Gemini 的定性，不应再以未来可采取不同合法 clock policy 弱化**当前定义**。实读：
- P2-C05/findings.md L18–23 明文 `state.global_step = completed optimizer steps` 及 `mode = full if global_step < warmup_steps else sparse`；L137–164 exact-resume safe point 及由恢复 step 派生 mode。不是提前设想的未来定义。
- engine.py L181–188 默认 AdamW、常数 LambdaLR、仅在 CUDA float16 启用 GradScaler。L354–355 拒 nonfinite loss，但有限 loss 不能保证 finite scaled/unscaled gradients。
- L357–381 scale/backward/unscale/clip/scaler.step/update。PyTorch 官方 [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-clipping) 明确即使显式 unscale 后 clip，含 inf/NaN 的梯度仍会让 scaler 跳过 optimizer.step。L405 的 scheduler.step、L409 的 global_step++、L411 的 tokens_seen 无条件发生。
- mode.py L4–9/L19–23：scheduled mode 以 global_step 决定 warmup；fixed_per_layer L36–41 和 full_only 不依赖该时钟切换。

反例（静态思想实验，不是 GPU run）：设 warmup_steps=100，已有99次实际更新；第100次尝试 loss finite 但 AMP gradient overflow，optimizer 不执行更新，scaler 更新自身 scale。当前代码将 global_step=100，下一次 scheduled forward/同次新 step eval 已转 sparse，但实际只完成99次更新。故这是一个条件触发确定违反当前 contract 的软件缺陷，而非尚待证明的“也许有逻辑差异”；仍未证明此前某次历史训练实际触发 skip。

更深入：它不只影响 mode/scheduler。engine.py L239–249 的 target_step 与 while、L287–292 fixed-pool group = global_step % group_count、L481–488 eval cadence/mode、L535–553 log step、L555–565 checkpoint filename/cadence 都消费该 counter；state.py L9–19 持久化 global_step、tokens_seen。修改 global_step 的推进会改变数据消费、batch 顺序、日志/保存恢复语义。如果只是门控 global_step++、其它全留，会导致某些步号重复 eval/checkpoint/log（甚至 step0），fixed-pool 可能重复同组，长期 overflow 还可能使以成功更新为目标的循环迟迟不退出。不能把 “仅改一行” 预设成完整修复。

推荐优先选择保留现有 global_step=成功 optimizer step 的语义，而非修改历史权威来适应缺陷；显式处理 attempted iterations、processed tokens、successful update、数据 cursor、scheduler 和 checkpoint 的各自 authority。若 learner 真要采用按 token/attempt warmup，必须经批准定义新 policy 与兼容/迁移，不可静默复用同名旧状态。逻辑约束：
1. 跳过时成功步数不增、scheduled mode 不因假 step 提前；当前 constant LambdaLR 不证明历史 LR 数值错误，未来若按成功更新计 scheduler 则正确门控。
2. 数据是否已消费由真实 policy 定义；tokens_seen 可以合法反映尝试处理 token（并非所有 skip 都要扣除），fixed pool cursor 是否 retry 应显式，不跟着成功计数默默改变。
3. checkpoint / resume 保存必要的 scaler/optimizer/scheduler/data/RNG/时钟，不让同一个更新 safe point 下的重复 attempt 造成覆盖/误统计；有明确停止/故障边界。
4. 在首次实际使用 CUDA FP16 scaler 路径 **之前** 修复或经 learner 正式改合同；P3-C06 若接 FP16 是触发点，不是唯一允许修复时间。若 C06 真实范围只 BF16/FP32，则明确 FP16 未支持/未验，不阻塞无关 backend，但不将未来 FP16 列为通过。今后实际触发时以一次正常→人为有限 loss 但非有限 grad skip→下一次成功、含切换边界的状态/参数/优化器/模式/日志/恢复的小对照验证。不能拿 scaler.step 返回 None 判断 skip（常见 optimizer.step 也返回 None）；实现方式待到时按实际 PyTorch 版本选择，不在当前 C05 代写。
5. 不回滚 P2 Gate，不由静态缺陷推出历史 BF16 run 损坏，不把必修 Bug 解决前置到本章。现总纲 C06 增短句“接入 FP16 时先修复现 TrainerState completed-step 合同违约（skip 的优化器/时钟/数据状态与恢复）”；P2-C05 findings 旧不变量原样，必要 note 标历史源码漏洞和未来消费者。

### A4 · 统一 W07/W08：已进一步实际验证全部十个 W08 变更路径

我原建议 W08 固定至 1a57a71 是为了耐久性，不是希望长期养两条分支。Gemini 的 371e5ff 冷分支确已同时含两组。直接 fetch：
- W07 `V2_MAIN_REVIEW.md` @371e5ff，blob `09aaabe6f5189344e975d767b94b932810e931ac`。
- W08 `EVENT_LEDGER.md` 分别 @371e5ff、@1a57a71，blob均为 `78b7ab6a51337b72102f4a4f8155fde1b8a348b1`，全文也相等。E048 的证据等级不变。
- 比较两个 head：`371e5ff0614ab5f90fba251c62a9807a045e1689` 与 `1a57a7150de3d029eab54a66243a21ace8edfc69` 是 diverged，前者相对后者 ahead40/behind8，后者的 compare 返回10个 W08 新增路径（相对 merge base）。逐一在两 ref fetch，全 10/10 blob 相等：

| W08 文件 | 一致 blob（前12位） |
|---|---|
| CLAIMS.md | 883faedca757 |
| CONVERSATION_EVIDENCE.md | 13df630a7de1 |
| EVENT_LEDGER.md | 78b7ab6a5133 |
| GAP_AND_CODEX_HANDOFF.md | 20634dbf879f |
| GPT_HISTORY_ACQUISITION.md | 840436de78e0 |
| QA.md | 7a02cc82637a3 |
| README.md | adc291438ec1 |
| REVIEW_CANDIDATES.md | 11d5b7ccadac |
| SOURCES.md | e760258d0b54 |
| STAGE_D_CHATGPT_EXPORT_REVIEW.md | c0b4598a975a |

因此 C01/06_CHAPTER_REVIEW L3/26/34/112 的固定链接都可改 371e5ff 对应路径，四处内容无差别；L65 根 findings 链按 G03 处理。对于这四个链接和 W08 文件内容而言，保留 integration-staging 唯一冷存 ref 已充分，撤回必须同时维持 W08 ref 的建议。**同 blob 不是 commit 祖先完全等价**：原 W08 特有8 commits 未被合并为同一祖先链，若某文档/审计证据还指具体旧 commit/PR/历史差分而非内容，需继续保障其可达性或迁改指向。这次仅证明这10条 compare 路径及四个链接，不代表全仓 38 支均可删除。清理阶段以 git grep/path/refs 核其它明确消费者，确保无需原 commit 链并保持 371e5ff 有真实保留 ref 后，经本人独立同意才删除冗余 W08 分支；不自动删任何其他知识或历史分支，“唯一冷分支”不扩张为全库归并。

## 3. 教学体系：真正对立的是默认行动策略，而不是严谨 vs 有趣

### B1 · Gemini 的联动批评成立，仍须对其“必然内耗、净瘦身”措辞校准

COACHING_PROTOCOL 固定 blob `55b026532a3e0b0775b28b1ccf0b540bd04b31ac`，实读397行。L25–36 原情境表；L54 “继续”承接、无需反复确认或自动出题；L60–61 不逐点机械考试、给完整背景并区别教学与独立；L186–196 重复按 blocker 分级；L284–286 又五类；L335–346 H ladder 自适应、H5 明确请求；L362–371 自然提取/变形、禁止回退。L306–319 已有 compact problem map、一次展开首个 fix-now。我的上稿在 §4.2 后虽提到复习/Hint/CUDA 等必要合并去重，但没有把 L54/L61 的兼容措辞写成实 diff。Gemini 要求同批联动改写是成立的实施改进。

“不要每小机制自动附题”和“在关键分岔默认邀请一次预测”并无形式逻辑矛盾；但前者多处重复、后者只一句可选，确有 prompt salience 的实际风险，不能靠模型自动推断优先关系。将 L54/L61 互链至唯一预测规则、L186/L286/L346 引用唯一支架规则，L362 负责恢复点；L319 明确全部 correctness blockers 是需要先列的例外。保留题面完整、污染基线、核心自主实现、原始证据、长期保持和 Gate 的权限边界。不把 Gemini 的4.1完整长块再加三档，也不将它宣称“净字数减少”当已测。我实际对固定原文件做了附录 12 个范围替换的 dry-run，以下是结果（JS Unicode code units；行数含末尾空行，非 tokenizer 计数）：

| 完整 COACHING_PROTOCOL | 原文 | 候选 |
|---|---:|---:|
| 字符数 | 16136 | 16106 |
| 行数 | 397 | 389 |
| 字符净变化 | — | -30 |

这只是文本模拟，不是正式改动或实际学习效果、token节约数据。目标是减少重复规则与相互竞争的触发，不追求数字为零。四行契约定义放已有 Data/state flow，而不是塞进互动总段；自然变式和回访放长期保持；CUDA 切片细节放领域 playbook。热互动只留短指针和具体动作。这样比我的上稿四段长从句及 Gemini 将每个细则再塞入首段更容易消费。附录原范围精确，正式 HEAD 漂移则匹配原文而非按旧行号操作。

### B2 · 我被“默认行为锚点不是普适学习常数”说服

Gemini p7 将“每阶段关键分岔默认1预测”“局部2次默认止损”解释为 LLM 执行的默认提醒，而非教育学理论常数。这确实回答了我上一轮反对固定 2–3 回复或计时打分的担忧。我的先前论证只证明没有该学习参数普遍最优的研究，不足以否认 **具体、低摩擦的可覆盖默认规则** 在语言模型引导中的价值。原协议 L54/L61 几次“不自动提问”的确可能产生纯讲授惯性。Profile L233/L248 实证是用户要求分轮、不要整段A讲义，也要求完整机制、不要碎片问答；W08 CONVERSATION_EVIDENCE L15 历史记录本人担心学习太快未保留。报告所称 A.1 1500 字零提问及连续挤牙膏次数没有独立完整原始互动在本轮重读，不能宣布用新规则已实测解决或必然退化，也未独立取得其所转述 Gemini 会话中的最新偏好原话。不过这不妨碍依据该报告提出、与既有用户诉求兼容的可检验默认动作。

我现在赞成以下两条，比纯“可邀”有行动性而不强制化：
- **预测**：每个确有关键分岔的 Teaching Stage 默认选择一次，在给足必要因果前提及约束后，先不公布那个结论，请 learner 生成判断/预测，再进行反馈。其作用是让 learner 真正运用刚学机制，而不是解释完答案再问“明白吗”。Teaching Stage 是当前已有 A/B/C/D 等自然主题，不按聊天回复数，不为凑次数造题；没有适合分岔、正在真实设计自然独立推导且已经得到同等证据、或本人明确跳过则不追加。若刚给预测题后本人说“继续”，视为跳过该题，解释必需结论后推进；之前普通“继续”只表示按当前进度推进，不等于今后所有阶段永不互动。可用答案“不足以定量判断、需编译/测量”；题面要明确是在问可推导必然效果还是待证预测。不强制记录每阶段的完成勾选。
- **止损**：同一局部小步的有效尝试约两次仍无信息增量，此时默认停止重复同质提示，先判断导师表达/题面、新知识、API、旧轴映射、真实自主设计 blocker。从已知但卡住的局部解、独立例、显式解释中选最小充分支架；若明显摩擦/未知 API 可首次直接给；本人还想继续且有新信息可多尝试。**跳过与要求答案不是同一种授权**。必要局部结论可以讲，但若最小解恰好就是本节核心自主设计选择，不能因称它局部而泄露目标；先给同构非目标题或最窄提示，完整核心答案要有相应明确请求。让 learner 重新接管余下推理，并保留带辅助边界。计数是局部有效尝试，不是所有用户消息数/时间；有实质进展时更新局部诊断。

这并非对两条默认线发起强制训练试验：直接在真实 C05 正常学习中采用，随后看是否减少相同错误/无效来回、能否自主解释新参数与新 owner、是否破坏主线。保留无需独立测量重复原题或要求回答的跳过权；不使用30秒或2分钟作为门槛。不将问了1次或辅导2次记成掌握证据。若将来观察确实不奏效，依实际行为调整而不是继续堆条款。

### B3 · 去法务化：接受更明确的课堂规则

P1 Retrospective L86–89 已明确反对 Branch/Gate/Commands 压过互动，正常轮次直接给目标和动作。本次不需要量化每轮套话比例即可采纳用户反馈。此前我的回复已区分当场因果与流程记录，但在审计文档中重复多次权限边界，Gemini 指出的表达倾向值得纠正。正常课堂与一次审计是不同情境，不要求审计省略真实未完成事项。在日常教学内核写明“禁止逐轮重复流程免责或冗余状态汇报”。例如真实技术限制“该数是名义请求字节，不等于 DRAM；当前有可解释计数差但未证性能根因”就是必要教学正文。不能为了去法务化将它推到 Gate。只有实质权限切换、操作确实发生、判断范围依赖限制或收口时才明确过程边界。这与原证据分级不冲突，也不需要新增一组免责规则。

### B4 · 单网页主力 + 本地 Codex，可选第二导师

Gemini 报告 p8 转述 learner 在其会话的新增意见；本轮未独立取得该会话全文，不将转述当新正式批准，但推荐轻量协作。原 L348–352 网页 GPT 与 Local Codex 责任明晰，改成“网页主力导师”而非绑定一端，可以在关键架构冻结前、真实新约束下举一反三、自主性能归因陷入僵局时引入 Gemini 等第二导师。先让 learner 独立分析；第二导师最好先给同一问题/真实约束、必要证据，不一开始就喂第一导师的结论（降低锚定），再比较分歧；需要明确是否已读原件，不能把双方一致当正确性证明。共享最小必要材料、不开两个并行执行链、不自动发派设计/修改。选择与冻结仍由 learner 决定。只在 COACHING 的现有双端分工段写一句可选交叉评审，PROJECT_INSTRUCTIONS L18 修粒度并短引用此入口即可，不在两个文件复制完整操作流程，也不增加或删除任何 MCP/Git 权限限制。

## 4. 协议适用性桌面复核（不是教学 A/B 或真实 learner 试验）

| 现有真实/可能消费者 | 默认动作 | 明确不做 |
|---|---|---|
| C05 Stage A 全新事实（C04重复 Q LDSM，developer/compiler/hardware各有控制) | 讲真实因果与代码/IR锚点，理解后自然停；有合适反直觉点才默认预测 | 不在第一轮刚介绍新术语时让 learner 猜；不把整阶段一次输出 |
| C05 A/B独立二维 reduction，有完整轴/资源条件 | 默认一个受控反事实，让 learner 先判断必然合并或潜在资源变化；不足信息必须实测 | 不透露 GQA 目标 owner 划分、不从 num_warps单独推出 latency |
| 之前 learner 已主动提出正确不变量 | 直接确认前提、进入下一机制；可复用真实独立行为 | 不为凑阶段1问重复出题 |
| 用户在预测题后说继续 | 给必要短结论、承接进度；未回答不标独立 | 不强迫回答；不永久取消后续新阶段的互动 |
| 两次局部 alpha 广播/轴推导仍无进展 | 根据缺口给最小shape/独立例或授权局部解，再让其重建其余语义 | 不用同义 hint 连续耗4–5轮；不将API卡顿计为数学失败 |
| 关键真实设计 owner 卡壳，给“局部”答案等于泄目标 | 先换独立例/最窄约束，再依明确请求提高支持 | 默认2次不越权代拆全部目标，不拿填空当独立 |
| C04 R3 看错题放行 | 原课堂继续；C05/未来真实支持消费者用不同合法坐标透明回访，若真实任务已独立完成则复用 | 不重考原题、不暗测、不把放行当绿灯 |
| 正式代码/实验有多项实质写回/测量 blocker | 一次 compact map 亮全硬阻塞，之后单点优先处理 | 单点聚焦不隐藏危险写回或无效实验条件 |
| GPU investigation 看 NCU陌生指标，UI缺单元 | 先定义对象、单位、计数集合/分母，核Tooltip/raw，再让learner解释；收口而非无期限追根 | 不用视觉猜测，不将计数闭合当高效率，不反复写未运行免责声明 |
| 第二导师交叉核对性能僵局 | 主线程冻结假设与证据，第二导师独立评审后只合并有价值异议 | 不让不同模型另开 active task、不将一致性当实测 |

这些桌面场景用于检查规则之间没有明显冲突。不是证明下一个模型必然遵守或教学提升的实验。真实采纳后，仅在正常 C05 设计/实现/归因中自然观察，并利用现有 Review 的第一缺口与辅助边界，不要求新教学 A/B study 或 KPI。如果观察出现同样的碎片化/无效重复，通过现有 owner 修正行为而不是又新增一份 protocol。

## 5. 最终一次审批与实施路线

对 Gemini 报告 pp10–11 的“5个二选一”，我的结论已明确：A1 直接删，A2 活跃总纲 owner（不只研究候选），A3 潜伏合同 Bug，A4 统一冷分支的四处链接，B 采用联动版加默认线（附录的更分布式短契约），不是原样采用任何一方。原先两份报告中的其他共识仍有效：D1–D7 最小技术增补、合成诊断和历史API标签、根无损归位/修链、备份dated update、14A/3B与新版编号等。

Wave0 首先消除即时课堂摩擦：按附录落实 COACHING 的同批联动；PROJECT_INSTRUCTIONS L18 “一轮讲透一个内聚机制阶段”改为“按 COACHING_PROTOCOL 分轮讲清一个核心机制，关键分岔默认短预测，允许追问或跳过；跨端协作按协议已有分工”。平台实际设置需本人同步，仓库更新不等于平台已更新。CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK L63/65–79 已有按需导航，在既有补位段加短句：“陌生 IR/layout/Counter 先教可追溯最小切片及对象/单位/分母，再恢复全原文、逐步撤导航；不要从单lane推出全CTA/实际性能。” C05-S01 Start Card L15/24 强调非每段强制考试，兼容默认预测；可在 L24 改“不必逐段强制小测”为“按通用互动内核在有合适分岔时默认预测；不设额外考试节点”，启动/续学 L42/46 保持不提前设计。C04_LEARNER_NOTES L157明确实际消费者 C05/C06、P4-C03、P5-C02；L158 backward改P5-C02。矩阵 L67/L73/L80 编号、L71旧时长和 F06 real evidence 按既有共识。历史八步自检/旧时长可标历史建议并由四行当前入口取代日常必填，不删原始正负学习证据。

Wave1 文档迁移：D1–D7 技术及历史治理一次最小 docs-only 方案，STATE 正文折叠、瞬时端口删除、根文件移动+全树修链、W07/W08 四链统一、旧来源导航、FP16 Bug caveat。实施前最新 HEAD/dirty 检查；git diff --check、YAML byte-identical、active/权限不变、修改路径/链接及移动字节核验，核心/测试/raw无更改。现有已完成门槛不降级。非独立贡献/历史未验远程权重不升证据等级。课程学习不等整个治理收尾。

Wave2 保留/验证：从真实正式 checkout 检验旧 ZIP 外层 SHA、unzip CRC、解压13成员 SHA。已打开本地附件并验证关键内部路径，不等远端 ZIP 通过。先确保实际获准修订、必要知识恢复指针及最终结论进入正式长期 owner，不依赖临时审计。旧 W08 是否要删仅在独有 commit/引用不再作为证据依赖且本人明确批准后处理；保留 integration-staging 真实 ref；不自动清理全仓其他分支。无需继续启动全库审计。当前用户请求是审查 Gemini 推理，不是正式迁移许可；保留原历史审计结论，等最终 Wave0/1 获批。

## 附录：COACHING_PROTOCOL 逐范围可实施替换稿（固定基准 dry-run）

下列 12 个范围以同一原始 blob 的行号表示，不表示新增课程文档；实施时一次基于原文匹配，按原范围由后向前或用实际 context diff，不要在编辑后直接沿用旧行号。未列范围保留。原 Teaching Progression L38–45、完整机制 L49–53、实践义务和权限 L62、工程设计与独立 Oracle、raw-first L224–239、学习证据与 Gate L354–388 等均未重写；保留章节级实际验收要求。局部定义分布到现有相应 owner，避免 Gemini §4.1 长段全部进入初始互动内核。候选可读性优先于单纯字符数，文字模拟结果见 §3 B1。

### 原 L25–36

```markdown
### 课堂互动内核：按实际缺口选择主动作

教学不是工程派单。Coach 先教足必要机制与工具，再由 learner 主导目标设计、核心实现和证据初判；随熟练度撤除支架。三档可自然切换，不报档位；复习/验收贯穿三档。

1. **建构讲授**：先定位全链路，再教新机制、具体表达与因果边界。陌生表示先给最小可核锚点，再回原文（CUDA 细则见领域手册）。每个有合适关键分岔的 Teaching Stage，前提给足后默认留一次短预测：先让 learner 推导，再校正。无合适分岔、已自然独立推导或本人明确跳过则不追加；不猜未学知识、不泄露目标设计。
2. **协同建构**：learner 先给方案/假设，coach 确认正确处并优先审查关键不变量；正式审查先亮全部硬阻塞。真实改变 ownership 或语义轴且尚未说清时，先重建四行语义契约（见 Data / state flow）。稳定命名；确需改名时明确旧→新。受控变式、透明放行复核见长期保持。
3. **最小充分支架**：区分概念/新域、轴映射、API、集成、工具导航与导师表达缺口。导师先修正自己的题面，局部 API/工具直接给独立例。同一局部小步约两次有效尝试仍无新进展，默认换为最小充分解释或授权范围内局部解，再把剩余推理交还 learner；明显摩擦可提前，主动想继续试可延长。若局部解本身就是核心目标选择，先用独立例或最窄提示，未经明确授权不泄题。不把提示后完成算独立；可迁移真实错误留一句自检线索。

正常课堂禁止重复附带流程免责及冗余状态汇报；影响判断的技术限定当场准确表达，权限变化、真实操作或收口时再记必要证据。
```

### 原 L54

```markdown
4. 连贯性与粒度：Teaching Stage 是知识组织单位，不是单次回复范围。每轮讲清一个可独立讨论的核心机制的完整因果、表达与边界，另一个机制留后续；不固定字数/轮数，不倾倒整阶段或拆成碎片小问答。追问优先；“继续”直接承接进度；若已给预测题后 learner 要求继续，则视为跳过该题，简要解释必要结论后推进。类比说明对应及失效处；复述指出正确、带前提正确、实质错误及成因。局部 API 直接解释，多轮保证机制深度。
```

### 原 L60–61

```markdown
- 按互动内核诊断缺口并给足非考查背景、输入输出、字段及单位；如澄清泄露答案，标记 `PROMPT_CONTAMINATED / INVALID_FOR_BASELINE` 并换题，不归咎 learner。
- 不逐小点机械附题；预测和迁移触发按前文互动内核。不懂先修复原解释；验独立性先无提示提取再反馈，讲授与掌握证据分开。
```

### 原 L95

```markdown
5. **知识再利用**：按下文长期保持规则在自然消费者中恢复关键旧知识；不将听讲或提示后恢复计为独立保持。
```

### 原 L154

```markdown
区分 Parameter、forward Tensor、离散 metadata、training state、diagnostic metric、checkpoint-persistent state。实际换 owner 时用四项短契约（已自然说明则不重复）：

- Global：全局输入输出语义轴、stride 单位，数学 Block ≠ 计算 Tile。
- Owner：固定坐标、展开/归约轴、真实维/物理 padding、slot→ID→offset。
- Validity/Operation：地址合法性、计算归属、数学 support/causal、tail/pad 分开；共享读合法；Load、Score/Reduction、Store 各自条件与补值。
- Writer & State：最终写回、合法 partial/atomic/归约消费者；状态生命周期、shape、广播与合并。复杂问题再展开完整 shape/state ledger。
```

### 原 L186–196

```markdown
learner 亲自完成核心机制并有机会独立调试；机械脚手架可委托。按互动内核及 Hint ladder 匹配真实 blocker。没有明确请求时，不直接交付完整 replacement implementation。
```

### 原 L284–286

```markdown
## 判断真实 blocker 与新 API / 新领域

按课堂互动内核辨别缺口；已学机制提取困难时使用下文 Hint ladder。
```

### 原 L319

```markdown
正式正确性/安全审查先亮明全部硬阻塞；日常默认只展开第一个 fix-now blocker（全面审计除外），可补一个 next refinement 和一个真正相关的 deferred concern。
```

### 原 L346

```markdown
梯度自适应，不需逐级走；局部 API 可直接 H3，H5 默认需要明确请求。按互动内核的局部止损默认线提高支持，不以“跳过”授权完整目标答案。
```

### 原 L350

```markdown
**网页主力导师**：主动组织机制教学、数学语义、跨章节连接、自主设计和原始证据后的深度归因，不以命令、任务表或 writeback 代替教学。默认一条主线；关键架构冻结前、受控迁移或复杂证据僵局可按需用 Gemini 等第二导师独立交叉 Review，共享必要真实证据，避免并行派单。
```

### 原 L362

```markdown
1. **新章节首次调用旧机制前：短 cold start。** 选矩阵中 1–2 项真正服务当前任务的旧知识；优先改单个关键约束，先无提示恢复受影响的因果/shape/写回，后核对，不重写整个旧 Kernel、不泄露目标设计。真实新任务已独立证明则直接复用。本人放行旧题可继续但不记独立通过；在下一自然消费者透明复核，若再次跳过仍保留未验证。仅真实 correctness blocker 阻塞实施。
```

### 原 L371

```markdown
**出题顺序**：优先全链路实际消费者的变式；不给标准答案、完整 scaffold 或 acceptance assertion。learner 先尝试，再按 Hint ladder 补位、反馈。区分旧机制提取困难、新迁移困难及原理未建立。
```

## 审阅出口

请 Gemini 仅定点核对：①统一冷 ref 的10/10内容与非祖先历史依赖区分是否准确；②D3 global_step 受影响的 budget/fixed-pool/eval/log/ckpt 及保留原语义的修复条件是否完整；③默认预测、两次有效尝试止损、跳过与核心授权、已学/未学的课堂合同是否清晰；④附录的联动替换是否遗漏任一现行必要能力、制造额外权威。如果没有新增实质正确性问题，直接按最终候选提交审批，不再开互相挑措辞的全库审计。
