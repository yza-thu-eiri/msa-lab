# MSA 历史知识资产审计 · R3 教学承接与可恢复能力

日期：2026-11-19。正式学习 authority 固定为 [30a03c751590f88d86da14ac001e875ecd20dbfd](https://github.com/yza-thu-eiri/msa-lab/commit/30a03c751590f88d86da14ac001e875ecd20dbfd)，审计父提交 40db3447a88f7b01a137f62f179c37ffc803edea。R2 基准 20c819d26d78f6195e6554db5968bed59306c960 → 正式分支仅 ahead 1，AGENTS、COACHING_PROTOCOL、LEARNER_CURRICULUM_PROFILE、C05 S01 Start Card 四处微调；新规则明确 Teaching Stage 是主题、每次回复讲一完整核心机制而非一次输出整段，允许追问、不碎片化、不省必要因果。C05-S01 已激活但仅教学及设计，未授权目标 kernel/GPU/S02。本轮不改变任何正式文件，不读取官方目标答案，不做实测。

## 1. 结论与建议优先级

- P1 保留 integrated forward analog 的代表性整链（K20）与 split-combine gradient 等价（K14）。现行 P5-C01 reverse/worklist、C02 GPU backward、C03 完整 GPU backend 有部分消费，但并不自动覆盖 forward 多 producer slot 合并。建议 R5 提案明确承接时机：P5-C01 开始连接整链，P5-C02/C03 消费 forward/grad；如果其他实际消费者给出严格等价整链证据可抵扣；不先规定 API，不增加 Gate，不在 C05 插课。
- P1 K16–19：KL LSE fusion 数学/IO 与前向静态调度、后向动态领取的差异需教会，专项 kernel/persistent implementation 条件化；C06 先完成通用 autograd/saved state，P5-C03 再讲同 support 的 KL 重建，不把 C06 当生产 backward。
- P1 教学实际瓶颈：换 owner 时数学→Tensor→地址/状态表达，及陌生工具独立定位而非再学一遍 GPU 名词。先恢复已有 F01/F02/F04/F05/FA01，再教新增机制；新 API 提供可迁移的最小实例，不泄露实际目标。R3 不更新 retention matrix 评级。
- P2 复习入口修复：C01 联合章节总结已存在，故 T-06 不是整个章回顾缺失，仅 S01–S07 个人证据粒度有限。P2 Gate 技术 Handoff 已存在，独立 retrospective 无当前树文件；R5 建议以实际记录补短 learner retrospective，不能虚构无提示或跨周掌握。
- P2 保留旧教学方法的独特字段：anchors 的同一机制纵贯、故障→最窄区分测试→修复→新代价→迁移、陌生代码 scope/call map/marker/negative/rollback、三源 provenance；不复建旧 Dashboard、固定 hint 数字、旧 Gate 和模板群。
- K23 R2 的原始论文定位纠偏沿用上一轮 README（B.2 与 C.3，非单纯 C.1–C.3）；本轮未重读论文全文，R4 核实后以增量注记写入，不覆盖 R2。

## 2. 个人能力证据（不是历史 Gate 的重复评估）

证据维度独立：学=明确教学记录；做=learner 自己设计/实现或仅参与；机=真实设备记录；提=无提示抽取（同日/短间隔亦需区分）；迁=陌生任务独立应用；延=跨周保持。未知不等于失败。以下引用均为该固定正式 SHA 路径。LN = docs/learning/phase3/，C = docs/course_context/。原始运行只引用已记录事实，R4 复核 raw。

|知识/记录|实际学习/实现/设备|提取/迁移/延迟证据|未来自然入口|
|---|---|---|---|
|F01/F02/F03 GQA/support/Oracle|C/PHASE1_LEARNING_RETROSPECTIVE.md §1：C03 后半独立取 support row、gather 并沿 M attention；C05 解释固定 block 支持随 q 变化。|当时明确独立局部推理，不等于陌生 kernel、跨周保持；P1 Gate 冻结。|换 owner 时短陌生 shape|
|F04/F05 manual backward/LSE|同 retrospective §§2/6：Tensor/全局写回及 LSE 易混；R2/P1 Summary 已验收 manual backward。|数学与实现证据，不自动绿；跨周未知。|C06/P5-C02，分别检查 grad_lse 与 scatter-add|
|R04 KL|C/courses/phase2/C04/findings.md §§Implementation mental models / KL：逐行 gather、padding 与空 row，Gate P2 数值与所有权通过。|无独立延迟提取记录；不要凭 tests 定绿。|C06 先恢复双 detach，P5-C03 再教 LSE|
|R05 mode/state|C/courses/phase2/C05/findings.md §§state ownership, C05-D：exact resume state model；P2 Handoff 77 tests。|训练状态工程通过；个人从零恢复未知。|C06 和 P5-C04 重建 authority/state 区分|
|R06/R07 单层诊断|C/courses/phase2/C06/findings.md，LEARNER_CURRICULUM_PROFILE §2026-10-20：反复数据阅读、假设修订/证据边界，FULL/frozen Main/precision/paired。|真实参与推理；哪些 raw 命令由 learner 独立完成需 R4，跨周未知。|回访 R、P5-C04|
|R08 多层|C/courses/phase2/C07/findings.md 2026-10-23：learner 纠正 dual-path、从 layer interaction 转向 time-to-final-convergence、指出无依据预定稳定阈值、冻结四路径。P2 Gate 7×4 population。|独立判断有具体记录；两层/当前模型，不外推深层，跨周未知。|回访 R 同 anchor 公平对照|
|C01 S01–S05|LN/C01_CS149_GUIDED/06_CHAPTER_REVIEW.md §2A：S01 W20/Span10/4 processors 下界10 vs实际12，为 W08 H 级摘要；S02–05 课程覆盖。|S01 有有限历史推理/纠正；其余无完整逐节 learner 原文，不倒填。|P5 skew/Work-Span|
|C01 S06–S07|同 review §2C 与 §3：连续/stride32 A4000 128MiB、L1 sectors/request 8×、L2/DRAM 近似、Event 约1.0131×；learner 参与地址与正确性合同，脚本工作流完成。|设备证据有，独立 CUDA 实现无；raw 本地备份待核。|C05、P4-C03 locality|
|C01 S08|LN/C01_CS149_GUIDED/05_LEARNER_NOTES.md §S08：partial[warp_id]、barrier、exclusive shift、down-sweep 真实问题。|引导学习，未证独立写 scan/跨周；C02 sum 不等同 scan。|P5-C01 count/scan/scatter|
|C01 S09|同 notes §S09：ILP/TLP、4 加法累加器依赖树、Event vs host、Amdahl；真实复核实验。|当时理解/实际实验，非陌生 profiler 独立定位。|C05 latency/resource|
|C02 S01|LN/C02_LEARNER_NOTES.md §§S01：先让盲读 IR 的教学失败；经 TTGIR/PTX 句型、layout、地址、shuffle/shared/barrier 引导后独立手推局部地址、识别跨 warp bridge。|局部即时能力；陌生 IR/跨日未知。|真实新 IR 先补读法再让 learner 选原始位置|
|C02 S02/S03|同 notes §§S02/S03：亲写 mask kernel N300、两阶段 sum 六形状；arange dynamic shape、partial length、host launcher/API 静态错误；无对应失败运行的不可虚构。|真实 learner 设备通过；首脚手架 PROMPT_CONTAMINATED，非独立 baseline；N/partial、dtype 和 canary 边界。|P5 scan/partial；先给完整任务合同|
|C02 S04|同 notes §S04：learner 主动要求完整 Dense FA2 而非只 X→LSE；FA2 O/LSE 实践通过。|直接迁移到有引导的 C04 sparse 实现；不证明跨周或 split。|P4-C03/P5-C02|
|C03 S02–S04|LN/C03_LEARNER_NOTES.md：多维坐标广播，learner 主动纠正 Tile≠math block R=1 假设；自己写取数、score、mask、reshape/max；助手按请求补全 block/writeback。N9、N1024 learner 两次 exit0，B2 N130 授权 Codex 代跑。|不能把补写 writeback/代跑计为独立；未证任意不整除/dtype。|新 producer/consumer 索引地址|
|C03 S05|同 notes：主动质疑独立 medians 与 Joint、保持缓存解释为假设。|独立提出观察与竞争假设，未证陌生 kernel 自选 NCU 全链。|C05 同口径对照|
|C04 S01–S03|LN/C04_LEARNER_NOTES.md：亲写 CTA(b,q,hkv)、GQA mapping、gather、online、O/LSE；N34/G2、N256/G8 GPU 两 Oracle mismatch0。|真实实现；owner/axis、mask、alpha 等有真实错误，不能凭结果推陌生快速独立实现。|C05/C06/P4 换 owner|
|C04 R1/R3/R4 11-13|LN/C04_S03_LEARNER_ERROR_REVIEW.md 末节：R1 head2/3、真实[2,64]、M=head 无提示正确；物理 [16,64] 题面解释后；R3 首答误读，learner 自认理解后放行，非重答；R4 e^0 污染分母、-inf-(-inf) NaN 无提示正确。|R4 真实绿（当次提取），R1 局部正确，R3 不计绿色；无跨周稳固证据。|陌生 shape/empty row，非机械原题重考|
|C04 S04/S05|LN/C04_LEARNER_NOTES.md：B2/N34 动态与 full-support O/LSE parity；11-18 自行复述 static hq→hkv vs dynamic q→support；cp.async 固定差额→预取解释→PTX 核实、频率/分母/Joint 边界。|短间隔恢复与真实调查，不证明所有 shape、陌生 profiler、优化收益或生产经验；H1/H2 不孤立归因。|C05 独立预测一机制再验证|
|C05 S01|C/courses/phase3/C05/S01_START_CARD.md 与 profile 11-19：当前新知识教学反馈，物理 control/复用设计未完成。|无新增实现/设备/掌握推定；不插题打断。|只按当前 Start Card 和真实停点接续|

## 3. 复习入口核查

T-06：当前 tree 有 LN/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md、02_S01_TO_S09_TEACHING_NOTES.md、03_QUESTION_BANK_AND_CHECKPOINTS.md、04_S01_FULL_LESSON.md、05_LEARNER_NOTES.md、06_CHAPTER_REVIEW.md；后者 §2/§4 明示 S02–07 缺真实逐节记录、S01 只有 E048 H 级摘要。课程内容和复习入口已在，个人证据留空；只在找到可靠旧 transcript 或后续真实迁移时增补。无需构建第二套讲义。T-07：递归 tree（非仅猜路径）检索 retrospective / learner notes / phase2 review，发现 PHASE1_LEARNING_RETROSPECTIVE、C06/AI_INFRA_CURRICULUM_REVIEW、P2 GATE_P2/HANDOFF、C04/C05/C06/C07 findings 等；未找到独立 P2 Learner Retrospective。P2 Gate § verdict/deferred 有技术结论，个人能力可从上述实际行为归纳。尚未搜索所有旧分支或完整对话；R5 可依据实际记录补入既有 Phase Summary/Retrospective owner，不能断言其他位置绝无复盘。

A/B/C 已有 17 核心条目 F01–08/R01–08/FA01。A 无提示独立解释/迁移，B 理解可快速查阅恢复，C API/history numbers/trace 索引。现行 Coaching 取消固定时长；以前 C04 Error Review 的 7day/分钟为历史建议，不构成实时规则。仅 1–2 真正相关自然调用；未测为未知。C04 R4 的一次绿不抵销所有未来延迟测试。新 P3 候选应在 P3 收口按真实迁移晋升少数项，避免将本轮 44 条教学承接全塞 A 类。

## 4. T-01–T-07 / S-02/S-03 判定

|R1 ID|V1.5 特有条款/原始位置|现行 owner 和处置|
|---|---|---|
|T-01|learner/PROGRESSIVE_DISCLOSURE_AND_HINT_POLICY、01_COURSE_EXECUTION_MODEL、D PROJECT_GUIDE/PROJECT_INSTRUCTIONS、templates/CODEX_WORK_PACKAGE/REPORT：小任务、目标/边界、代码/运行证据|AGENTS & COACHING：learner 主导问题/架构/core/先看 raw；旧派单及只回摘要不恢复。低价值机械工作可明确授权。|
|T-02|旧 H0 重述→H1 定位→H2 局部公式→H3 参考解法，未知事实直接教|新 H3 独立 API 示例、H5 完整实现；未知机制主动教授，勿用 hint ladder 迫猜。旧编号冷档。C02 盲读 IR、C03 过度 R=1 和 C04 脚手架是导师失败案例。|
|T-03|learner/ANCHOR_CASES A 同极小 GQA/block，B remote key+local，C 固定 A4000 shape。原件不含固定数值。|A：以现有 P1/实际 C04 fixture 选有意义的 anchor，不替代独立 Oracle；B：P2 真实文本 evidence 更强，但合成可识别性的独特价值保留给真实诊断；C：C04 frozen baseline，hybrid 比同 shape/step，另做扩展矩阵。不可宣称不同阶段原本用了同一个 fixture。|
|T-04|execution_readiness/HYBRID_AUTOGRAD_LEARNING_BRIDGE：非 MSA custom forward+recompute+gradcheck；ctx tensor/metadata、enable_grad/autograd.grad、first order、mixed precision|新 P3-C06 正式合同；本轮只提出教学实例（见 K71）。先普通非线性双输入函数，用独立 PyTorch reference 数值差分/随机 upstream；讨论 requires_grad、saved state、显式不支持高阶，实际 API 由 R4/备课验证。不提供目标 MSA backward 答案。|
|T-05|learner/VISIBLE_MODULES、gates/TARGETED_REMEDIATION_MAP：整机制可见；Oracle 共错→golden，reverse→round-trip，combine→two partition/gradient，manual→float64，production→provenance|现行 Start Card/Coaching 已承接内聚教学，恢复定向诊断反例置入实际消费者，不另建 Dashboard、旧 Gate、复习题配额。|
|T-06|C01 S01–07 Learner Notes 缺段|06_CHAPTER_REVIEW 已补机制入口；个人逐节证据未补，见 §3。|
|T-07|计划 P2 retrospective 独立个人经验|当前树无独立文件，Gate Handoff/C04–C07 记录保留；R5 有依据地补一份轻量摘要。|
|S-02|chapters/P5-C01–C04、PHASE5_HANDBOOK：选真正陌生轴 baseline/runnable、API/tests/call graph→unknown、竞争解释→最小区分、marker/negative/rollback|现行 P4-C03/P7-C04/§5 真实框架，按需恢复 rubric；不恢复旧 P5 可选毕业出口，不由 coach 替 learner 选或给完整地图。|
|S-03|templates/EXPERIENCE_ENTRY、phase4_support/THREE_SOURCE_CODE_MAP_TEMPLATE、旧 P4-C07/P5-C05：symptom→mechanism→test→cost→anchor；paper section/commit local path/evidence/gap；algorithm necessary vs implementation/hardware/production|现行 raw-first/Phase summary、research candidates、总纲；字段有价值，按 R4 actual path、R5 去重增补 existing owner。三源对照 paper H800 / public SM100 / A4000 analog 不混；官方实现仅 learner 自主设计冻结并明确授权、固定版本时读。|

E-06：旧 A4000 N128–2048 等 scope 已由 C04 G8/N8192/k32 实验扩展；只传承资源推理，不使用旧阈值。G-02：保留真实故障 portfolio 的经验结构，不要求固定 3 项或每 Phase 强制已有代码修改。旧 P4 Gate 的核心毕业与 P5 可选已由现行 P3–P7 替代；三代编号按 R1/R2 说明，不能错用旧 P3-C05/06、旧 P4-C01 或 P2-C07。

## 5. 矩阵与残余覆盖

- [教学承接矩阵](MSA_R3_teaching_matrix.csv)：44 条逐知识项，覆盖 K01–K20 和 R2 标 R3 的知识（遗漏检查：无），另含 KL reduction 与三源对照。现行 owner 及人类证据边界有显式列；未来练习均为教学提案。机制先修网络 K01–03 → K04–08 → K09–11 → K12–15 → K20（整合），K16–18 从 R04/F05/K12–13 连接，K19 从 K09–11 连接，非技术硬前置的 P4 inference 不强行依赖 P5 backward。
- [66 个源文件残余表](MSA_R3_residual_source_review.csv)：按 R2 trace 空知识 ID 逐行保留路径/原始 owner；本轮读取 ZIP 原始教学文件、handbooks/gates/templates/execution_readiness 的机制及分组核查历史 audit/导航/旧草案。对原始重复派生使用 R1 owner（未重算 R1 digest）；分组处置不是逐条源码技术验证。未发现必须独立新增 K93 的明确机制，当前只说明本轮审查范围内，并不表示 66 个文件技术条款均已穷尽；superseded 技术草案、旧审计的技术断言和工程条款留 R4，治理/逐项链接留 R5/R6。尤其不以标题扫描替代全文精读：非核心审计、导航、图、模板主要做结构/关键词定性筛查；仍有残余风险。
- R2/R1 原证据原封不动。R3 无新个人测验，无新 GPU 运行，无新论文/官方目标源码读取，未重新审计 R2 92 项全部技术实现。

## 6. learner 待决策（现在不需打断 C05）

1. 同意在 P5-C01 到 C03 自然消费者内保留 integrated forward analog 和 stable combine gradient 的代表性证据，或以其他实际完整消费者证明等价。R5 给具体迁移方案后再批。
2. 同意 KL LSE fusion 必讲核心、专用 kernel/persistent 按测量及实际价值启用；保留通用分布式必修及 MSA-specific 条件化（R2 原提案）。
3. P2 retrospective 只补可追溯的人类行为；C01 S02–07 不猜测。是否另外追索完整旧对话可在 R5 决定（当前无完整原文）。

R4 的独立合同见 [启动 Prompt](MSA_R4_start_prompt.md)。不需要 learner 现在作答，不激活课程，不重新开关闭 Gate。
