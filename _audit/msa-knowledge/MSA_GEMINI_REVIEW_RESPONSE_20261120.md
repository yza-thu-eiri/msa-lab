# 对 Gemini 独立审计报告的逐条复核与合并裁定（供 Gemini 复审）

日期：2026-11-20。输入：用户提交的《MSA-Lab 深度文档同步与教学效能独立审计报告（2026-11-20）》9页，SHA-256 `207407efbbcbddb521e5910f0af7fddafdbed4757a5bcf56af5faf7b688b3211`，已直接读取正文及跨页表格。比较对象是 R6 最终审批包（审计 ref `1e3ed6e74271ee2a429911b8e9423d916db76889`）和正式 ref [30a03c7](https://github.com/yza-thu-eiri/msa-lab/commit/30a03c751590f88d86da14ac001e875ecd20dbfd)，本轮远端确认正式 HEAD 未前进。下文源码/文档行号均以该正式固定 ref 为准；报告行号有漂移时按真实文字定位。**这是对审稿意见的独立回应和修订提议，不是 learner 批准，不修改正式分支，不激活课程或执行 GPU/pytest，不要求再开全库审计。**

## 1. 总裁定与自我纠偏（对应报告 §I/IV）

同意核心批评。R1–R6 的主问题是历史机制是否迁移、原始证据是否可追回，不等于审查当前每一条热入口的一致性。此前在 D7 检查 PROJECT_INSTRUCTIONS 时主要核查旧附件 authority，而未横向检查 L18 与最新教学粒度，确实遗漏当前实际摩擦。D7 的 STATE 零 diff 是在无法充分证明无损删除时的保守实施边界，不应成为长期策略。D1–D7 原有细粒度文本很好地保护技术合同，却不应完整进入热总纲。Gemini 补足了这一维度。接受其「留骨架、砍清单、修短板」方向。

需要纠正两处过强判断：R6 从未证明 195 个文件的所有技术断言穷尽或不存在致命遗漏；它是库存195、92 K项、130主键、66残余（59直接读/7同内容关联），未发现确证 K93+。同理“90%精力”没有实际工时统计，“零干扰”“直接根治”是期望而非证据。不能以另一份过度自信的审计替代原有证据分级。我们应停止扩张范围、做有限生产性修订，而不是追求审计完美。

### 设计原则（两份报告的交集）

- CURRENT_STATE 是动态状态；总纲是能力和必做工程的未来合同；Coaching 是交互与学习方法；当前 TASK/Start Card 决定实际教学、实现和验证范围；Learner Notes/Handoff/progress 分别负责保持与历史证据。不要增加新的日常必读面。
- 区分“从热上下文移除”和“删除知识”。细化至未来备课的内容不能只存在即将删除的 audit 分支。用既有冷档 README 中的简短技术来源/未来消费者索引指回 V1.5 原件及正式证据，必要时在现有 owner 中保留精炼恢复条件；先迁移、后删除分支，不把原审计台账变成并行课程。
- 优先修当前摩擦，其次修未来技术缺口，最后收尾归档。对新增治理约束采用有触发条件的原则而非行数、时间、问答次数硬 KPI。保持 C05-S01 已确认的教学入口、停点、代码权限和冻结证据。

## 2. 逐条核对热入口缺陷（Gemini §II pp.2–4）

### G01｜PROJECT_INSTRUCTIONS：接受，最高优先级

真实证据：[PROJECT_INSTRUCTIONS.md L18](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/PROJECT_INSTRUCTIONS.md#L18) 的“一轮讲透一个内聚机制阶段”，[COACHING_PROTOCOL.md L54](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/learning/COACHING_PROTOCOL.md#L54) 明确 Teaching Stage 不是回复单位，[C05 S01 Start Card L15–24](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase3/C05/S01_START_CARD.md#L15-L24) 同义，AGENTS 教学角色段一致。PROFILE L106 同样指出完整主题渐进、每轮自然追问。矛盾真实；不是 learner 一定被矛盾指令误导的因果实验证据。

建议只替换冲突半句：“按 COACHING_PROTOCOL 的单次讲授粒度分轮讲透核心机制；Teaching Stage 是知识组织单位，不是单次回复的范围，允许我随时追问。” 保留完整因果链、实际表达和深度，不按段落机械分割。不要在平台指令再复制四条详细规则。Git 入口修改后由 learner 在 ChatGPT/Gemini 项目设置同步粘贴，不能声称改 Git 已自动改平台。实际教学仍按当次 learner 明示要求和停点；不借纠偏回滚 S01。

### G02｜CURRENT_STATE 瘦身：接受目标，修订实现与验证，不接受无条件删除

固定 blob `e91a9f93b27137f9f9fc4c97de6075bcc77f5185`，178（含末尾空行）确实冗长。原 consolidation plan L168–187 是 2–4KB 的粗目标，明确非严格行数 Gate。当前 C04 已关闭，L48–70 的旧 pending/next command 有误读风险。

独立对照结果（非“100%逐字相同”）：

| STATE 范围 | 已核承接 | 裁定 |
|---|---|---|
| L3–38 YAML / L40–46 当前授权 | C04 Gate、C05-S00/S01 日期和授权 | 全部字节保持；非改写对象 |
| L48–53 C04 S01–04与复习 | C04 progress L54–132，Learner Notes/S03 Error Review | 历史可折叠，但保留 R1/R3/R4 的真实保持差异，不以单句“已掌握”替代；迁前核细节 |
| L54 E/F及 preflight | progress L215–240（E/F、local raw 状态），L259–264（139失败与正常 preflight）；HANDOFF L16–23（后续实证） | Gemini 给的 L259–419 并不覆盖 L54 的全部语义；可通过扩展 owner 范围解决，不能仅对给定区间删除 |
| L55–60 Stage A/预热/固定顺序/ABBA/独立进程/参数化 | progress L274–328 核对对应章节及报告 | 冷移索引；保留首次 native crash 尚无根因、旧协议被替代、不能把 prewarm/Graph 声称生产稳态的最终边界 |
| L61–69 B0–B8 | progress L331–401，各 review；例如 B0 首样本、B5/B7 smoke-only、B7 SSH 失败非GPU失败 | 核对对应 run 与当时停止/放行决定后可折叠，不能重新激活历史命令 |
| L70 理论 FLOPs/Headroom | progress L413–419、S05_THEORETICAL_WORK_AND_HEADROOM、C04 HANDOFF | 同意折叠，区分有用/Tile/实测；保留曾需要 learner review 的历史事实 |
| L73–82 路线与位置 | 当前总纲、正式回访 R、Handoff | 保留简洁路由、R成本条件、A6000 每轮 preflight，不再复制课程表 |
| L84–140 P2与C01证据/限制 | P2 Gate Handoff、P2交接、Router playbook、C01 Handoff/原始证据 | 原 R6 识别固有风险；受控折叠，保留关键未证、checkpoint及训练回访恢复条件；不要误删 L138–140 的 +900 未执行/重开条件 |
| L142–150 10月29日运行观察 | C06 progress L521/554/577，C07 progress L129，另见 C06 progress L782；有端口对应但未证同一时点三服务/无匹配进程的完整重复 | 精确快照冷移到 C06/C07 历史记录（可保留固定 commit 原段引用作为证据）；不在 STATE 挂当前端口 |
| L151–152 0.1× decay run | Router playbook L359：退出原因未确认、最后290000 | 不是可扔掉的瞬时快照；须维护历史异常与恢复边界 |
| L154–178 冻结、读取、C03及C02历史详情 | AGENTS 冻结与读取规则、各 HANDOFF | 冻结/授权等不变量保留或链接唯一 owner，确认历史特殊事实完整承接后折叠 |

这里我纠正 R6 零 diff 的建议：**授权后应允许 STATE 正文瘦身，但 YAML、当前权限和课程语义零变化。** 目标是“新对话正确恢复”而非约80行。建议结构：原 YAML；当前 C05 及 Gate/权限；短历史证据表（只保现阶段易被误判的限制、R与硬件条件）；固定的 Handoff/旧状态链接。每个删减段有 durable owner 或迁入原 owner 的事实；优先保原文字面做一次 lossless cold move，而非长时间证明所有句子重复。迁入时注明历史日期；无新 owner 的唯一事实不删。固定旧 ref 30a03c7 的 STATE 可以用作历史恢复指针，不作为默认热读取。变更前后 diff、YAML逐字节一致及 current authorization 的语义对照必须全部过；不追行数硬门槛，不为瘦身另开轮次。本次只读复查未进行完整逐句 diff、没有具体删段已应用或承诺尺寸。

### G03｜根目录 findings/progress：接受归位，不接受直接删除

实际读取根 findings.md 65行（blob c704cb114f9b4496271bee6a48dbd4e8f708a71b）、progress.md 36行（e362c0139d4ac18f9238edb1cb7973d864302ccb）。确属 C01 已关闭历史；AGENTS 已要求 chapter-local planning。仅此两个文件的存在不等于运行中的 planning 一定误用，但会提高误选风险。尤其 findings L15–18 learner 地址映射与双合法输出语义、L29–51 安装/权限失败及共享 A6000 当时忙碌，progress L13–22 用户禁止升级 Driver/Toolkit、安装包校验及失败尝试，L26–27 真实修复记录，都不该被 e.g. 最终 coalescing 数值报告替代。

建议移动原文件（保持字节）到既有 `docs/course_context/courses/phase3/C01/findings.md` 与 `progress.md`；固定 ref 下这两个目标路径均返回404，实施前复核当前 HEAD 和重名风险。C01 HANDOFF 增一个“历史工作记录”导航；C01联合review L65 现有根 findings 链改章内路径（或固定30a03c7旧路径）；检查所有消费者后清除根路径。不恢复 active planning、旧 task_plan 或安装/切分支指令。引用搜索不全，实施时用 git grep 核全部引用；不能把 Git 历史存在等同于未来能找到知识。

### G04｜C04 Notes 与编号：接受，补充反向审计

实际位置不是 Gemini 给的 L211–212，当前固定 blob `25ae2fa231233059b433d910664f6d0f60604aa1` 共178行；真实在 L157–158。L143 已有正确 P5-C01/C02。L157 “C05/C06/P4每次改变owner”并非全部过期，因为 P4 stateful attention 确实会换 owner，改为“C05/C06、P4-C03、P5-C02 等实际 ownership 变化时”；L158 “P4 在 backward 中”明确改 P5-C02。不要对历史编号全局 replace。PROFILE L229 的 C06/P4 概括也不应机械改为 P5：明确 C06/P4-C03/P5-C02 同样消费即可，若已有意义则无需变更。以新总纲§7和具体语义为准，避免另一次全库扫。

### G05｜Knowledge Retention：接受，且同步来源和能力边界

实际 L67/L73 两个 `## 5.`，L80 `## 6.`；L71 的20分钟字样（报告行号偏移）。改为5/6/7；“不因 Phase 增多而机械延长滚动抽检，优先实际薄弱点与自然消费者”，不设固定阈值。COACHING L362–366 已给相同原则。PROFILE L223 仍存旧“试行”时长（5–10、20、45–60分钟），有历史意义，建议加一句“当时试行设定，当前以 Coaching 的无固定时长为准”，不是删历史。F06 L28 增“C04已完成同对象独立基准/理论与物理IO调查，Q重复LDSM与逻辑复用不同；独立新配置优化/迁移未证”，链接C04 HANDOFF/Notes；不升级绿色、不增加复习条目。F01/F07 等已有跨阶段消费者，不为了齐整扩容。

### G06｜C01 联合 Review：接受且加强链接耐久性

真实链接 4 个指向历史知识分支：L3/34/112 W07，L26 W08；另 L65 指当前 learn/phase3 根 findings。L81 raw 未备份，L94 再次保留未备份边界，L95/C02 的预备能力与 L104 仍写 C01 complete/C02 planned_not_active。这些数值与旧时态在本文件的历史性质中可解释，但不是今天的状态。保留历史日期，L81/94 附现行已核定范围、L95/L104 改“当时……；当前只读 CURRENT_STATE”；C01 HANDOFF L7 同样加“关闭时”。

已直接读取固定 commit 的目标文件：W07 `371e5ff0614ab5f90fba251c62a9807a045e1689` 下 `docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md`（blob09aaabe6f5189344e975d767b94b932810e931ac）；W08 `1a57a7150de3d029eab54a66243a21ace8edfc69` 下 `docs/knowledge/workstreams/W08/EVENT_LEDGER.md`（blob78b7ab6a51337b72102f4a4f8155fde1b8a348b1）。改固定 SHA 并标 historical/摘要证据来源。注意 SHA URL 只能解决分支名移动/更名，不能保证未有可达引用的 commit 将来不被 GC。建议 Gemini 的 integration-staging 冷存保留；W08 如有清理需求，先确保固定 ref 可达或把必要历史摘录/来源证据冷存至正式 retained owner。不能只固定 SHA 就承诺删一切分支。当前不需要对 W08/P3 过去对话重新取证。

### G07｜Tiny routing spec / Planned API：采纳历史标记，拒绝把技术机制废止

实读 `docs/TINY_ROUTING_TASK_SPEC_DRAFT.md` L3–24：唯一远程 key/值、distractor、已知 oracle 是可识别性的实验设计，当前 P2 实际采用真实文本；“被替代”的是默认训练任务，不是该合成诊断思路，且未独立核准10月9日精确替代时点。顶部：“Historical early draft; not current required training path. Synthetic known-oracle diagnosis is optional when an actual hypothesis needs it; see P2 handoff.” 保留 K69。

`docs/PLANNED_API_MIGRATIONS.md` L7–8 的类名是历史预计接口，与现 support/selection tensor合同不同；L13 已标 11-18 编号变化及不预定义未来 API，因此不应整页标完全无效。顶部：“Historical API migration sketch, proposed types not adopted in frozen P1/P2 paths; future interfaces designed per actual task.” 实际合同由冻结源码/现owner提供，不要求补 class。保留 differential tests 原则。本轮未穷尽全仓历史分支 class 定义，所以不称从未在任何历史 commit 存在。

### G08｜模板与旧摘要：采纳，保留可追溯性

TASK_REPORT_TEMPLATE.md 74行的旧结构含位置、intent、命令和证据；合并计划 L320 将其列清理对象。Coaching L76–99 已统一记录原则。实施时 git grep 确认现 consumer；无必要时移冷档或加历史标记，不恢复模板生产。若仍有活跃调用则改调用入口再移动。PHASE1_SUMMARY 顶部 FROZEN/历史导航声明采纳；保持数学、已验收结果和旧末段原话，不用现行课表重写历史。两份 consolidation plan 标明历史整改计划和已落地/未逐项核证，不改原 PROPOSED 字样来宣称全完成。

### G09｜P2/C01 Handoff 归档更新：采纳并保持证据范围

P2 Gate HANDOFF L85–92 明写 local closure commit 未 push；当前 STATE L131–132 有源代码 push 记录，但运行数据/权重不能由此推出。沿用 R4 远端 pinned tree 和 R6 定点证据：paired metrics、preparation manifest、7×4 batch JSON/summary 已可读；checkpoint权重未见，非永久丢失；77 tests 当时报告，非本轮复验。C01 HANDOFF L17 与联合review L81 同样应加日期，只有 run `20261031_215115_6701` 的 R4 已读范围（4/32 sectors/request，0.688128/0.697120ms 等），不涵盖本地所有 P1 Chrome trace。C04 既有完整报告时仅补 R4六组/720样本复算边界和固定源，不把历史失败或当前性能限制洗白。不要新建独立归档状态表。

## 3. 技术源码核查与 R6 D1–D7 修订裁定（报告 §III/IV pp.5–7）

### D1｜接受瘦身；必须保证真实 split-forward 消费者及 gradient 不被削弱

原问题不在于要求“特定 production analog”，而在于现总纲P5-C01 L93只有 reverse map/edge cover、P5-C02 L94 的 partial/slot/combine 是梯度 ownership 的备选；这并不能推出存在一条真正执行的 split-forward O/LSE combine 链。冻结 P1 unsplit backward 和 paper候选也不能抵扣。Gemini 的两句契约保留了要害，但“验证”可能退化为阅读/手算或孤立测试。建议最终短句：
- P5-C01：“设计并实现代表性真实消费者，串联 reverse/worklist→分块工作→partial O/LSE→stable combine，验证有效 support exact cover 与独立 Oracle O/LSE 等价，计入 metadata/workspace/完整执行成本；已有等价实证可复用。”
- P5-C02：“验证含 grad_lse 的 split/unsplit 梯度等价，区分 forward partial combine 的反传与 dKV 并发写回归约。” P5-C03 已有完整训练，不重复段落；需确认所承诺 backend 的完整成本含这条实际执行路径（若选不同等价实现明确支持范围）。
 
为何保留：若局部 O_i 已归一、L_i 是同一行分区的自然对数 LSE，L=logsumexp_i L_i，w_i=exp(L_i−L)，O=Σw_i O_i。给定 g=dO、u=dL，局部 dO_i=w_i g、dL_i=w_i[g·(O_i−O)+u]；这不是 dKV 对共享地址的 scatter/add。重复 edge 会改变分布；漏 edge 使输出错误；空分区和全空行需分开处理；slot重排、累积dtype、padding/重复读、构建及部分状态 workspace 等属于必要的实际验证维度，不是必须指定API及tile。公式用于审议，不提前将目标实现泄露到 C05 教学。详细恢复入口放入既有历史档案 README 的“P5 chapter prep”指向 V1.5 phase4_support/QKV_OUTER_IO_AND_COMBINE.md、execution_readiness/PHASE4_MINIMAL_PRODUCTION_ANALOG.md、GATE-P4.md 和正式 research candidates R02/R05，并注明由总纲决定必做、旧Gate不生效。这样瘦身不会使 D1 变成下一次考古。

### D2｜接受瘦身，精确机制必须是同支持集的数学合同

推荐：“掌握同有效 support 下 Main per-head LSE、Index selected LSE 的精确 KL 概率重建、有效支持 reduction 与梯度所有权；专用 KL kernel/persistent 仅实测瓶颈、适配工具链时深化。” LSE不是 logits 的替代品；必须有 token logits 或可信 recompute。同支持集每头的 exp(score−LSE)，然后 mean over GQA heads 得 teacher，Index per-block LSE 在互不重叠的 selected tokens / 相同mask scale下 logsumexp 得归一因子；BlockMax 无法替代。teacher detach、shared-input detach、valid row mean/layer aggregation 已有 P2 事实但不是 fusion 证据。备课使用旧 KL LSE 章及 R4 K16–19 的实际 P2 reference、未来 P5-C03；静态 forward chunk与动态领取不是同一个承诺。把准确归一、空行、极端值、同support scalar/gradient parity作为备课恢复条件入冷索引，不在总纲写固定检查表。D2 不使 specialized GPU KL 实现变硬gate；可信完整 GPU 训练仍是现主线要求。

### D3｜采纳，增加实际源码语义边界（不能轻率修 Bug）

1. engine.py L185 的 scheduler 目前是恒定 LambdaLR；L186–188 仅 CUDA float16 开 scaler。L354–355 先拒绝 nonfinite total_loss，但有限 loss 仍可能产生 overflow gradient。L357–381 经 unscale/clip 后 scaler.step/update；L405 scheduler.step，L409 global_step++，L410–411 tokens_seen+=batch*seq。L249–251 mode读取当前step，mode.py L4–9、L20–24、L36–41 仅 scheduled policy 按 step 切换；full_only/fixed_per_layer 无此切换。P2-C05 findings L21 原明确 completed optimizer steps。因此风险比“未来才有”更具体：原合同与 FP16 skip 分支可能不一致；尚未观察实际 skip，也不证明历史 BF16 run受影响或当前恒定LR数值错误。若 schedule 依尝试/消耗 token，则 skip 并不一定应阻止其推进；关键在明确 attempt/update/tokens 三个时钟与消费者、mode/scheduler/checkpoint/resume 公平合同。P3-C06 备课核 scope 并设计最小 overflow 注入（观察参数/optimizer状态、scale、mode、schedule与计数；恢复后等价）；若没有 FP16 执行路径，可在真实 P5-C03/C04 消费时验证，不为 C05 或 BF16 hybrid 先重构 trainer。保留 current frozen 证据；未来首次明确实现选项后再授权。
2. support.py L61–66 要求 Nq=seq_len，L230 用 token_ids<=query_idx、L240 clamp。是真实有意窄合同，不是 bug。新的 cached query 可以是局部 q=0 但 logical q=100；不得拿页 slot 或本地 row 0 作位置。P4-C01 明确 logical q/k、RoPE offset、Nq/Nk，P4-C03 直接消费非连续页且 Dqk/Dv 明确独立轴/实际支持范围。不同 Dv 可是有效数学但不承诺未经测试实现。保持冻结 Oracle 文件零 diff，新的适配与独立 oracle 到章前决定。
3. C06 保留真实正/负 execution marker（既然现 C04 standalone，不以模型 loss 或 fallback PASS证明GPU已消费）、unsupported scope拒绝/回退与 rollback、autograd ctx vs trainer checkpoint 的语义。非 MSA autograd 教学桥是**新机制的独立小例**，不是 pre-completed MSA scaffold。用最小可导函数讲 forward/backward、save_for_backward/recompute/gradcheck；如果 learner 已有实证熟练，可缩短，而非强制新增 S 或 gate。精简放 C06 一句范围，具体 overflow test/marker 字段延后。
4. reference/AGENTS validation budget L12–25、kernels/sparse_metadata/backward README 当前编号已同步；integration README L3–4 只是通用 registry/同模型路径合同，无相冲突编号（不称它一定被11-18编辑）。同意无需现在动 src/ 下的任何文件。

### D4｜采纳瘦身，不取消 MSA 专项知识

P7-C01 L121 已有 global batch、梯度、state/checkpoint、failure；增加一句“明确 rank ownership、全局指标的正确分母及 per-rank 状态恢复”；global metrics 应按样本/token有效计数 sum/count，而非盲目 mean of means；均匀等长时才可简单均值。MSA-specific remote selected block、路由代价、全局 LM/KL denominator 作为 R04 真实需求触发，需与 distributed state+algorithm ownership 分开，不硬加 P7 子章。Infra 固定ref仅 Lesson01 rank身份与副作用控制，本轮不外推独立贡献、DDP/NCCL能力；未来有真实独立项目 evidence 时再抵扣，且只抵扣等价能力。不把 R04 的研究候选晋升必做。D4 可删原总纲长句，保留冷恢复和技术边界。

### D5｜采纳；CPT 不是回访 R，value-head 不是 final recipe

补 MSA_RESEARCH_CANDIDATES §5 的 Dense→MSA CPT 独立候选（参数复用、新Index初始化、schema、共同anchor与转换前后完整成本），保持现总纲 R 的六模式、预算、公平性、四层及no-warmup，不视 CPT 为必修或替代R。K23 锁定 R4 已核 v2 Appendix B.2 pp23–24 Eq17–19/Fig7 与 C.3 pp29–30 Table6，早期 value-head/后续消融与最终 recipe区分；不重读论文或声称当前实现验证。建议在实际 P5-C03备课链接候选注记，而非总纲再写全部历史演变；冷索引明确未来消费者。Gemini 的“误读风险彻底锁死”不是可证结论；只能减少误读概率。

### D6｜接受拆分，与下一节四条教学修改合并；拒绝增加通用记录字段

P2 retrospective（C04 gather/empty/two detaches、C05 state、C06真实行为（findings L437–444、518–526、678–685；progress L118–119、153–158、230–232，分别支持质量传播判断、mass-Oracle 边界、共同 anchor 轨迹设计及实际实现/训练），C07 dual path/T2C/阈值纠正（findings L53、89–108、157））和 C01 S01–07真实证据入口按 R6 最终包保留，补 G06/G09，不能把历史摘要当无提示通过。C04 六组数据已有报告，避免重新复制长表。原拟通用“fault→最窄反证→修复→新代价→迁移”和 scope→call map→marker→negative→rollback 等作为未来特定实际调查的可选恢复提示，不变成每章额外字段；Coaching L83–99、L222–249 与 curriculum L141 已有真实证据和收口约束。三源 paper/public/local 来源在真实对照里不可混合，这个要求已存在，不复写。D6 的实际教学增益来自后文四条，不来自记录量。

### D7｜接受修订（尤其 G02）；压缩总纲中的三代映射

 §7 原只覆盖 dbe2d49 前代，此次只补一条 7月 V1.5 版本提示及冷档 README 链；三代完整表留冷档。G01/G03/G07/G08纳入，与 G06 相互配合。STATE 允许安全压缩，当前 YAML/授权零变动。不要改课程激活或已有历史 gate。归档 ZIP 校验失败则不删除；另保留审计的最终“批准↔落实↔证据来源”短记录于正式冷档，非整分支 merge。Gemini 报告本身此次由用户附件提供；本文件固定其哈希，暂不保存 PDF 二进制（工具只支持 UTF8 写入）；后续需保留报告原件可由 learner 自行随档保存。

## 4. 教学四条逐项裁定（Gemini §V pp.7–8）

这部分是本次审计对近期真实学习最高价值的增量。但必须对应实际卡点，而不是把所有互动硬规则化。证据：C04 Learner Notes L157–159 的 P0 Tensor/ownership、状态和 P1 profiler；C04_S03_LEARNER_ERROR_REVIEW L11–22/L35/L51–56、L168–170 明确导师题面、命名、脚手架泄露也是错误来源；C02 Learner Notes L43–60/87–142；Profile L75/106/219/229–231。不能将一次引导式理解升级为独立保持，不能把 learner 难点归结为“努力不够”。

### T1 ownership 口头契约：接受，非每个API或 kernel edit 的硬门禁

四项非常精准：global axes / CTA fixed axes / Tile展开轴 / 输出writer。C04 从 Dense FA2 的 M=token 惯性迁移到固定 q 的 M=head 正好是 owner 改变后旧矩阵意义失效。四项不能漏掉 partial 的 owner 与 reducer/final writer（否则 split backward/runtime 的真实并发恰恰无唯一单 writer），另外区分地址合法性、语义 ownership、padding/选中状态。建议在 Coaching architecture-to-code 的已有 design gate 或 shape ledger 条中增加：
“发生新的 ownership/轴映射时，在表达索引或动核心实现前，learner 用短口述/手算重建全局轴、固定轴、Tile展开轴及最终/partial写入所有权（必要时给出有效坐标/归约消费者），Coach仅检查缺失不变量；已明确重建的不重复。新机制先教，非语法变动或每个tl.arange不设门禁。”
作用是让 learner 在写代码前自己抓住数学语义变化；30秒可作为轻量示例，不做时间评分。用未涉及 C05 目标方案的独立二维 reduction 对照教学，再由 learner 自主提出 GQA 设计。

### T2 单 Lane 极小切片：接受，但限定“空间/布局新表示”，按证据逐步撤除指导

raw-first != blind-first 已由 C02 learner notes L43–60、Profile L219 验证为有效的即时学习改进；不是已验证每种 IR 都必须从一条 Lane 开始。对 blocked layout 真实元素可追踪到指定 warp/lane/元素（必要时先说语法/layout类型）；对 MMA 类型不能直接套 blocked 映射，若具体架构/fragment映射未知就明示未知，采用真实指令 operand/逻辑 tile/warp级片段与可观察 evidence。PTX虚拟寄存器不等物理reg；单lane不能证明跨warp归约或barrier安全，后续扩到warp/CTA、完整IR与原始资源证据。Profiler 不一定存在 lane 维度，先讲一个真实 counter 的对象、单位、分母。 
建议优先在 CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md 既有按需补位段补下句，Coaching L241–247 已有领域指针，通用协议不重复细则；若需通用原则，仅加短语：“陌生IR/layout/Profiler表示，先说明最小语法和一个可追溯的局部锚点（如具体 warp/lane 的元素/一次load、一个operand或一个counter），再进入完整原文与跨层解释；随熟练度撤除导师导航。不能把抽取摘要代替原文或以单切片推出全局性能。”
这是主动教学支持，不是 coach 永远选字段，更不是提前给 C05 目标答案。

### T3 关键预测点：接受方法，反对固定‘连续2–3次继续’自动出题

用户明确偏好连贯机制学习、必要知识先教、不要把一节拆成多次问答。连续说继续既可能表示理解也可能只是希望完成因果链；它不是学习失败证据。预测点有价值的条件：必要机制/约束已给，learner 即将用它作实际设计或存在一个足以改变结论的反直觉分岔。例如在已学 block/warp资源后，给出明确SM86上限、每CTA线程、regs/shared与粒度条件，让 learner 预测哪项bound会先变、什么需要实测；如果约束不足，回答“不足以确定”是正确，不预设num_warps越低越好。不能用未讲授 compiler规则考人，不用同日听讲替代延迟提取。建议合并 Coaching L54/61：
“在已有机制即将进入关键设计分岔、且 learner 尚未独立应用时，提供足够输入做一次低成本反事实预测，随后解释/校正；不按回复次数触发，不自动附题，追问优先，learner 明确继续或跳过时不将预测变为强制门槛。独立预测、带提示恢复与仅听讲分别记证据。”
既避免听懂错觉，也不与新版单次讲授规则打架。未来以 C05 真实设计复用中 learner 自主解释是否提高为判据，不加新的考试或量化评分。

### T4 局部卡壳止损 + 自检句：部分接受，保留核心实现权限边界

已有 Hint ladder L335–346 明确 H0–H5、自适应、H5需显式请求；L286 “不重复无效提示”；L70 不设僵硬小时阈值。对同一局部卡点反复尝试2–3次或明显摩擦可以作为诊断信号，不能自动授权 H5 或整个目标算法实现。先区分缺新知识（直接讲）、API（H3独立例）、known concept提取（H1/H2）、真实设计缺口（只提示最窄不变量）；必要时给该局部最小答案，并让 learner 独立重建下一步链路，不要求马上再次考试。若短板涉及本节核心自主设计，不经 learner 授权就不替其整体分解，而用非目标 worked example 或经 learner 明示提高支撑；区分帮过与独立完成。对有复用意义的真实错误，收口记录一句可操作自检，比如“先标 M 是哪条全局轴，再写 arange”和“核对 global-valid 与 CTA ownership 而非把二者混同”；普通 typo 或已解决 API 不逐条归档。题面模糊/导师错误先修教学，而非归责 learner。拟将上述一句原则加到 Hint 梯度处，复用已有 Review 的真实卡点字段，不再加日志字段。

四条共同验收方式：不测“讲得更少/更快”或每次30秒；看真实 C05 操作中是否能在明确语义后独立产生轴/owner模型、提出可证伪资源/IO预测、找到并解释 raw 证据、及时跨过局部 API blocker、仍保持核心设计权。尚缺独立迁移证据，应用并不等于规则有效性已经证明；章内实际反馈调整，不新增Gate、不回滚当前S01。

## 5. 合并后实施路线（报告 §VI/VII pp.8–9）

接受三波次，不增加 R7/R8；本文件即对 Gemini 的反馈，不等待全库审计。区别：**本轮 learner 仅授权把回应写入审计库，不是批准 Wave0/1/2**；不得把 Gemini 的“批准”当 learner 的审批。

- Wave0（可单独先授权）：G01一处粒度修订；T1–4合并到 Coaching / 现有 CUDA 领域 playbook 的相应 owner 段落，不另建教学章；G04/G05语义/编号/旧时长和 F06证据。复核 C05 Start Card 不随改动重写、无再激活/重讲；平台项目说明由用户同步。用户若优先继续学习，可仅修G01，其他不阻塞。
- Wave1（一次独立 docs-only 变更/PR，用户批准后）：D1/D2/D3/D4/D5短契约、D6/D7及G02/03/06–09。落地前确认最新 HEAD 和本地 checkout 边界，不新建未授权 worktree/切分支。尽量只用现有 owner；历史 archive README 追加一个精炼三代索引＋备课/证据指针，不复制 130行台账或未来 TASK。明文验收：git diff --check；`src/`、`tests/`、历史raw、learner owned源均零修改（包括不以 README 修改打破本轮范围）；STATE YAML byte-identical、current语义/激活权限不变；检查所有变动链接（不仅抽查）及根历史文件移动逐字节一致、新路径存在、所有活跃引用切换；历史证据状态带 dated caveat；批复过的必做能力不被瘦身遗漏，若发现冲突停止该段而非扩大范围。若 SHA 单向引用不具备可达性则保留冷分支或搬必要证据。文件删除/压缩以可定位内容为条件，保留可逆 patch。无需 GPU/pytest 来证明 docs-only；不能声称这些运行已通过。
- Wave2：现 archive ref 的 ZIP connector 返回空 base64；在明确正式 checkout/实际远端版本后，执行 Gemini 给的 `sha256sum -c ARCHIVE_SHA256SUMS.txt` 与 `unzip -t MSA_LEGACY_PROJECT_ARCHIVE_2026-07-26.zip`，另将ZIP提取至独立临时目录执行 `sha256sum -c ORIGINAL_FILES_SHA256SUMS.txt` 核实13原件，与 R1/R6一致。外层hash/CRC不替代成员 SHA。先确认批准的知识/独特审计结论和稳定索引已实际迁入正式路径，审计响应/审批决议可永久定位、未迁移债务有owner；最后另经用户明确同意才删 audit 分支。integration-staging 按冷存保留，不 merge；W08 固定链接保留可达性。不要删本地唯一原件、无备份权重或其他 knowledge 分支。90行用作软健康信号，不硬卡；Chapter Gate后及时把已关闭历史细节归原owner，STATE只留恢复所需，按真实消费者检索即可。

## 6. 请 Gemini 复审的有限分歧（不是请求再开审计）

我赞同 Gemini 的主方向，其余需要它针对收敛版提出明确异议或认可：
1. D1 瘦身是否仍明确锁定“实际实现/consumer + 独立 Oracle + split backward”而非数学理解或孤立 dKV reduce？D2 “同support与per-head teacher”是否足够避免LSE误用？冷索引能否保证备课恢复，而不堆热总纲？
2. G02 的折叠方案是否保留 L54 E/F 的原有承接范围、10/29 唯一进程快照和 decay run 历史边界？是否同意迁前逐段/迁后验证而非无条件删？G03 是否同意原文归位而非只依赖 Git history？
3. G06 固定commit与历史证据可达性如何保证？是否同意保留 W08 消费源或先冷迁必要证据、再考虑清理？
4. D3 是否同意 scaler 只在 CUDA FP16 path 有风险、现 scheduler恒定且 scheduled mode才用step切换，需明确定义 attempt/update clocks 而不能即刻改源码？
5. T1–4 按真实触发、导师教学责任和撤除提示，而非固定次数/秒数的强制仪式是否更契合既有学习合同？能否指出遗漏的高杠杆机制而不增加通用格式？
6. Wave0/1 是否可以在 learner 许可后收敛到一次性最小修改、保持当前 C05-S01，而不再开启长期考古？

复审如无实质反例，不要求重跑 R1–R6 或新增理论文档。最终结果应是批准/修订/拒绝的有限变更与真实验收，而不是报告长度。当前状态仍为 LEARNER_APPROVAL（待 Gemini 往返与 learner 决策）；无正式修改、无运行结果、无新的个人能力结论。