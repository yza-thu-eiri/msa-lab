# R6 · 最终分组审批包（未授权迁移）

固定课程 ref [30a03c751590f88d86da14ac001e875ecd20dbfd](https://github.com/yza-thu-eiri/msa-lab/commit/30a03c751590f88d86da14ac001e875ecd20dbfd)。R5 同基准。YAML active P3-C05-S01、status p3_c05_s01_active，未写 learner Kernel、未执行 GPU，不激活 S02。本轮新文件仅在临时目录。**已进入 LEARNER_APPROVAL；此文件仅请求批准，不授权实施。** 下述文本是最小拟议增量（不应用）；同义部分删掉而不是重复课程行。所有历史引文在原 ZIP 中可恢复。

## D1 — integrated forward 与 gradient（建议接受）

现行总纲 [§4 P5 C01/C02/C03](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/learning/AI_INFRA_CURRICULUM.md#L89-L98)：C01 已有 reverse map、确定性边覆盖、uniform/hot-block、构建与负载；C02 已有梯度 ownership/recompute/atomics/partial/slot/combine；C03 已有完整训练。R02a/b 在 MSA_RESEARCH_CANDIDATES L23–26、L49–53 有 forward candidate 和 IO ledger，非必修集成证据。历史 GATE-P4 的 V1.5 附加证据和 LEARNER_JOURNEY_SIMULATION 的 Phase 4 §1 明确要求一条集成 analog；不以冻结 unsplit 或 dKV write reduction 抵扣。

- C01 行末增：“用代表性实际消费者串起 reverse→worklist→离散 Q gather/query-head packing→静态 skew chunk→唯一 slot/count→partial O/LSE；核有效 edge exact cover、padding/重读及 workspace。具体 packing 与接口由 learner 决定。”已有 reverse/构建不另重复。
- C02 行末增：“验证局部归一 O 与自然对数 LSE 的稳定 split combine（含 grad_lse）及 split/unsplit 梯度等价，覆盖空或非法分区、slot permutation、重复/遗漏、极端值和精度边界；不同于 dKV 写回归约。”
- C03 行末增：“在真实消费者复用整链或等价实证；完整成本含 metadata、partial、combine。” 不通过否定已有 P1 来要求重写 frozen；P4-C03 若有同等实际 split consumer 可抵扣。
- 验证：相同有效 support、独立 Oracle，round-trip、fault injection、形变、O/LSE/gradient parity，完整执行账本；风险：拆碎成单项练习或用研究候选冒充实现。回滚：只撤本组总纲追加句，不动代码、顺序或已有 Gate。

## D2 — Sparse KL LSE 机制（建议接受）

总纲 P5 C03 已规定完整训练；retention R04 已规定 teacher probability average、dual detach；P6 C04 已条件化 persistent，不重复。历史 EXECUTION_READINESS_AUDIT V1.4 指定 BlockMax 不足，GATE-P4 列 KL LSE fusion；R4 已区分 K16–19。
- P5 C03 追加：“精确解释 Main LSE 重构跨头 teacher、Index per-block LSE→selected LSE、mask/scale、valid token/group/layer scalar reduction 与梯度所有权，以及 save/recompute 代价。静态 forward chunk 与动态 backward 工作领取分开；专用 KL kernel/persistent 仅真实瓶颈与适配硬件时深化。”
- 验证：同支持集独立 KL scalar/grad parity，不用 BlockMax 代替 softmax normalizer；全空/极端数值单测。不能用 P2 一般 KL 证明融合。回滚同 D1。

## D3 — C06 dispatch、P4 position / Dv（建议接受，实施待证）

总纲 L71 已有 hybrid、梯度、短更新、NLL、resume、fallback 和完整 step；P4 C01 已有 RoPE/position，C02/C03 已有 logical/physical mapping 和 position/mask。旧 GATE-P3 / journey Phase3 真实执行 marker、普通 autograd 学习桥仍实质细化。
- P3 C06 行末：“以真实模型正/负 dispatch marker 证明 GPU forward 被消费；unsupported scope 显式回退或拒绝并能 rollback。区分 autograd ctx tensor/recompute 与 trainer checkpoint；核 scaler skip 下 global_step 与成功 update 计数。非目标函数的 custom autograd/recompute/gradcheck 作为备课教学桥，不提前写实现。”
- P4 C01 追加：“明确 logical q/k position、RoPE offset、Nq != Nk；position 不由物理 slot 推断。”
- P4 C03 追加：“明确 Dqk/Dv 独立轴和支持范围；承诺不同 Dv 则增独立测试，否则标 scope。” 不重复页表/position parity 条款。
- 验证：真模型 marker、unsupported dtype/layout/shape negative、gradient parity、短 train/eval 与 resume；incremental chunk、随机页映射和位置独立 oracle。历史 raw P1 等长、无排序强制不变；不在现 C05 引入 C06 TASK。K81/E-02 是未来证据边界，不是旧 API/目录恢复授权。回滚只改追加文字。

## D4 — 分布式（建议接受最小增量）

总纲 P7 C01 已明确 global batch、gradient、checkpoint/failure、真实拓扑和独立证据；C02 已含 PP/CP、C03 已含 state transfer。候选 R04 communication-aware routing 已登记。故不重复通用 DP/TP/PP/CP 定义。
- P7 C01 追加：“明确 rank ownership、global metrics reduction、per-rank RNG/data cursor 和故障恢复的实际证据，区分全局 batch 与本地 batch。” P7 C03/04 追加：“remote selected-block 请求、全局 LM/KL denominator 和 routing metrics 为实际需求触发的 MSA 专项 R04；不替代通用必修。”
- 独立项目抵扣已有 §3/§4，不重复改课；只有固定源码/命令/raw/learner 贡献才判断。外部 Infra@1b1610a8a1809f0c9f0d161096d5a90a2db057e5 已核 Lesson01 identity 源码及两份实际输出；仅证明 rank identity/rank0 文件副作用，独立贡献待证，DDP/collective/GPU 训练不抵扣。风险：从论文架构推定实际通信，或者以 MSA 专项可选削弱通用训练。验证真实拓扑/collective/通信 timing、分母、恢复；回滚仅撤新增范围。

## D5 — CPT 与 R、条件候选（建议接受，保留 R）

P2_TRAINING_TO_P3_PLAN L27 已辨旧 C07 与新 C07，L102–141 明确 R，L167–173 明确 CPT 研究储备。总纲 L100 保留 R。故不在课表再定义 CPT 章。
- MSA_RESEARCH_CANDIDATES §5 后最小新增：“Dense→MSA CPT（2026-07-26 V1.5 P2-C07）：独立迁移候选，旧参数复用、新 Index 初始化、schema、转换前后同 anchor 对照及完整训练成本；不替代 R。” 研究候选同义 R02/R04/R05/R06 保留；不新建固定 small-k/PDL 实施章节。
- K23 明确在 MSA_RESEARCH_CANDIDATES §5 后独立 provenance 注记，并在总纲 P5 C03 行末链接该注记作为实际训练消费者，文字：“早期 Index value-head 与 warmup 后 mixed ablation 分别按 paper v2 Appendix B.2 pp23–24 Eq17–19/Fig7；C.3 pp29–30 Table6（R4 已核，R6未重读论文）；不同 supervision 与实验设置不可互推，不复建旧 value head。”
- 验证固定权重 schema、参数 ownership、转换前后相同基线；不能以两层回访 R 替代 CPT。R 的依赖 checkpoint bytes 当前未证。回滚只撤候选和引用注记，不取消 R。

## D6 — 教学与证据（建议接受最小入口）

COACHING_PROTOCOL 已有真实证据、raw vs derived、独立判断/失败最小验证、提示阶梯、复习、章/阶段 Gate；不恢复旧模板、旧 H3 或每章数量。旧 EXPERIENCE_ENTRY_TEMPLATE 的新代价/迁移场景、CODEX_REPORT 的执行路径、旧陌生代码修改的负路径/rollback 尚值得显式提醒。
- Engineering independence 段末：“实际故障记录 fault→最窄反证→修复→新代价→迁移；真实框架扩展记录 scope→call map→执行 marker→negative→rollback；paper(public version)/official snapshot/local actual 三源分别标注，独立贡献与辅助边界分开。” 原文已有字段不另复制。
- 长期保持段末：“复用已有 anchor：A GQA/support/gradient，B remote+local 反事实诊断，C 真实 A4000 shape/IO；新消费者做变形，不虚构旧数字或延迟保持。” 无新增复习 Gate。
- C01 05_LEARNER_NOTES.md L7（S08 前）拟加小节：“S01–S07 复习入口：联合总结 06_CHAPTER_REVIEW §2A–C、§3；S01 仅 W20/Span10/P4 下界10/实际12 的历史摘要，S02–05 不补造个人答题史，S06/07 用实际 coalescing raw 解释 8× L1 sectors/request 非 8× DRAM/延迟；教学讲义与题库按需链接。” C01 review L26、L92–111 已真实记录边界，引用不复制机制全文。
- P2 GATE_P2/HANDOFF.md L85 前添加 Learner retrospective（事实与未知分开）：C04 findings L117/169–170/184 的逐行 gather、empty row 与双 detach；C05 findings L145–155 的 cursor/rebuild；C06 findings/progress 的竞争假设/反事实；C07 findings L53/89–108/157 的 learner纠正 dual-path、T2C 和无可靠阈值。C04/C05 是技术记录不能直接视为 learner 独立完成；没有无提示、跨周或完整消息证据。C06 实际记录：findings L437–444 learner 按 mass loss→attention output→norm→center logits→target NTP 判断，区分 residual dilution 与 cancellation；L518–526 判断 mass-oracle 是 coverage 上界而非 NTP 上界并收束调查；L678–685 选择共同 20k anchor 后每5步记录 support identity，而非直接+900。progress L118–119 tokenizer/sampler、L153–158 contiguous train-valid split 及 hand case、L230–232 learner 亲跑 step5000。只描述记录中的行为，不推定无提示保持或独立完成全部代码。
- C01 HANDOFF L17 旧“raw runs local”保留历史，追加 dated update：R4 在远端固定 HEAD 读到 20261031_215115_6701 真实 raw，L1 4/32、Event 0.688128/0.697120 ms、L2/DRAM 接近，未证明普遍 attention cache reuse；不把 P1 Chrome trace 也称已备份。
- P2 HANDOFF L85–92 原“尚未 pushed”保留历史，追加 dated update：R4 正式 tree 有 paired metrics/manifest/7×4 batch JSON/summary，checkpoint 权重未见于该 tree，77 tests 是当时报告无 stdout 复验；不能判定权重永久丢失。
- C04 HANDOFF L27 已有六组结论，最多附定点复算日期、原始路径、720 样本范围，N4096 1.7% 不确定、hot Graph 非 cold/train、组件/IR未复核；不依赖待删审计 ref。验证：链接固定；原始事实/旧状态话语不覆盖，个人证据不提升为 green。回滚只撤 dated 附注和导航。

## D7 — 三代编号、冷档、CURRENT_STATE（最后一项单独授权）

总纲 §7 L152–168 原“旧→新”只覆盖 dbe2d49 代；PROJECT_INSTRUCTIONS L24–26 已完整声明旧 ZIP 无权威；archive README L3 已明确 archive only。故后者**无需重复声明旧编号不能激活**，仅在归档索引可稳定解析时增链接。
- 总纲 §7 追加：“2026-07-26 V1.5 另有一代：旧 P2-C07 是 CPT、旧 P3-C04 为 per-head 短桥、C05 group-fused、C07调优；旧 P4-C01–04 是 reverse→worklist→skew→combine，消费于新 P5-C01–03（P4-C03等价消费者可复用），旧 P4-C05/06 指 fixed-support backward/KL LSE，旧 optional P5 非现 P5。详见历史档案 README 的三代语义映射；仅现行总纲和 CURRENT_STATE 可激活。” 归档 README 追加 R5 §2 三代表（不作为动态导航）及原始 ZIP 内相对目录索引。旧总纲 dbe2d49d87bc86fd48020b17492c581b9c638a3c 已直接读取，blob 32337051bdc2c8705196d690182a03d1060a1d5e；旧原件由项目附件已核，远端 ZIP bytes 未证。
- PHASE1_SUMMARY L1 后新增 frozen historical snapshot 声明，L124–146 的 P2 packet/CPT 为当时计划；现行入口 PROJECT_INSTRUCTIONS/总纲/CURRENT_STATE。保留原正文。
- 两 consolidation plan L1 后标“历史整改计划；compact control plane / chapter-local planning / coaching / C01 closure 已有当前 owner；未逐条核实旧 checklist 完成，不修改原状态字段。” GPT_CODEX 计划 T4/T5 与 D6 对应，未引入 wiki。
- CURRENT_STATE 独立处置：L3–38 YAML、L40–46、L73–82 当前授权/状态完整保留；L48–70 C04 历史过程见 R6_state_review。已核 progress L238–415 对应 S05 多组原记录，现旧 pending 不再是运行指令；但未逐句对账去重，禁止直接删除。L94–138 P2/C01 的已确认机制/证据与备份边界保留，优先添 owner dated update；L139–151 左右 TensorBoard 历史快照转冷候选，C06 progress 和 router playbook 的 290k 有记录，C07 port6009、同一时刻未匹配进程仍需逐段核。L152–178 冻结/读取/交接含现行规则与历史，保留，不机械移段。最终建议：不压缩，全部178行原样保留。不要求为此另开审计轮；本次批准包明确 CURRENT_STATE 零 diff。独特事实未证明完整替代时不能删，不改 YAML、active/current_checkpoint/status/门槛。
- 验证：所有链接指正式长期路径或固定历史 commit，归档 bytes 校验为后续条件（本轮连接器返回空 base64，不当作通过）；对照 patch 前后 YAML 字节不变；旧 Gate 历史不被重判；最终迁移仅获批准的文件 diff，反向 patch 可回滚。禁止整体 merge 审计分支。

## D6 固定原始证据链接（可直接写入长期 owner）
R4 的 C04 六组复算采用固定正式 ref 30a03c751590f88d86da14ac001e875ecd20dbfd，路径前缀 `runs/p3_c04_s05_performance/`，后缀 `results/{joint,dense}/raw_samples.json`，每对象60样本：
| N/k | run | Joint / Dense median (µs) |
|---|---|---|
|1024/8|stage_a_20261113_222720_isolated_EOSO5r|229.068804 / 108.632004|
|4096/8|stage_a_20261113_220228_isolated_9yzrZM|1356.427193 / 1379.327965|
|8192/8|stage_a_20261113_231843_isolated_zsMGin|3834.862328 / 5464.268875|
|1024/32|stage_a_20261113_225207_isolated_VxSQhB|672.307181 / 105.574399|
|4096/32|stage_a_20261113_230137_isolated_hTyJQb|3903.219223 / 1435.073614|
|8192/32|stage_a_20261113_233716_isolated_2PWfcN|10078.259277 / 5480.243301|
C01 同 ref：runs/p3_c01_coalescing/20261031_215115_6701/{status.txt,event.log,ncu_contiguous.log,ncu_stride32.log}。本轮不重算；写入时用上述固定 SHA，而不是 audit 分支。若原有 owner 已有精确路径/数字则仅附复算范围，不重复全文。

## D7 归档索引的三代语义映射
| 2026-07 V1.5 | dbe2d49 前代总纲 | 当前 |
|---|---|---|
|P2-C07 CPT|P2-C07 多层回访语境|CPT 独立候选；R 独立保留|
|P3 C04 per-head、C05 group-fused、C06 hybrid、C07 tuning|P3 C04 fixed/dynamic、C05 reuse、C06 hybrid|P3 C04–06，性能调优随消费者|
|P4 C01 reverse、C02 worklist、C03 skew、C04 combine|P4 C01 reverse/worklist；C02 backward|P5 C01–03 集成；等价 C03 consumer 可复用|
|P4 C05 backward / C06 KL LSE|P4 C02 backward；后续 runtime|P1 冻结语义/P5 C02 GPU backward、C03 KL；P6 C04 条件深化|
|P4 C07 三源审计 / E01 小k|P4 C03–05 DAG/persistent/fusion|P6 runtime、P7 C04 跨架构；小k按候选|
|旧 optional P5 陌生代码迁移|P5 decode/scheduler/TP/papers|P4 cache、P5 GPU训练、P6 runtime、P7 distributed/真实框架|
前代另有训练窗口 L168–175；P4 L184–188、P5 L209–212。现 §7 L152–170 映射前代而非 7 月原包。原档案索引：06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip 内 msa_course_skeleton_v1_5 的 00_MASTER_INDEX、03_COVERAGE_MATRIX、manifest/course_manifest.json；旧图示五章与 manifest 七章保留差异。外层档案字节校验未完成，不删除附件或分支。

## 批准合同
请 learner 对 D1–D7 分别批准、拒绝或修改；可整体批准 D1–D6，D7 的 frozen/provenance/编号索引另选。D7 明确不含 CURRENT_STATE 改动。只有批准后，另行核对 learn/phase3 最新 HEAD、原文锚点与独特事实、进行小范围文档 diff；不得 merge audit 分支、提前激活课程、修改源代码或代跑 GPU。验证仅计划：git diff --check，路径/锚点解析，CURRENT_STATE 全文件 byte-identical、课表顺序/当前任务不变；记录实际 diff、测试范围、撤回用逆向文档 patch。未读取的 raw/IR/NCU/权重/官方目标答案均保留债务，不冒充 PASS。若未批准则保持只读。