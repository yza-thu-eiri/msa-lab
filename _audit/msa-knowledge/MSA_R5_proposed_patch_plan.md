# MSA R5 · 最小 owner diff 与决策包
2026-11-19；正式固定 HEAD 30a03c751590f88d86da14ac001e875ecd20dbfd，与 R4 相同。审计初始 HEAD 21f479d32b2cbc67367597c27beb14c2fe43eacb。以下全部是提案，**未应用**。不改变 C05-S01 活动状态、顺序、已有 Gate、learner-owned/frozen source，不读目标官方实现，不跑 GPU。以实际未来备课触发，不提前创建空 TASK。
 
## 1. 处置总账及边界
migration_matrix 对 R1 38 issue 和 R2 92 K ID 各保留一个主键，共 130 条；跨层关联不是 130 个独立补丁。R3 44 教学行、R4 31 工程组作为关联，不重复计算机制。主 disposition：61 最小增补关联行、47 已承接、8 条件研究、2 待证、12 只冷档。主处置与证据状态是两轴，已承接仅指已有知识 owner/课程消费，非全实现或个人掌握；条件研究不取消机制学习。K01–15/20 的整链归为一个提案组，已有 reverse 等不重做；K28–33 专项不全部必做；K23 已承接但引用纠偏须在消费时落地。R1 NAV-01/D-02–04 的冷档判定针对历史文本，仍有下述轻量导航修订。
 
66 条残余按原路径完整继承，无一个因有 K ID 就视为全文关闭；2674 tracked raw blobs + 8 checkpoint 引用缺口共 2682 台账行，不另复制。R4 等级实际统计 2449 tree-only 文本未重读、180 binary/pointer 未验证、45 text read、8 pinned tree absent。R5 未独立重跑或重算 R4；本轮重查正式 authority 及关键拟修改 owner 正文/锚点，原始 ZIP 可打开，核 V1.5 32 章文件名；没有全文逐条复核所有旧模板、原始实验、历史分支、官方接口、外部项目。无新增 K93 的确证，不宣称穷尽。
 
## 2. 三代编号（不作运行指令）
以 2026-07-26 V1.5、2026-10-30/11-01 前代总纲 dbe2d49、2026-11-18 新版总纲三代区分。下表为**语义消费映射**，不是逐章完成状态或严格一对一先修。
 
| V1.5 | 紧邻前代（dbe2d49，现行 §7 已映射） | 当前消费者 |
|---|---|---|
| P1-C01–05、P2-C01–06 | P1/P2 冻结、P2 C06 真实训练 | 保留历史原件与正式 P1/P2 证据，不按 V1.5 旧 Gate 复验 |
| P2-C07 Dense→MSA CPT | P2-C07 已变为两层交互；回访 R 另列 | CPT 独立候选；现 P2-C07 不等于 CPT；R C06 成本检查→P5-C03 |
| P3-C01/02/03 GPU/Triton/Index | P3-C01–03 | 现 C01–03 已完成 |
| P3-C04 per-head 短桥、C05 group-fused、C07 调优 | 前代 C04 Main/C05 GQA reuse，性能贯穿 | C04 group-fused 已完成；C05 复用配对/主动优化；后续成本收口 |
| P3-C06 hybrid | P3-C06 hybrid | P3-C06 |
| P4-C01 reverse/outer；C02 worklist；C03 skew/静态 chunk；C04 partial O/LSE/combine | 前代 P4-C01 reverse；P4-C02 backward 部分；P4-C03 task graph/P4-C04 runtime | P5-C01/C02/C03 integrated forward/grad 提案；P4-C03 若 split 可消费；动态运行 P6-C03/04 |
| P4-C05 fixed-support backward | 前代 P4-C02 sparse backward | P1 已冻 unsplit，P5-C02 完整 GPU backward |
| P4-C06 KL LSE/persistent backward | 前代 P4-C02 + P4-C04/05 runtime/fusion | P5-C03 KL 机制；P6-C04 专项条件 |
| P4-C07 生产对照/Amdahl | 前代 P5-C04 systems papers + P4/P5 执行 | P5-C03/P6/P7-C04；不恢复旧毕业 |
| P4-E01 small-k topk | 局部优化候选 | P5-C01 原理；P6-C04 或实际瓶颈才实现 |
| P5-C01–04 陌生目标/调用链/假设/真实修改；C05 三层/规模 | 前代 P5-C04/独立训练实践/P5-C03 双卡 | P4–P7 实际框架消费者/P7-C04；通用分布式 P7-C01–03；旧可选 P5 不等于现在 P5 完整训练 |
| V1.5 无独立上述现代 P4/P6/P7 主线 | 前代 P5-C01 KV；P5-C02 scheduling；P4-C03–05 graph/runtime；P5-C03 dual GPU | 现 P4-C01–03；P6-C01–04；P7-C01–04，按 §7 |
 
## 3. 文字级提案（按 owner 审批，不应用）
### P-A · docs/learning/AI_INFRA_CURRICULUM.md
固定 blob de77a64dc769e437674e085e4fa64bf7e243cf95。只在 §4 对应行末补句、§7 追加短版本映射（表可冷放档案 README；§7 只留必要辨析与链接），不改 §3 顺序、Gate ID、当前章节。
- P5-C01 行追加（D1）：“在真实不规则消费者中完成代表性 split-forward analog 或严格等价证据：有效 edge exact cover、reverse map→worklist→离散 Q gather 与 query/head packing 机制→静态 skew-chunk→唯一 slot/count→partial O/LSE；计构建、padding、重读与 workspace 成本，具体 packing/接口由 learner 选择。”已有 reverse 不是另做一遍；无需求不做 persistent。
- P5-C02 行追加（D1）：“建立稳定 split O/LSE combine 的 forward 与 gradient 等价证据，包含 grad_lse、slot permutation、空/非法分区、重复/遗漏检查及精度边界；区别 dKV 写回归约。保持 P1 unsplit Oracle，不要求复制官方高端架构 kernel。” P5-C03 行追加：“消费以上整链或同等真实证据进入完整 GPU 训练；计 metadata/partial/combine 全路径代价。”若真实 P4-C03 split consumer 提前覆盖，可证据抵扣；不将其强制新增为 P4 独立任务。不把 FP64 reference、FP32 实测、低精度误差混为一层。
- P5-C03 行追加（D2）：“明确 Sparse KL LSE fusion 的精确概率重建、Main LSE 跨头 teacher/Index per-block LSE→selected LSE、mask/scale、valid token/group/layer reduction、save/recompute、scalar 与 ownership；解释静态 forward chunk 与动态 backward 工作领取区别。专用 KL kernel/persistent 仅实际瓶颈且适配硬件时深化。”BlockMax 不能代替 LSE，不取消 KL 梯度与标量。P6-C04 原条件保持。
- P3-C06 行追加（D3）：“在实际模型 dispatch 证明 GPU forward 被消费（正/负路径 marker、unsupported scope、显式 fallback 或拒绝及 rollback），区分 autograd ctx saved/recomputed tensor 与 trainer state；检查 scaler skip 与 global_step/实际 update 的语义；先通过独立非 MSA autograd 教学示例建立知识。”现仍是 standalone C04；C06 future TASK 根据真实调用链给定合同，不能据 script marker 宣称训练。现 engine 迭代计数与成功更新关系须验证，非要求现在更改 trainer。
- P4-C01 行追加（D3）：“明确 logical q/k position、RoPE offset、Nq != Nk，不从物理 cache slot 猜位置。”P4-C03 行追加：“明确 Dqk/Dv 独立轴及支持范围、非连续状态逻辑/物理映射；不同 Dv 若承诺则单测，否则列明 scope；独立 oracle 不改冻结 P1 的等长 raw 合同。”
- P7-C01 行追加（D4）：“显式核 global batch/metrics、rank ownership、per-rank state/cursor/failure 与实际同步/通信证据。”P7-C03/04 补：“MSA remote selected-block 请求、全局 LM/KL denominator 和 routing metrics 为按需专项 R04，通用分布式仍必修；独立工程只在固定源码/命令/raw/个人贡献经核后抵扣。”不将专项当已完成。
- §7 追加 V1.5 P2-C07/C04–C07/P4/P5 版本提示，链接档案 README 内三代表；不更改历史 task/path。§8 现有官方只在 learner 授权后对照的限定保持。
 
### P-B · docs/learning/MSA_RESEARCH_CANDIDATES.md
blob 4d3bf9cf160496a603f119a4e91c7d9b028e1838。§5 后或现有 research backlog 最小补充：“Dense→MSA CPT（历史 V1.5 P2-C07）：独立候选，旧参数复用、新 Index 初始化、schema/转换前后同 anchor 对照与完整训练成本；不替代正式模型回访 R。旧 value head 不复建：paper B.2 pp23–24 Eq17–19/Fig7 + C.3 pp29–30 Table6，旧 pilot 的不同 supervision 与 warmup 后 mixed ablation 不是普遍结论。”D5。R04/R06/R02/R05 已存在，只补 global denominator、专用 kernel/PDL 需真实触发及历史 provenance，不复制旧候选；R6 先核是否已有相同文字。P2 plan 末尾已列 CPT 储备与 R，不另建章节。记录历史 public snapshot e2ebe7656649f619af0ad1d457b534283034655e，明确未复验；实际公开版本和本机 evidence 固定 ref 后另核，未授权不读。
 
### P-C · docs/learning/COACHING_PROTOCOL.md
blob 55b026532a3e0b0775b28b1ccf0b540bd04b31ac。D6，仅在 Teaching Progression/Engineering independence/Evidence/Review 现有段末补缺字段（有同义不得重复）：“选择已有可复用 anchor，在新消费者沿同一语义变形：A GQA/support/gradient，B remote+local 反事实诊断，C 实际 A4000 shape/IO；不虚构旧 anchor 数值。真实故障用 fault→最窄反证→修复→新代价→迁移。真实框架记录 scope→call map→marker→negative→rollback，三源 paper(public version)/official snapshot/local actual，独立性与辅助边界分开。”已存在的 raw-first、hint ladder、章节触发和阶段 summary 不另立制度。P3-C06 Start Card 仅等备课许可：独立普通函数 custom forward/recompute backward、ctx tensor vs metadata、enable_grad/autograd.grad/gradcheck/double-backward scope；非目标答案。Retain matrix F04/F05/FA01/R04/R05 等已有；P3 Gate 才按真实经验升少数新项，不提前标绿。
 
### P-D · 复习 owner（D6）
- docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md (64ac1e765bba1a29c60e2c7a5c785d65202045eb)：S08 之前加 S01–S07 复习入口，指向 06_CHAPTER_REVIEW.md 的 2A/2C/3 与 02_S01_TO_S09_TEACHING_NOTES.md、03_QUESTION_BANK_AND_CHECKPOINTS.md。S01 W20/span10/P4 下界10 vs实际12 有限记录；S02–05 个人证据不足不补造；S06/07 coalescing 原始远端已读，8× L1 sectors/request 非 8× DRAM。其余保持，S08/S09 不重写。不宣称新考试。
- docs/course_context/courses/phase2/GATE_P2/HANDOFF.md (3084c6c624f97629e508fcad41f54f05773c7249)：增加分节“Learner retrospective（历史可追溯，非延迟测评）”，链接 C04 findings 的逐行 gather/空 row 与 detach，C05 state ownership，C06 findings/profile 反复假设/反事实，C07 learner 纠正 dual-path、time-to-final-convergence、拒绝无依据稳定阈值。仅记录实际行为与辅助边界，独立代码、无提示、跨周保持未知。无需新文件群。末尾另附 dated evidence update：“2026-11-19 pinned HEAD 已跟踪 P2 paired metrics、preparation manifest、7×4 batch JSON 路径与 summary；checkpoint*.pt 未见于该 tree，hash 清单不验证模型权重；77 tests 仅当时报告、无原 stdout 复验；旧未 push 是当时事实。”不覆盖原历史尾段，旧 Gate 不重判。
- docs/course_context/courses/phase3/C01/HANDOFF.md：若仍标 raw local-only，加 dated readback 20261031_215115_6701 路径、L1/L2/DRAM/Event 边界（R4 report §6）。C04 HANDOFF 若需增量只链接 R4 六配置复算, 720 样本；context hot Graph、非 cold/train，N4096 1.7% 不确定，其他组件和 IR/NCU 未复核。未来持久化仅迁结论/原始路径，不依赖将被删除的审计分支链接。
 
### P-E · 冷档/控制面（D7）
- docs/archive/chatgpt-project/2026-07-26/README.md (7eff9b456fd72e58382124a2233536f003b34005)：追加 §2 的三代表与 ZIP/owner 索引。不复制 R1 全表到热区；保留 13 附件及 47 重复副本/62 派生片段。在归档字节可读时校验 SHA256 和 CRC，现仅历史报告/树可见不称已远端重算。
- docs/course_context/PROJECT_INSTRUCTIONS.md (6b50794ae6fceb78898bf8cebceb58a51447de60)：旧附件说明原已充分，只可加冷档 README 链接及“旧编号不能激活”，不换 active attachment、不改用户项目设置。
- docs/course_context/PHASE1_SUMMARY.md (de1d180ac83942839ab2dc3ce19ba11323ea99ba)：标题后加“FROZEN historical snapshot；末段下一 Phase 是当时计划，P2 ZIP 与 V1.5 C07 CPT 非现行导航。现行入口 PROJECT_INSTRUCTIONS/AI_INFRA_CURRICULUM/CURRENT_STATE。”不改正文/证据。
- docs/course_context/DOCUMENTATION_CONSOLIDATION_PLAN.md (e534587c3a4206b2d5b41d4b0ce77b534922937b) 与 GPT_CODEX_KNOWLEDGE_CONSOLIDATION_PLAN.md (4de15c9f350e07e059ab196e5819510c1ecb6885)：首段标 historical plan；compact control plane、chapter-local planning、coaching 与 C01 closure 已落实，具体整改清单完成度未机械复核，T4 retrospective/T5 notes 见上述提案。原 PROPOSED/execution_started:no 保留为历史字段，不声称全完成。
- docs/course_context/CURRENT_STATE.md (e91a9f93b27137f9f9fc4c97de6075bcc77f5185)：独立审批；仅有可指认 owner 的重复历史 S05/旧 TensorBoard 文字才冷移至既有 progress/findings/HANDOFF，先逐段 hash/链接对照，原 commit 可追溯。不改 YAML、active task、status、current_checkpoint、门槛、明确下一步。不移走独特事实；若无法定位 owner 保留原段。R6 必须复验逐段，R5 未做可删除行级裁定，故不提供虚假可直接应用的删除 patch。
 
## 4. 决策清单（建议非批准）
| ID | 建议 | 审批边界 |
|---|---|---|
| D1 | 接受代表性 integrated split-forward analog + stable-combine gradient（等价实际消费者可抵扣） | 唯一实质性 core 承接补强；不新 Gate，不插课 |
| D2 | 接受 KL LSE 机制必讲，专用 KL/persistent 核按瓶颈/硬件 | 不取消数学或完整 GPU training |
| D3 | 接受 C06 实际 dispatch/gradient/state 与 P4 logical-position/scope 的明确化 | 不改当前 C05，未来启动再定 TASK |
| D4 | 通用分布式硬基础；MSA 专项条件化；独立项目实证抵扣 | 无固定证据不得抵扣 |
| D5 | CPT 独立研究候选，保留 R 不取消 | 不新增核心章，不现在实施 |
| D6 | 接受稀疏复习、learner retrospective 和真实工程证据字段 | 仅有来源的事实，禁止倒填能力 |
| D7 | 接受冷档标记/三代索引；state 历史压缩单独审查 | 真实迁移待 R6 与 learner 批准；不能整体 merge |
 
## 5. evidence 复核责任与风险
R6 对 66 open 逐源确认独特机制；优先旧 execution readiness audit、cross-phase decisions、模板/历史 Gate。无法逐项读则明确 open owner 和 future consumer。R4 其余 debt：C03 raw/clock；C02 compile/reduction/exit；C04 Index/Selection/Main medians、snapshot byte hash、NCU/IR/SASS 原文与 barrier 假设；由对应章 evidence owner future consumer 查原始路径，只有实际决策需要才重做，非 R5 阻塞。P2 原 stdout/权重恢复先查实际备份，权重 absent ≠ 永久丢失；R 前须匹配 anchor/hash/实际可用。独立 DDP 项目需固定 commit/实际代码/命令/测量/贡献，由 P7 owner 验证，非项目存在抵扣。历史分支 integrated analog 尚未穷尽；R6 可查已有 refs/tree（非目标官方实现）并验证实际同等 consumer；tree-only 不足。官方 old SHA/接口需 learner 授权后独立核。历史 archive byte SHA 需要实际文件，清单非字节证据。所有未证不得由本 proposal 变 PASS。
 
R6 最终产出应提供逐路径审批 packet、实际拟应用增删文字的原文锚点、精确 provenance/ref/证据差异以及未证不能迁移的边界；正式写入之前复核 HEAD 和活跃状态并获 learner 授权。正式迁移后核验原始证据不丢、authority 单一、所有链接不指向待删除临时分支。不能整体 merge 或提前删除审计分支。
