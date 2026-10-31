# W04 · QA：独立工作包的文档整合自验收

**目标**：验证 SOURCES / CLAIMS / REVIEW_CANDIDATES 是否忠实于原始 C06 A/B/B2.5 文档；不是对历史 GPU 实验重跑的验收，也不是 W90 的最终用户审核。

- **worker branch**：`knowledge/w04-p2-c06-fitting`
- **共同父提交**：`f533c6411a0b5c4b16f5eac7087618a733769321`
- **原始事实版本**：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`
- **范围**：C06-A real-text baseline / C06-B1/B2 joint / C06-B2.5 frozen-Main、fixed-batch LR / optimization-path diagnosis。
- **整合质量判断**：`material_quality=PASS`（仅此限定范围，带 1 项历史 run 尚待确认的 provenance 解释）；**来源覆盖**：`source_coverage=PARTIAL`（未访问 local-only run 及全部历史版本/完整对话）。
- **验收权威**：这里是作者自检，不是用户已 ACCEPTED，不可直接并入 W90。

## 原文→整理稿逐项比对

| CLAIM ID | 对照源位置 | 来源明确写的事实/边界 | 新整理是否保留 | 结果 |
|---|---|---|---|---|
| 01 | C06 Findings L34–66 | 1,115,394 字符 / 65 vocab / 111,488 labels | CLAIM 01 保留数据与评分范围 | PASS |
| 02 | C06 Findings L54–66；Progress L204–212 | 同源数据状态但 CUDA bf16 不是逐位一致；首次损失差 step100 | CLAIM 02 未把 deterministic sampling 写成 deterministic arithmetic | PASS |
| 03 | C06 Findings L68–88；HANDOFF L17–43 | Dense 最低记录 1.630521@27200，晚期 overfit；不得挑后验最优对比 | CLAIM 03–05 保留公平比较条件，不推断未来性能 | PASS |
| 04 | C06 Findings L68–87；Progress L261–277 | Dense/MSA 共享初始 Main 权重，FULL logits 初始匹配 | CLAIM 04 没把 initialization parity 当 Sparse 质量验证 | PASS |
| 05 | C06 Findings L68–88；Progress L273–278 | B1 的一轮 FULL+KL plumbing 已通过，但不证明 Router 真实学习或 FULL→SPARSE 稳定 | CLAIM 05 保留合同与 Gate 区分 | PASS |
| 09 | C06 Findings L115–137；Progress L314–334 | Main teacher entropy 下降、Index entropy 上升，分布趋向不同 | CLAIM 09 表述为 observed mismatch，不独断其为 Sparse NTP 失败原因 | PASS |
| 06 | C06 Findings L89–113；eval.py L106–184 | held-out Routing-KL 按 routing rows 不是 batch 均值简单平均；也不是 sparse NTP | CLAIM 06 符合，两种 loss 加权分开 | PASS |
| 07/08 | C06 Findings L115–151；Progress L314–349 | R0 138900 step，held-out KL 0.354593；train/heldout 同向上涨，梯度非零 | CLAIM 07/08 明确不是 classic Index-overfit，也不归因容量 | PASS |
| 10/11 | C06 Findings L153–188；engine.py L145–201 | Index-only Main exact frozen/QK 位移；initialize_from 是 model-only，不是 exact resume | CLAIM 10/11 没把 10-step smoke 当收敛实验 | PASS |
| 12 | Playbook §3 L139–153 | Main/teacher frozen、R2 held-out 0.244415；不等于 pool 0.205 | CLAIM 12 保留数据流和研究问题 | PASS |
| 13 | Playbook §4 L169–200；Progress L385–421 | R3 同时改了数据重复方式和 LR，train0.204814/heldout0.288360 | CLAIM 13 没有声称 LR 是单因素 | PASS |
| 14 | Findings L189–205；Progress L457–474 | 未经事前确认的 R4-pre 止于 20273，正式 R4 另行重启 | CLAIM 14 不将 pre-run 合并为正式对照 | PASS |
| 15 | Findings L220–249；Playbook §8–9 | formal R4 1× 相同32×128，止于218111；末窗略优但平台仍近0.205 | CLAIM 15 不误写成完全无收益 | PASS |
| 16 | Findings L232–249；Playbook §9 | source→5k KL 0.245289→0.204803；后期 M 仍变、rows 利弊抵消 | CLAIM 16 将参数/有效算子/函数/aggregate 分开 | PASS |
| 17 | Playbook §10 L354–377 | 0.1×末窗0.2047722，约0.013%改善；step291740非确认安全停止 | CLAIM 17 不补写 checkpoint_final 或完成结论 | PASS |
| 18 | Playbook §11 L378–395 | fixed-weights FP32 replay 不是 FP32 training | CLAIM 18 保留反事实范围 | PASS |
| 19 | Playbook §12–13 L396–434 | 8条同目标可到约0.1135；换样本池要同池基准重算 | CLAIM 19 不直接与32条0.205比较 | PASS |
| 20 | Findings L250–268；Playbook §13 L409–435 | rotating mb8 没累积梯度、完整32池最终约0.2047953 | CLAIM 20 区分 full-pool 读数和被采样 D 子组训练日志 | PASS |
| 21 | Findings L250–268；Playbook §14 L435–451 | 函数族边界嫌疑增强；didx16/sharedK/teacher目标未单因素拆解 | CLAIM 21 无‘16维已经证明不足’泛化 | PASS |
| 22 | Findings L189–205；Playbook §8 L269–290；Progress L457–474；engine.py L188–190 | 数据生成器 seed2027 与配置 seed2026 是不同层次；当前 engine 使用 train_cfg.seed+1 | CLAIM 22 用当前代码解释口径，不声称历史 R3 配置/运行状态已经重查 | EXPLAINED; RUN UNVERIFIED |

共检查 **20 组 / 22 条主张**（编号合并的组同时检查对应两条），包括数值、否定和结论边界。为了便于复核，以上源定位都在冻结提交 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，可从 [SOURCES.md](SOURCES.md) 和 [CLAIMS.md](CLAIMS.md) 的逐条固定链接打开。另进行 13 项数值字符串在原文中的存在性检查，均能找到对应位置；该检查只辅助人工语义审阅，不能替代它。

## 去重与整合价值

- 已存在的 [MSA Router 调查阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 对“Router 有没有学会”有成熟的四问结构（本轮检查 L1–103）。
- [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) **不另写同功能的 C06 全章综述**，只提出两张可迁移的候选机制卡（参数变化 vs 函数输出；共同 pool 的受控比较）和一条来源查账路径。
- **潜在重叠仍存在**：卡 A 的一部分已由原阅读版和现有试点解释，W90 复核时应优先选择“只增加链接”，不应把全部候选页面机械合并。
- 未写“learner 已经永久掌握”之类的推断；没有完整对话原文就不判 delayed retention。原数据和任务合同全部保持只读。

## 一项已解释口径、但尚未取得历史 run 原件的来源差异

`C06/findings.md` L189–205 提到 **数据生成器 seed2027**，而 Playbook §8 和 Progress L457–474 提到 **seed2026**。额外检查当前 `engine.py` L188–190 发现 `data_generator.manual_seed(train_cfg.seed + 1)`，因此**配置 seed2026 与 generator seed2027 在机制上兼容，不构成已证实的原文矛盾**。历史 R3 配置文件与 generator 状态没有直接读取，仍不可以将当前代码推断写成实际 run 已验证。已在 [SOURCES.md](SOURCES.md) 和 [CLAIMS.md](CLAIMS.md) 修正措辞。

## 静态交付检查与未验项目

- W00 之上已提交的前三份文件：`SOURCES.md`、`CLAIMS.md`、`REVIEW_CANDIDATES.md`。前置检查时相对 W00 的改动路径均为 `docs/knowledge/workstreams/W04/`。
- 前置检查 3 份 Markdown、**67 个 Markdown 链接**，相对链接断链 **0**。QA 本文自身相对链接指向同一工作包文件；最后提交后还必须重新比较一次真实 diff。
- **未重跑**：任何 CUDA 训练、历史 `metrics.jsonl` 重算、`checkpoint_final.pt` 核验，FP32/BF16 重新实验。
- **未完整覆盖**：C06 C/D token 后果与真实切换（属于 W05）；C07 多层传播（属于 W06）；GPT 原始个人学习对话（W08）；local-only runs（W09）。当前不假装全仓资料完成。
- 如果 W90 判定候选机制卡并无超出现有阅读版的信息增益，可直接拒绝卡片正文、仅接纳事实来源索引；这**不影响已经保留的历史原档**。

**阶段停机**：完成 W04 源文一致性自检后停止；等待用户逐分支验收，再决定是否接受进入 W90 staging。

## Final Review 迭代验收（按 W04 dispatch）

本轮新文件 [FINAL_REVIEW.md](FINAL_REVIEW.md) 是最终候选，原 [REVIEW_CANDIDATES](REVIEW_CANDIDATES.md) 保留历史，正式 Router Review Guide 仍为全局主学习入口。

| 检查 | 冻结原文依据 | 复习材料的准确限定 | 自审 |
|---|---|---|---|
| 竞争解释完整 | C06 findings L139–268；Playbook 主案 I–III | 梯度、teacher、目标约束、优化/参数化按证据逐渐收窄；不编造唯一原因 | PASS |
| 固定 teacher & 参数有动 | C06 findings L232–249 | effective operator 大幅变化，但 logit 与 KL 未显著改善，参数移动≠目标改善 | PASS |
| 同目标公平比较 | C06 findings L220–267 | R3 改 pool/LR，R4 是 matched control；R6 fixed8 不直接与 full32 排名 | PASS |
| R8 口径 | C06 findings L250–268 | 0.2047953264 对 0.2047993 是同 full pool 微小差异，非突破 | PASS |
| 停机与精度 | Playbook 附录 B；C06 progress | R5 非安全停止；固定权重 FP32 replay 不能声称全 FP32 训练 | PASS |
| 归属与去重 | W04 dispatch §只处理 | 不复制 C06-C token/policy 或 C07；现有 Router 主阅读版只链接 | PASS |

`material_quality=PASS_WITH_SCOPE`、`source_coverage=PARTIAL`（本地 run 未重算）、`user_acceptance=PENDING`。没有新增本地 Codex 任务，仍由 W09 汇总旧缺口。
