# W04 · QA：独立工作包的文档整合自验收

**目标**：验证 SOURCES / CLAIMS / REVIEW_CANDIDATES 是否忠实于原始 C06 A/B/B2.5 文档；不是对历史 GPU 实验重跑的验收，也不是 W90 的最终用户审核。

- **worker branch**：`knowledge/w04-p2-c06-fitting`
- **共同父提交**：`f533c6411a0b5c4b16f5eac7087618a733769321`
- **原始事实版本**：`be0f2c8df17592b4a000fc71f8e7c85b79a5c282`
- **范围**：C06-A real-text baseline / C06-B1/B2 joint / C06-B2.5 frozen-Main、fixed-batch LR / optimization-path diagnosis。
- **整合质量判断**：`material_quality=PASS`（仅此限定范围，带 1 项源文冲突）；**来源覆盖**：`source_coverage=PARTIAL`（未访问 local-only run 及全部历史版本/完整对话）。
- **验收权威**：这里是作者自检，不是用户已 ACCEPTED，不可直接并入 W90。

## 原文→整理稿逐项比对

| CLAIM ID | 对照源位置 | 来源明确写的事实/边界 | 新整理是否保留 | 结果 |
|---|---|---|---|---|
| 01 | C06 Findings L34–66 | 1,115,394 字符 / 65 vocab / 111,488 labels | CLAIM 01 保留数据与评分范围 | PASS |
| 02 | C06 Findings L54–66；Progress L204–212 | 同源数据状态但 CUDA bf16 不是逐位一致；首次损失差 step100 | CLAIM 02 未把 deterministic sampling 写成 deterministic arithmetic | PASS |
| 03 | C06 Findings L68–88；HANDOFF L17–43 | Dense 最低记录 1.630521@27200，晚期 overfit；不得挑后验最优对比 | CLAIM 03–05 保留公平比较条件，不推断未来性能 | PASS |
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
| 22 | Findings L189–205 vs Playbook §8 L269–290/Progress L457–474 | R3 batch 恢复 seed=2027 与 seed=2026 的文字差异，hash 看起来相同 | CLAIM 22 和 SOURCES 保留冲突不擅自裁定；须由原 config 核实 | UNRESOLVED SOURCE CONFLICT |

共检查 **17 组 / 22 条主张**（编号合并的组同时检查对应两条），包括数值、否定和结论边界。为了便于复核，以上源定位都在冻结提交 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，可从 [SOURCES.md](SOURCES.md) 和 [CLAIMS.md](CLAIMS.md) 的逐条固定链接打开。另进行 13 项数值字符串在原文中的存在性检查，均能找到对应位置；该检查只辅助人工语义审阅，不能替代它。

## 去重与整合价值

- 已存在的 [MSA Router 调查阅读版](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L66) 对“Router 有没有学会”有成熟的四问结构（本轮检查 L1–103）。
- [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) **不另写同功能的 C06 全章综述**，只提出两张可迁移的候选机制卡（参数变化 vs 函数输出；共同 pool 的受控比较）和一条来源查账路径。
- **潜在重叠仍存在**：卡 A 的一部分已由原阅读版和现有试点解释，W90 复核时应优先选择“只增加链接”，不应把全部候选页面机械合并。
- 未写“learner 已经永久掌握”之类的推断；没有完整对话原文就不判 delayed retention。原数据和任务合同全部保持只读。

## 一项保留的历史来源冲突（不影响整理稿如实标注）

`C06/findings.md` L189–205 写 R3 的 generator state 由 seed **2027** 重建；`ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` §8 与 `C06/progress.md` L457–474 写由 seed **2026** 重建。两组文档报告的 input/label SHA-256 相同。该差异在 [SOURCES.md](SOURCES.md) 与 [CLAIMS.md](CLAIMS.md) 明确保留，不能替历史作者静默定稿。原始 run config + CPU generator state 可解决，但目前不在本工作包的可访问范围内。

## 静态交付检查与未验项目

- W00 之上已提交的前三份文件：`SOURCES.md`、`CLAIMS.md`、`REVIEW_CANDIDATES.md`。前置检查时相对 W00 的改动路径均为 `docs/knowledge/workstreams/W04/`。
- 前置检查 3 份 Markdown、**67 个 Markdown 链接**，相对链接断链 **0**。QA 本文自身相对链接指向同一工作包文件；最后提交后还必须重新比较一次真实 diff。
- **未重跑**：任何 CUDA 训练、历史 `metrics.jsonl` 重算、`checkpoint_final.pt` 核验，FP32/BF16 重新实验。
- **未完整覆盖**：C06 C/D token 后果与真实切换（属于 W05）；C07 多层传播（属于 W06）；GPT 原始个人学习对话（W08）；local-only runs（W09）。当前不假装全仓资料完成。
- 如果 W90 判定候选机制卡并无超出现有阅读版的信息增益，可直接拒绝卡片正文、仅接纳事实来源索引；这**不影响已经保留的历史原档**。

**阶段停机**：完成 W04 源文一致性自检后停止；等待用户逐分支验收，再决定是否接受进入 W90 staging。
