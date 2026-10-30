# 增量 ingest 审计记录

## 2026-10-30：历史证据补充，不是新设备实验

- **来源**：固定版本的 `ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 主案 I–VII、C07 Findings 和 Gate P2；未启动新 GPU，也未取得用户未 push 的 raw runs。
- **产生的新概念页**：`optimizer-function-gap.md`（梯度/参数位移与多 row 目标之间的隔离）、`sparse-transition-dynamics.md`（静态 gap/动态适应/层间传播/累计成本）。
- **修订已有概念页**：`support.md`（forced-local 与质量权衡）、`routing-evidence.md`（质量分层和 top-1 双向迁移）、`README.md`（导航）。
- **保留的冲突/未知**：`didx=16` 并非被唯一证实为 KL 平台根因；BF16 不是 KL 平台的唯一原因；mass-Oracle 不是 NTP Oracle；两层稳定性不代表四层/长上下文稳定性。
- **没有做的事**：没有宣称真正验证 Wiki 检索效率、LLM 增量写入的自动性、跨端性能实验或学习保持；不能把本次受控人工/模型整理看成完全自动化 ingest 已通过。

参考复盘：[七案决策索引](../../course_context/P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)。

## 2026-10-30：C06 token 反例、既有阅读版与工件风险

- **新主题**：[token-decision-boundaries.md](token-decision-boundaries.md)：从 C06 预冻结 cohort 与 58 个异常翻转，提炼 target NLL、最高竞争者排名、BF16 exact tie 三种不同判读。
- **旧页修订**：[routing-evidence.md](routing-evidence.md) 加入反例入口，[README](README.md) 增加主题导航，[EVALUATION](EVALUATION.md) 增加跨页核验题。没有因此修改技术 Gate。
- **防止重复写笔记**：发现原有 [MSA Router 阅读版](../../learning/MSA_ROUTER_REVIEW_GUIDE.md) 已能承担完整 C06/C07 精炼阅读任务；P2 Review 已改为指向该唯一主入口，本次 [七案导航](../../course_context/P2_ROUTER_INVESTIGATION_DECISION_INDEX.md) 只服务于逐案核查。
- **无法远端复现的原始证据**：参见 [32 项 runs 引用审计](../../course_context/P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md)。本次所有实验数字仍是 `source-reported`，不是本轮从原始 CSV/Checkpoint 重新算出的 `reproduced`。

## 2026-10-30：层位置配对控制（增量补充）

- 从原始 [C06 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L293) 与 Progress 对照中发现：layer0/1 的 FULL-only Router KL 轨迹有显著层位置差异，且更难拟合的 layer1 的 teacher **并非更尖锐**；它的 GQA 同组 Q heads 分歧更大。
- 新增 [层位置与 teacher 混合](layer-position-teacher-mixture.md)；同步给已有 [优化与函数平台](optimizer-function-gap.md) 补充不能跨层泛化的边界，不覆盖旧数值。
- 该机制是**有数据支持的解释假说**，还不是 didx/shared-K/head-mixture 的唯一因果归因；原始 run 不在当前远端 Git Tree，不称独立复现。
