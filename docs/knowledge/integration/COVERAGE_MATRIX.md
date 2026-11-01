# W90｜知识与来源覆盖矩阵（W01–W10 全十包）

> 本表回答“哪些机制已经有默认复习入口，哪些原件/训练证据还缺、哪些不属于本次授权”。不要把文件存在、文档一致性 QA、个人闭卷成绩和真实 GPU 运行混在一起。

| Work | 唯一学习主入口 | 专门可恢复的内容 | 本轮来源覆盖和相对状态 | 未据此证实的内容 |
|---|---|---|---|---|
| **W01 · 数学与梯度** | [V2_MAIN_REVIEW](../workstreams/W01/V2_MAIN_REVIEW.md) | raw IDs→可见 support，GQA 多头共享 K/V，反向 dQ/dK/dV 轴，LSE 梯度，Profiler 解释 | 冻结课程文档/源码合同与 CLAIMS/QA；原稿逐字保留 | 当下学员无提示推导 P1 全章、生产 GPU backward |
| **W02 · Index/Selection** | [V2_MAIN_REVIEW](../workstreams/W02/V2_MAIN_REVIEW.md) | causal BlockMax、强制 local top-k、规范块编号、有效块数与可读 token 集、fixed vs real 失效隔离 | 固定 P2-C01–C03 源，含独立小 fixture 的历史 QA；本轮补最终三项自核 | 选块质量最优、稀疏 Kernel 性能、长期记忆提高 |
| **W03 · KL/Resume** | [REVIEW_CANDIDATES](../workstreams/W03/REVIEW_CANDIDATES.md) | KL teacher/student 在同 support 上比较、detach 的梯度路径、训练模式阈值、精确恢复的状态与顺序 | 固定 P2-C04/C05 + 源码/测试合同；本轮加普通中文与 `s→s+1` 时间轴 | 分布式生产级 exact resume、用户所有梯度机制长期稳定 |
| **W04 · Router 平台诊断** | [FINAL_REVIEW](../workstreams/W04/FINAL_REVIEW.md) | 梯度有无 vs 函数改进、移动 teacher、固定训练池、对照 LR 与 KL 平台 | 固定 C06 findings/playbook + [R3 三份远端末窗独立重算](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)，历史时态保留 | 全日志逐字节与原本机一致、重新训练、平台根因唯一化 |
| **W05 · Router 功能与训练适应** | [REVIEW_CANDIDATES](../workstreams/W05/REVIEW_CANDIDATES.md) | attention mass 与 Value/NLL 区别、Oracle vs forced-local、same-weight gap、训练/支持集轨迹 | 固定 C06 C/D；先前 Stage G 逐项统计/聚合 QA，文档结构 KEEP | 代理指标即最终优化目标、所有原始训练可逐位复现 |
| **W06 · 双层系统与 Gate** | [INTEGRATED_STUDY_GUIDE](../workstreams/W06/INTEGRATED_STUDY_GUIDE.md) | FF/SF/FS/SS 同参数状态、checkpoint authority、层间连续影响、切换成本和证据级别 | C07/Gate 源及历史 7×4 population 统计，原 Main/Deep/图均保留；新版 Quick 入口已修复 | 深层级联完全不存在、长期 time-to-quality 最优、生产 Kernel 可用 |
| **W07 · GPU 执行** | [V2_MAIN_REVIEW](../workstreams/W07/V2_MAIN_REVIEW.md) | warp shuffle、跨 warp 合并、Hillis–Steele/Blelloch scan、双屏障、work/span/内存成本 | 冻结 Phase3 S01–S08 notes；真人闭卷 S08 scan 有逐轮演算记录；本轮首屏解释改良 | S09 已学会、CUDA Kernel 已通过 profiler/benchmark、个人所有 GPU 代码技能成熟 |

## W08–W10：新增接纳与保留证据边界

| Work | 唯一主入口 | 已新增且可核验的部分 | 没有据此证实的内容 | 状态 |
|---|---|---|---|---|
| **W08 · 真实学习对话** | [README](../workstreams/W08/README.md) → [Stage D 审查](../workstreams/W08/STAGE_D_CHATGPT_EXPORT_REVIEW.md) | 用户导出六份 JSON，594 个不同会话；34 个主 MSA 会话，已抽核 21 条关键事件及相邻助手上下文；保留私人定位包 | 没找到 R0–R8 同期完整 GPT 问答；不证明历史所有会话完整或本人跨周保持 | `ACCEPTED_PARTIAL` |
| **W09 · 工程原件与来源** | [README](../workstreams/W09/README.md) → [证据状态更新](../workstreams/W09/POST_EXTRACTION_EVIDENCE_UPDATE.md) | 已将 Stage G 本地证据补提、47 个 MSA Codex 技术 session、W04 R3 KL 数值复算与旧版远端只读状态区分 | 不能由已重算的日志推出旧训练可逐位重放；没有恢复全部 dirty patch、失败 stdout | `ACCEPTED_PARTIAL` |
| **W10 · Wiki 平台试验** | [README](../workstreams/W10/README.md) → [Schema](../workstreams/W10/SCHEMA.md) → [QA](../workstreams/W10/QA.md) | provenance 结构、更新和撤销合同、Python 静态 lint、正负 fixture（用户此前审查阶段记录 14/14）；本 W90 另核对文件及引用 | 真实 Wiki 尚未上线；同源 Wiki vs Archive+Review 效果/时间成本 A/B 未执行 | `ACCEPTED_PARTIAL` |

## 全部十包当前状态

- **W01–W07：7/7** 依此前用户批准在 staging；原 85 个文件未覆盖，11 个指定内容/导航修订保留。阅读反馈已通过当时的用户抽样。
- **W08–W10：3/3** 已按用户 2026-11-01 明确授权**串行接纳**（10 + 16 + 13 = 39 个源文件）；其余缺口依原 Work 报告留存。
- **合计 124 份 Workstream 源文件**，另有 W90 integration 自己的路由、QA 与审查文档。与 source 的逐字节对应关系请以 [MERGE_LOG](MERGE_LOG.md) 的原始 source SHA 和 [INTEGRATION_QA](INTEGRATION_QA.md) 新时点的审计补充为准。
- 认知模型的主张 owner 已固定，避免同一技术结论多篇竞争：[OWNERSHIP_AND_DEDUP](OWNERSHIP_AND_DEDUP.md)。
- **未做**：重新训练、正式 Wiki 使用收益 A/B、跨周独立学习保持测量、用户最终全十包抽样验收、自动合入 `learn/phase3` 或 `main`。
- 下一读稿：[LEARNING_ENTRY](LEARNING_ENTRY.md)。完整 W90 此时为 `TEN_WORKSTREAMS_STAGED / FINAL_QA_IN_PROGRESS / FINAL_USER_ACCEPTANCE_PENDING`。
