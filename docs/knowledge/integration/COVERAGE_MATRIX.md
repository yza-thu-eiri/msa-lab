# W90｜知识与来源覆盖矩阵（W01–W07 本轮范围）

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

## W08–W10：不在此次集成许可中

| Work | 当前事实 | 本次 W90 处理 |
|---|---|---|
| W08 · GPT 学习对话 | 独立分支有对话摩擦提炼资料；完整用户对话来源覆盖仍受权限/导出范围限制 | **NOT_ADMITTED**，不替用户推定全部历史对话已核验 |
| W09 · 工程与 runs 来源 | 独立分支有证据级别、资产记录；部分本地材料此前已补入 `knowledge/local-codex-extraction`，本次仅消费 W04 数值 R3 审查结论 | **NOT_ADMITTED**，不自动把本地提取工件作为 W09 已全部验收 |
| W10 · Wiki schema/lint | 原 W90 指定独立 Schema、实际 lint/fixtures、Archive/Review/Wiki 三方比较；需按自己分支的当前产物和真实运行结果检验 | **NOT_ADMITTED / QA NOT RUN IN THIS W90 SLICE**；不得称 Wiki 平台验收完毕 |

## 整体进度与不可越界的结论

- **W01–W07：7/7 在 staging，原 85 个文件无遗漏，外加指定 11 个旧文档的轻量改动（其中一处仅为来源锚点精度修正）。** 内容完整性和路径静态检查见 [INTEGRATION_QA](INTEGRATION_QA.md)。
- **W08–W10：0/3 集成，不是自动失败，而是这轮尚未获授权**。
- 资料组织的可查性提高不等于真实延迟记忆显著提高；用户已完成 W02/W03/W07 **同日闭卷基线**，未做读稿后新题或跨周测量。
- 当前正式复习优先从 [LEARNING_ENTRY](LEARNING_ENTRY.md) 按需进入，不要求对 85 个文件从头读完。
