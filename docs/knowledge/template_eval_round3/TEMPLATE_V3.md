# MSA 知识恢复写作协议｜Template v3.0（候选，待真实学习验收）

> 产生方式：对 W01–W07 已冻结旧稿、新稿、分层方案，按 21 个新参数/新故障题做 **source-anchored 文档支持度比较**。这是写作设计的归纳结果，**非** GRPO 算法训练，也未测量人的延迟记忆、阅读耗时或总体正确率。参见 [COMPARATIVE_AUDIT](COMPARATIVE_AUDIT.md)、[EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)。

## A. 先判定“读者需要重新执行哪种认知操作”，再选文档类型

收到一份 Work 的资料，先形成一行工作合同：

```text
原学习范围 + 已知/未知 + 以后需要独立完成的动作
→ 需要恢复的中间对象/状态/实验条件
→ 对应知识类型（可有主辅类型）
→ 现有材料是否已有足够解释 → KEEP / MICRO_REVISE / RESTRUCTURE
→ Quick / Main / Deep / Source 中真正缺的层级（按需生成）
```

第一问不应是“生成多少页/多少卡/多少表”。**最小足够产物胜过统一文件套装。** 同一主题可有两种用途，但必须指明哪个是默认解释入口。

### 通用事实合同（不要求相同章节顺序）

- **问题与目标**：为什么这段知识值得隔周恢复？写一句读者在解决什么问题。
- **最小机制**：给出必要的假设、owner/invariant、时间/坐标范围，而非堆术语。
- **可复演实例**：至少一个具体的、会改变中间值/状态或决策的例子；例子可以是公式、Tensor、线程状态、实验判别结果，并非统一数值表。
- **分辨性错误与边界**：至少一个“看起来也对但实际错”的路径；明确这份证据到底没有证明什么。
- **迁移问题**：更改至少一个条件后，读者能用本机制给出可检查预测；不要只改几个同义词。
- **来源层级**：区分 `SOURCE_DIRECT`、`DOCUMENT_REPORTED`、`DERIVED_ALGEBRA`、`CONSTRUCTED_EXAMPLE`、`HISTORICAL_TEST_OUTPUT`、`UNKNOWN`。长证据列在独立 QA，不要在正文每行反复引用同一长链接。

不是每一类都需要一张图、一段代码、一道选择题或统一的“结论框”。每个元素只有在它降低认知推演成本时才保留。

## B. 七种主要认知操作的专门结构

| 类型（示例） | 主导认知操作 | 主文建议结构 | 必须出现的判别动作 | 不应做什么 |
|---|---|---|---|---|
| **M 数学机制**（W01） | 重建推导与坐标/收缩 | 条件→计算图→中间量/Shape→数值演算→代码映射 | 哪条轴被约简、哪个原位置累加、何时一条梯度路径为0 | 只堆最终公式和 API |
| **I 算法/接口实现**（W02） | 从语义合同写可执行流程 | producer/consumer→输入输出 shape→状态流→中间伪代码→失败 fixture | 给新 N/k/无效输入重建 canonical 输出并定位首次出错处 | 把教学 set 语义冒充 GPU 内存布局 |
| **S 训练状态**（W03） | 恢复唯一状态权威与 safe point | state owner→时钟/模式→保存恢复顺序→故障注入→exact 对照 | 相同权重但不同 RNG/cursor/Adam 会如何分叉 | 只列 checkpoint 字段、不说明时间 |
| **D 实验诊断**（W04） | 从异常设计判别实验 | 症状→竞争假设→最小 control/probe→可观察结果→削弱/保留假设 | 不能跨目标/精度/预算直接排序，提出下一次实验 | 复述连续实验流水账而不讲因果 |
| **MD 数学实证研究**（W05） | 建立代理指标与任务目标差距 | 数学关系及前提→反直觉现象→受控对照→统计口径→解释边界 | same-mass 不同 Value，same θ 与 cross θ 不能混 | 用 Coverage 上界当 NLL 上界 |
| **A 系统架构/决策**（W06） | 划分 authority、干预、代价和决策 | architecture/state owners→same-state intervention→可比成本/质量→证据强度→默认/重开条件 | 选择共同 comparator/Q/horizon，区分 proxy/wall time | 认为短期最优等于长期全局最优 |
| **H GPU 执行**（W07） | 重新执行并行程序的状态变化 | lane/thread/block ownership→逐轮 state→barrier 与可见性→代码最小段→work/span/IO 边界 | 哪个线程写哪个地址、何时读旧/新数据、不同 kernel 执行条件 | 纯生活类比、跳过时间和写入所有权 |

> **不是封闭分类器**。如果新资料更像操作协议、研究决策树或纯概念地图，应依据其真正需要读者执行的动作设计结构，而不是强行塞进最相近的一行。主辅类型可共存，但不要把全部类型模板依次复制一遍。

## C. 文档分层是“阅读行为接口”，不是强制生成的四种文件

| 阅读用途 | 什么时候应该有 | 最小交付 | 判断它失败的信号 |
|---|---|---|---|
| **Quick / 主动唤回** | 读者可能已学会、想先看看能否独立恢复 | 3–6 道高判别力问题，**答案后置**；有需要时引 Main | 首屏直接透露完整答案；问题仅是定义背诵 |
| **Main / 机制恢复** | 核心推导/程序/因果链隔周后可能断开 | 一条能从目标走到验证的连续路径；唯一推荐主文 | 读者要在三个并列“最终”文档间拼接基础定义 |
| **Deep / 失效与复杂对照** | 重要困难点已有 Main，但需独立排错/实施 | 聚焦一个深机制或一组故障链；只在遇到相关问题时打开 | 把 Main 逐段复述一遍 |
| **Source / 证据查账** | 有历史 run、数值、会话归属、源码冲突 | source ID、commit SHA、运行条件、样本/precision/horizon、证据等级 | 把本地 missing raw 写成 re-computed PASS |

**不需要**每个 Work 同时生产四份。已有 Main 好就 `KEEP_EXISTING`；主文好但缺冷启动就 `MICRO_REVISE`；旧稿只有结论、确实无法重建机制才 `RESTRUCTURE`。在同一次变更中仅新建确有独立用途的文件。

## D. 给新 Work 作者的执行协议

**输入**：冻结资料列表、当前文件候选、实际 QA/runs、已知用户能力/困难（若有来源）、禁止改动的源码与原课业。

1. 读取 source，写 `CLAIMS/SOURCES` 的最小事实地图：哪个字段/规则已由源码、历史 stdout、局部实物或事后总结支持？哪些原始材料缺失？真实 learner vs AI 归属不可仅凭 git author 猜。
2. 定义该 Work 未来最重要的 **2–4 项恢复动作**（例如求一行 dK、手算 canonical support、诊断 KL 平台、判断 scan barrier），至少一个是反例/故障，至少一个改变原场景参数。
3. 对比已有稿能否让读者完成这些动作，评 `KEEP / MICRO / RESTRUCTURE`；不得以篇幅短自动重写，也不得以“目前有文档”自动 KEEP。
4. 按主类型写**一份最小够用 Main**（若已有可用则复用），给连续实例和必要的边界；一个故事贯穿时不再为凑类型切成固定五段。
5. 仅当 Quick 的“先独立想”行为有额外价值时新建；仅当 Deep 真能承担特定疑难时新建。图只有助于展示状态/因果/执行所有权才加入；不能以好看为目标。
6. 将长 source ledger、数字复核、用户/AI 归属、旧新比较和未解决矛盾放在 `QA/COMPARISON`，**不要求学习者逐日阅读这些审计文件**。
7. 提供 **下一轮独立 reviewer** 可直接使用的文档定位和新条件边界，不由本作者自己宣称已提升记忆。
8. 输出明确的默认入口、按需补读、来源链接，停止在本分支等待审核；未经授权不并入正式课程/W90。

## E. 独立 Reviewer 的最小验收

```text
F first: 核心事实错误? 证据缺口被伪装成已复核?
    ↓ 通过
同样的恢复目标 / 相同 use_mode / 相近阅读预算?
    ↓
新参数/故障题是否能从文档定位到推理中间态?
    ↓
旧稿/新稿/组合中哪个在这个认知操作上最合适?
    ↓
是否造成多个并列主文、重复来源表、无效篇幅?
    ↓
KEEP / MICRO / RESTRUCTURE，并等待 user acceptance
```

- 比较过程保留 `task_id → expected facts → candidate section → missing step → relative decision → confidence`。
- **先冻结评估稿，再出题**；不能让原 writer 以新题为训练材料，随后用同题宣称迁移成功。
- 严禁以模型自己答对题来证明文档提升了模型能力；需要真正因果测量时做隔离答题者、阅读预算、先验知识的设计。
- 用户长期记忆测试应另设未公开题，先闭卷回答、记录卡点，再开放材料修复；不把“看完马上答对”当成跨周保持率。

## F. 如何与 MSA 的工程现实衔接

- 透明 Reference 是 correctness Oracle，不因写作模板改变而重构；Triton/CUDA maturity 需要真实独立 parity/bench，不得用公式 FLOPs 冒充设备性能。
- W04/05/06 的实验数值受 checkpoint/seed/dtype/population/horizon 制约；跨数据集均值和不同 objective 不能拼接。
- 并行 WXX 分支的资料可以为 W90 提供候选，但 **W90 的正式合并是单独授权的集成阶段**。当前 Template v3 是供未来写作使用的协议，不自动修改已完成的七份主稿。

## G. 本轮模板是否被证实？

`DESIGN_HYPOTHESIS=SUPPORTED_BY_STATIC_COMPARISON`；`LEARNER_DELAYED_RETENTION=NOT_TESTED`；`NEW_DOMAIN_PILOT=PENDING`（验证另见 [PILOT_EVALUATION.md](PILOT_EVALUATION.md)，该文件创建后再改状态）；`USER_ACCEPTANCE=PENDING`。

下一步用一个**不属于上述七种教学总结主稿**的原始技术材料做未参与模板归纳的 pilot；如果它需要新的认知类型，应允许增加新分支，而非重写其内容来迎合模板。
