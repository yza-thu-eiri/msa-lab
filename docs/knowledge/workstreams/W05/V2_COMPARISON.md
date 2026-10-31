# W05 · V2_COMPARISON｜Round 3 数学机制与功能实证稿件对照

> **决定：`KEEP_EXISTING`**。主类型 **M（数学机制 / 功能实证）**，辅助类型 **D（受控反事实）**。按 [ROUND3_FINISHING_DISPATCH](ROUND3_FINISHING_DISPATCH.md) 本轮只比较、核验，不重写 [当前 v4.1 主稿](REVIEW_CANDIDATES.md)，不另建 Main/Quick/图。完成的是**文档适配性自评**，不是学习者无提示测试。
>
> **固定事实真源**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；W05 执行起点：`a84010ce9fea859b80ae1880816c995c59a15192`。以下“源文支持”表示本次读取固定 GitHub Findings/Playbook 与现有 Review 进行文本核对，不代表运行过本地 CSV、GPU、checkpoint 或重新计算全部统计。
 
## 1. 被比较的三份材料：真实版本，不复原不存在的旧目标

| 材料 | 版本与可定位来源 | 原先的优点 | 主要制约 |
|---|---|---|---|
| 早期短卡（旧稿） | 完整三卡版本 `b557fc74cffca1e7a2cbcb757c782411a0e08a4e`：[传播卡](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L5)、[选择策略卡](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L36)、[训练/时间轨迹卡](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L48)。最早仅有 S1 卡的原始提交 `5cbdd288aa3350e8c1583b157adef172d8a85d8a`，见 [初稿 S1 卡](https://github.com/yza-thu-eiri/msa-lab/blob/5cbdd288aa3350e8c1583b157adef172d8a85d8a/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L5) | 三组机制结论短、保留数值、明确引回原文；特别适合刚做完实验时速查 | 箭头链和术语需要读者自备推导；缺质量差异的条件均值解释、同权重 gap 定义和训练两套 endpoint 的量化区分 |
| 当前 v4.1（被评候选） | 固定 branch HEAD `a84010ce9fea859b80ae1880816c995c59a15192`：[公式与前提](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L10)、[NLL/排名差异](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L22)、[Mass-Oracle](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L50)、[forced-local](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L60)、[100-step paired train](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L87)、[时序轨迹](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L110) | 把同一事实串成“假设→机制→控制变量→观测→有限结论”；保留三条必要公式和两张**解释性示意图** | 较长，内容与成熟 Router 综述问题二至四有交集；尚未用独立、未见过的迁移题检验恢复能力 |
| 成熟 Router Review（横向参照） | 冻结原文 [问题二](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103)、[问题三](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L146)、[问题四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L177)、[30 秒卡](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L245) | 最适合快速恢复完整 C06/C07 调查的决策背景，包含已知/未知和实验到下一步的连接 | 篇幅用于全调查，W05 的 `m(μ_S−μ_discard)` 数学条件、同权重 `g(θ)` 及 5-step 时序差异没有独立完整展开；不是替代 v4.1 数学推导的文档 |

**时间与来源识别**：旧稿并不需要凭记忆“反推”。已读取 GitHub file-history 的实际提交 `5cbdd288aa3350e8c1583b157adef172d8a85d8a`（第一张卡）和 `b557fc74cffca1e7a2cbcb757c782411a0e08a4e`（三张卡），并逐字读取两版；未在早期短卡中找到的公式或用户独立回答**不补造**。v4.1 的版本读取的是本轮操作前的 W05 HEAD；本轮不触及历史文件。

## 2. 三个 head-to-head 恢复任务（均为审阅文档，不是对用户测试）

### 任务 M1｜给相同被丢弃概率质量，能不能预测输出误差何时大、何时小？

**需要重建**：固定 query、scores、support `S`；设 `0<m<1`，保留/丢弃集合内 Value 的条件加权均值为 `μ_S, μ_¬S`，则 `O_sparse−O_full=m(μ_S−μ_¬S)`。*同样 m 可有不同输出误差*，且 residual 的 relative RMS 下降不意味着绝对差消失。再区分 `ΔNLL=Δlogsumexp−Δz_target` 与 top-1 排名。

- **旧短卡**：[误差传播箭头](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L5) 说“Value 方向+重归一化”，但不列何时等式成立及均值归一化；会背结论的读者仍不一定能独立构造反例。
- **v4.1**：[1.1 的集合定义、条件均值和方程](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L10) 明确同一 query/scores、`0<m<1`、selected logits 不变；[1.2](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L22) 给 NLL 差分；`m=0.2` 时 `μ_S=0`、`μ_discard=0` 给输出差 0，而 `μ_discard=10` 给输出差 `−2`（**本报告构造的标量思考例，不是历史观测**）。材料提供推导规则，但尚未真的见到用户独立求解。
- **成熟 Review**：[问题二](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 有完整传播实验和 4.73% top-1、0.579pp 信息；没有独立列出 Value 条件均值的式子。

**文档适配判定：v4.1 胜出（针对重建数学机制）**，成熟 Review 更适合补系统后果；若任务只是 30 秒回忆结论，则旧卡/成熟 Review 不逊于长稿。数据来源 [§15.1–15.3](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L483)、[token-effect 解释](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L435)。**缺口**：公式假定未触碰原始 logits；如果下一次研究引入随 support 变化的 score bias、dropout 或不同参数，须重新检查前提，不能直接套式子。

### 任务 M2｜Mass-Oracle Coverage 更高，为何仍可能让目标 token NLL 更差？

**需要重建**：相同 FULL-trained layer1 step-50k、同组 teacher、`top_k=2` 与 mandatory local；Mass-Oracle 按 FULL probability mass 优化 Coverage，**没有**优化 Value 方向、下游 logits 及正确目标 NLL。forced-local 与 unforced 是另一个受控实验：固定模型、Index scores 和预算，但**取消 mandatory local 限制**，两者不能把 Coverage/NLL 跨协议拼成同一“上界”表。

- **旧短卡**：[mass 与 policy 区分](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L36) 已指出同预算 mass-Oracle 与 forced-local 机会成本、16个支持集差异例；优点是紧凑，但没展现尾部 regret 或两种实验的约束区别。
- **v4.1**：[2.1](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L50) 强调相同预算/local 约束下 0.957631→0.962351（均值改善0.004720）并警告尾部；[2.2](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L60) 的图解释强制 local 占一个 slot，paired policy 对照 `1.656358` vs `1.653112`。两种指标在正文分节陈述，避免 “Coverage 变好必有 NLL 变好”。
- **成熟 Review**：[问题三](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L146) 把 recency hole 的结构动机、offset0 机会数偏差与预算代价解释得简洁，[问题二](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 给 Oracle 结论；对数学→任务代理失效的机制展开弱于 v4.1。

**文档适配判定：v4.1 胜出（需解释代理失效的原因）**；成熟 Review 在工程策略选择与快速回忆时可能持平。关键来源 [mass-Oracle 回放](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L505)：group-level coverage regret median/p90=0，但 p99=0.15866/max=0.91170，均值遮蔽选择尾部；16 mismatch 中 odd-C subgroup 的 NLL gap 可能恶化。[forced/unforced 对照](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L570) 与前者**不是一个优化合同**。**缺口**：当前文档只给具体历史现象，不能推出对其它 budget、稀疏训练后权重、长上下文或未知 target 的统一策略结论。

### 任务 M3｜如何测量参数适应，为什么终点 support 变化不等于反复震荡？

**需要重建**：从同一 step-20k 完整状态分出 FULL/SPARSE 各训练100步；对**每份终点权重**分别同样本执行 FULL/SPARSE，定义 `g(θ)=L(θ,sparse)−L(θ,full)`。另一次训练从相同起点每5步采样同 6,144 group rows，计算相邻 transition 和严格 `A→B→A`，不把两套 endpoint 当作同一 run。

- **旧短卡**：[第三卡](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L48) 有两路分叉 ASCII 示意，提同权重和 A→B→A，但没有完整定义 `g(θ)`，也不列两个实验各自的 endpoint 读数。
- **v4.1**：[3.1 公式和 2×2 表](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L87) 的双分支图、同权重 `g(θ)` 以及 `0.013903→0.004663` 的条件更清楚；[3.2](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L110) 单独列出 5-step 轨迹 `3.337%/3.988%`、转移 `0.3298/0.2847` 与 ABA `359/6144 vs 288/6144`，并明确与先前 stage100 `3.2715%/4.1667%` 不可合并。
- **成熟 Review**：[问题四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L177) 把 C06 与下一步 C07 关联最完整，也给 2×2 损失表和 ABA 结论；但单层执行差距与 support 时间指标的数学/操作定义较简略。

**文档适配判定：v4.1 略优（区分控制变量）**；如果任务是“下一阶段应如何安排多层策略”，成熟 Review 更合适。源 [§23 的共同状态、同权重评估](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L861)、[§23.3 轨迹](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L895)。**缺口**：在新模型上，若两个训练分支的初始完整状态或数据 cursor 不同，跨分支的 `g(θ_S)−g(θ_F)` 不能仅归因于执行模式干预；而单个 checkpoint 内的 `g(θ)` 仍有定义，但其 FULL/SPARSE 评估必须使用相同样本；当前材料无法代替一次真正的未知配置审查。

## 3. F/T/R/X/N：粗等级不是掌握率，也不是训练 reward

0–3：`F` 来源保真与边界（硬门槛），`T` 符合 M 主、D 辅的目标，`R` 几周后材料是否提供重建链，`X` 是否能支持新条件下的机制迁移，`N` 信息密度且避免重复。每格是**文档内容的人工自评**，不是用户已作答的客观分数。

| 文档 | F | T | R | X | N |
|---|---:|---:|---:|---:|---:|
| 旧三卡 `b557fc7` | 3 | 2 | 1 | 1 | 3 |
| 当前 v4.1 `a84010c` | 3 | 3 | 3 | 2 | 2 |
| 成熟 Router Review `be0f2c8` | 3 | 2 | 2 | 2 | 3 |

- **F=3（对所核技术事实的源文文本核对）**：旧卡 [Oracle 与 forced-local](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L36)、v4.1 [Oracle](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L50) 与成熟 Review [功能后果](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 的数字与 [C06 冻结源](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L505)、[训练源](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L861) 相符。**不表示原始 runs 已重算**；若最小公式前提丢失或 endpoint 混淆，F 必须降分。
- **T：旧2 / v4.1 3 / 成熟2**：旧卡同时涵盖三机制但只给简短标签 [第三卡](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L48)；v4.1 按公式→反例→受控实验的 M 类型展开 [1.1](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L10)；成熟 Guide 同时服务 W04/C07 广域诊断 [总论](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L7)，不是专门的数学机制课。
- **R：旧1 / v4.1 3 / 成熟2**：旧箭头卡 [传播摘要](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L5) 默认读者记得条件；v4.1 [定义和公式](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L10)、[同权重评估](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L87) 给可复原路径；成熟 Review [数据流](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L29) 可恢复结论和系统位置，但不完整展开第一式。
- **X：旧1 / v4.1 2 / 成熟2**：旧卡虽然提出 P3 Kernel 复习提问 [跨阶段问题](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L23)，却不给独立构造质量/Value 反例所需的全部符号；v4.1 条件支持推导，尚缺一次读者未见过的新条件下的实测迁移；成熟 Guide [已知与未知](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L220) 给下一步决策触发点，但不等于有新问题的正确答案。
- **N：旧3 / v4.1 2 / 成熟3**：旧卡只留下三条机制和原文入口 [简短定位](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L5)；v4.1 的数学推导有新增价值，但和成熟 Guide 的功能损伤/forced-local/训练适应存在主题重叠 [问题二至四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103)。后续 W90 应保留唯一长期入口，不直接复制两篇。

**总体结论：`KEEP_EXISTING`**。本轮不发现必须修复的 source contradiction；v4.1 对 M 主类型确实多给出可复原推导，足以保留为**数学机制+功能实证类正样本候选**。与成熟 Router Review 的独有增量主要在 `m(μ_S−μ_discard)`、`ΔNLL`、`g(θ)` 的变量/假设及配图所体现的控制结构；**不是**新的科学发现、新测量或改进 Router 的实验。

## 4. 两张示意图和三条公式是不是必要的？

- **公式 1：`O_sparse−O_full=m(μ_S−μ_discard)`**（[1.1](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L10)）：在同 query/scores，且 `0<m<1`、保留 logits 不变的前提下，把“同 mass 不同输出”的反直觉现象落实到 **Value 条件均值差**。若缺这个因果关系，旧卡的“V 方向”只是提示词。
- **公式 2：`ΔNLL=Δlogsumexp−Δtarget_logit`**（[1.2](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L22)）：解释 NLL 改善而 top-1 变错的 30 条反向案例，不仅是“中间 RMS 小/大”的同义换句。数值来源 [C/D cohort 口径](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L462)、[odd flip replay](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/findings.md#L481)。
- **公式 3：`g(θ)=L(θ,sparse)−L(θ,full)`**（[3.1](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L87)）：固定每个终点的参数以隔离“参数适应”与“执行模式变化”；若删除公式，读者容易错误地对比两条不同权重训练损失。
- **固定 top-2 local 图**（[2.2](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L60)）：展示 local 强制占一个位置如何挤走非局部候选；图中例子只是**选择机会成本示意**，不是实际 Router 排名截图。
- **双路径训练分叉图**（[3.1](https://github.com/yza-thu-eiri/msa-lab/blob/a84010ce9fea859b80ae1880816c995c59a15192/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md#L87)）：展示共同完整状态到两个终点、再分别进行同权重两模式测试的 **2×2 结构**，这是辨认有效控制实验的核心。两图均可保留，**无需再加图**。

## 5. 失败模式、去重与交接

- **潜在失效情形**：如果新任务给出“相同 dropped mass 但另一组 Value 分布”，或“Mass-Oracle 保留的质量更高却与目标 token 的有利方向相反”，v4.1 给了方程和现有反例，但未提供任意输入下的数值答案；未来独立 reviewer 必须出**未见过的迁移题**，不能让本 worker 自己挑方便的题宣布通过。
- **独立证据边界**：本次没有实际读取 local-only CSV/JSON、checkpoint、完整 GPT 逐字答复，也没有重跑 GPU；任何未接触的 Stage G 文件不能当成新增验证。详细缺口见 [V2_QA](V2_QA.md)。
- **集成去重**：[成熟 Reader 问题二至四](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md#L103) 继续作为 C06/C07 全貌的主要入口；v4.1 只作为可供 W90 择取的 M 型专项解释候选。不要把 v4.1 全篇复制进已存在成熟正文，更不要把 W04 与 W06 的内容带进 W05。
- **留存和停止**：只新增 [V2_COMPARISON](V2_COMPARISON.md) 与 [V2_QA](V2_QA.md)；保留所有原 Review、CLAIMS、QA、示意图和派工卡。结论给用户/下一轮 reviewer 复核，`user_acceptance=PENDING`，`learner_retention=UNCONFIRMED`，未合并。
