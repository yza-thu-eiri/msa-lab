# Round 3｜W01–W07 最终材料审查：只登记必要修补，不重写七份

> **审查日**：2026-10-31。**只读的审查对象**：7 个 Work 先前冻结的提交 SHA；非浮动 branch HEAD。按 [Template v3.1](TEMPLATE_V3_1.md) 核对“隔月复习者是否能看懂第一屏”“主体是否有中间推理过程”“Quick 是否泄题”“文件入口是否指对”。与 [21 题静态对照](COMPARATIVE_AUDIT.md) 共同使用。本报告不是原 worker 自评，也**没有对 W01、W04、W05、W06 新做真人答题**。

## 1. 判定尺度

- **KEEP**：事实与推理内容已足够，保留；没有证据要求因为模板升级而全面重写。
- **ENTRY_BRIDGE**：首屏用几句中文说明问题/角色/动作，然后链接旧正文；不改数学/数值。
- **MICRO_PATCH**：只调整局部解释、例子末行或 Quick 题面，不触碰原历史数据和推理结构。
- **LINK_FIX**：修正指向过期候选的入口（文件存在不等于目标版本正确）。
- **SOURCE_STATUS_NOTE**：保留当年审查的时间状态，同时追加当前可查的最新证据状态；**不能悄悄将历史文档原样改写为“过去早已通过”。**

本次不是“七个 Work 都通过新门槛”；部分需要 W90 的小改动后才能作为正式阅读入口接受。

## 2. 逐 Work 核对（七份核心材料，另审 Quick/Deep 导航）

| Work / 冻结来源 | 具体观察（定位到正文） | 保留什么 | 下一步最小处理 | 严重性 |
|---|---|---|---|---|
| **W01 数学/梯度** · [V2 Main §1–4](https://github.com/yza-thu-eiri/msa-lab/blob/f7fedbaccc91ffac686ed8bcd54efbecb460b19c/docs/knowledge/workstreams/W01/V2_MAIN_REVIEW.md) | 首屏直列 `support→grouped forward→backward`，§1 对 block/support/selected 的区分很好，§2–3 给 shape 和多头共享 K/V 的具体反向。虽给“10 分钟入口”，但重新进入此题时仍先面对命名链 | 数学主体、收缩轴、反向数值例、LSE 特殊梯度、Profiler 不再重写 | **ENTRY_BRIDGE（优先级低）**：一句话说明“多个 Q 头共用同一 K/V，反向时各头对同一位置的贡献必须加起来”，随后才引用 shape/符号 | P2 |
| **W02 选块/接口** · [V2 Main §0–2](https://github.com/yza-thu-eiri/msa-lab/blob/6e9c1cb7290b9f316a8f3e708fd2b318792d802d/docs/knowledge/workstreams/W02/V2_MAIN_REVIEW.md) | 开头缩写链较密，但第11行**已明确说明** `valid_count` 数有效块槽；§2 的表也已经给 `block_ids=[0,2]`、`valid_count=2`、6 个 tokens 的可核实例。**不能假称原稿根本没有定义这些** | Main 的全流程示例、规范排序、错误定位、原有三字段例子 | **MICRO_PATCH（有真实答题依据）**：仅在该例末尾附“检查顺序：被选中的块有几个？其中实际可见位置是哪几个？是否包含当前位置 q？”作为一次主动自核；不另写第二套算法 | P1 |
| **W03 训练梯度/恢复** · [Main §§1–3](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md) | §1.1 到达正文时解释了 Main 与 Index；但**首页“Routing-KL/梯度/模式/checkpoint”密集，尚未恢复实验目的与角色**。§2.1 正确写 `global_step` 数已完成更新、阈值时切 SPARSE，**但未用表同时列“下一次是第几次 forward”**。Probe A §图中直接用 `共享 backbone` | Main 的 KL 概率均值/梯度逻辑、selected-support 盲区；Probe 四类梯度归属与 checkpoint 时序；不重新判用户的 KL 方向机制有缺口（用户表示写反是笔误） | **ENTRY_BRIDGE + MICRO_PATCH（有真实答题依据）**：新增“谁训练谁”中文两句；`s` 和“第 `s+1` 次”并列的时间轴小例；把 Probe 里 `backbone` 在第一次出现处解释为“产生 x_attn 的前面网络” | P1 |
| **W04 KL 平台诊断** · [Main §§1–4](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/FINAL_REVIEW.md) · [Quick A](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/V2_QUICK_RECALL.md) | Main §1 直接从 KL 平台和四种竞争解释出发，缺给隔月读者的“一句话说明实验为何训练 Index”；Quick A 第1题**直接在括号列出了接线、moving teacher、优化路径、参数限制等候选答案**，降低独立提出假设的区分度；来源导航仍以早期“末窗远端不可算”措辞描述当时状态 | 保留 R0–R8 整个实验对照、不同目标不可比、参数变而函数不改善等真正研究发现 | **ENTRY_BRIDGE + MICRO_PATCH（Quick 提示移到答后区） + SOURCE_STATUS_NOTE**：历史报告原文时间状态不删除；W90 主入口旁引用 [最新 R3 已验数字审查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md) | P1 |
| **W05 数学+实证** · [v4.1 §§1–3](https://github.com/yza-thu-eiri/msa-lab/blob/a69958e519a6f79f8d92a1a295299b14e8441981/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md) | 开篇已用三个具体问题说明要判断的差别；§1.1 当场定义 support、m、Value 条件均值，§1.2 定义 logits 和 NLL，公式后解释输出误差为何不由 mass 单独决定。这部分**不是“只剩黑话”** | 保留全部已有公式/受控比较/反例；先前 W05 已有 KEEP_EXISTING 决议，用户也未提交此 Work 的真人闭卷错误证据 | **KEEP**；如在 W90 加导航，仅加一句“选块保留的权重多，不代表对最终预测更好”，不要求修稿或新 Deep | P3 |
| **W06 双层系统决策** · [Main 阅读导航](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/INTEGRATED_STUDY_GUIDE.md) · [唯一入口](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/REVIEW_ENTRYPOINT.md) | 主稿**第3行引导到 `QUICK_RECALL.md`，那是存在的旧卡**；入口裁决已选择 `V2_QUICK_RECALL.md` 作为新版 Quick。故不是“死链接”，而是“指向**错误版本**”。主稿上来即 FF/SF/FS/SS、authority/optimizer等，读者需要补一句“两个连续 attention 层各自用完整/选块算注意力” | FF/SF/FS/SS 状态因果、同参数干预、成本表、证据层级；Main 五章结构和两个有独立作用的 Deep | **LINK_FIX + ENTRY_BRIDGE（集成前优先）**：将主稿顶端 `QUICK_RECALL.md` 改到 `V2_QUICK_RECALL.md`；把“旧 Quick 是 Archive”与“新 Quick 先作答”分开；旧 `REVIEW_CANDIDATES.md` 顶端指 `FINAL_REVIEW` 也应改写为先打开唯一 `REVIEW_ENTRYPOINT.md` | P1 |
| **W07 GPU 并行执行** · [V2 Main §1–3](https://github.com/yza-thu-eiri/msa-lab/blob/65a4d388e8dad78402de8755159fee204fff8121/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md) | 第5行明确写“**不重新解释 Thread、Warp、Block 的定义。术语直接用**”，与新教学硬约束冲突；但 §1 的每 lane 寄存器与 shuffle 解释具体，§3 的 Hillis–Steele 读旧/写新双屏障已经写对，**不能假称没有解释同步机制**。用户真实闭卷能完成新数组和错误写入推理 | §1–5 的全部 GPU 执行计算、性能界限和同步代码；无证据支持重教整套 CUDA | **ENTRY_BRIDGE / 用词修正（集成前优先）**：将“术语直接用”改为“这里每个 Thread 各有一个数据；32 个线程组成一组执行 Shuffle，先看它们如何交换数值”，再保留技术名称和完整计算表 | P1 |

**优先级说明**：P1 表示 W90 **正式阅读入口发布前应该完成的小修补**，**不是历史技术成果失败或需要重新开 Gate**；P2 可视阅读连贯性做可选前导；P3 表示保留现有稿。没有证据要求这次对任何 WXX 大规模重写。七个历史分支**均保持冻结**。

## 3. 这次真实试题与模板质量怎么对应

| 真人观测 | 有效推断 | 不允许的推断 |
|---|---|---|
| W02：两个选块顺序都对，q=9 `valid_count` 少算一块，token 支持漏了自身 q | 可以增加“输出三字段再核对 q 是否包含”恢复提示；不需要重新解释 Top-k 数学 | 不能说原 W02 总结没有定义 valid_count：**事实上有**，第11行、第§2 表均已定义 |
| W03-A：均值正确、未入选位置无法直接受 KL 监督；打分方向原稿写反，用户事后明确是笔误 | 先按作答笔误记录、暂不安排整章 KL 重学；未经过新的独立题证明 | 不可说用户根本不懂反向传播，也不可说已证明新题完整通过 |
| W03-B：优化器、数据生成器、随机数与模式推断原因基本正确；`s=4` 的下一步模式写早 | 首屏的时间轴需同时放“完成了几次”和“即将执行第几次” | 不能把“第5次与 s=5”混为一个时刻 |
| W07：两轮前缀和数值正确，定位在原地覆盖中读到新值的错误 | 已有主体机制适合继续保留；必要时加读旧/写新两次屏障的短提示 | 不能说已实现/基准测试 GPU Kernel，也不能说用户对所有 CUDA 概念已掌握 |

评估链：v1 题面不自包含（`valid_count` 无单位、W03 问题场景不清）→ v2 以中文完整背景重设题目 → 用户四页原始答案 → [真人作答记录](USER_VALIDATION_V2_OBSERVATIONS.md) → 本文的最小修订建议。**没有在读新总结后再次做变式测试**，所以目前还不能量化文档修订的提升效果。

## 4. 其它验收发现

1. **W06 的导航是实际可复核的问题**：`QUICK_RECALL.md` 与 `V2_QUICK_RECALL.md` 两份都存在。主稿第3行引用前者，而入口裁决选择后者。这是**版本导航不一致**，不是 404。
2. **W04 的历史状态需要时间标签**：已冻结 W04 主稿/Entry 曾说 raw 末窗不能重算；后来的远端修复与 reviewer 重新计算已经关闭 R2 P0。W90 需要“历史写于当时 / 当前证据补充”双层说明，不能把时间事实糊成一团。
3. **审查只涉及正文与导航**：不等于检查了 W01–W07 所有链接，未运行全部路径脚本、GPU、训练或重放所有历史实验。
4. **来源与答案的分工**：原历史 Source 与 Quick 必须保留，但一个 learner 的默认入口不应先进入 QA/CLAIMS，再手动拼出技术概念。
5. **样本量限制**：用户只做过 W02/W03/W07 的 v2 测试，不推断 W01/W04/W05/W06 的真实记忆状态。没有跨周延迟复测；Template v3.1 是工作协议的改进，不是经过实验统计验证的保持率提升。

## 5. W90 的最小执行顺序（待用户批准）

1. 固定并接纳冻结的七份材料及对应支撑文件，**W06 Main/Quick 入口统一为一个**。
2. 用 [READER_ENTRY_BRIDGES.md](READER_ENTRY_BRIDGES.md) 的中文入口**按需**加入正式阅读导航；只复制确实需要的句子，不给已清晰的 W05 追加空话。
3. 在 W02 的已有§2 例子后附“block count→token IDs→包含当前 q 的边界检查”；W03 主稿加“s 已完成→下一步第 s+1 次”的小时间轴；W04 Quick 把括号里的竞争解释移到答后；W06 主稿和旧卡入口修错；W07 修改“术语直接用”的首屏表达。
4. W04 Source 附 [R3 reviewer](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md) 作为**后续审查补充**，原文历史时态保留。
5. 做一次相对目标 v3.1 的**最小文档 QA**：导航不再指错版本、例子条件不变、历史数字不变、没有新增并列 Main/Quick、全路径可达、未修改任何训练 / 源码 / Gate。
6. 交给用户人工看少量“第一屏+示例”，**不自动执行**新一轮闭卷题或启动训练。

**授权状态：`READY_FOR_USER_W90_DECISION`；不等于 `W90_MERGED` 或 `HUMAN_RETENTION_PASS`。**
