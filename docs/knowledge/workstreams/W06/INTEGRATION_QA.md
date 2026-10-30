# W06 · 五章整合与图片 QA（第三阶段）

**目标是新文档相对于第一、二阶段和 C07 原始文件的忠实性、去重与可复习性，而不是重新验证 GPU 实验。** 事实版本：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282。

## 覆盖：原内容有没有掉失

| 五章主题 | 来源/候选 | 保留在整合稿哪里 |
|---|---|---|
| 双层结构、mode 与 checkpoint authority | 第一阶段 CLAIMS 01–06、第二阶段 STATE_OWNERSHIP | 第一章、ownership 图 |
| 层间因果、连续扰动、support 与 interaction | CLAIMS 07–09/18–20、复习卡 A | 第二章、propagation 图 |
| 三种策略、hindsight、成本与评估可比性 | CLAIMS 10–15/21–22、第二阶段 SCHEDULE_EXPERIMENT | 第三章、schedule 图 |
| 单例 vs population vs 恢复时序 | CLAIMS 08/16–21、复习卡 C | 第四章 |
| Gate P2 实际通过范围与未证项 | CLAIMS 23–26、Gate Handoff | 第五章 |

## 逐项源文一致性抽检

| 抽检点 | C07/Gate 原文定位 | 结果及保留限制 |
|---|---|---|
| 01 四状态而非四架构 | Findings L53–68 | PASS；mode 不是 Parameter |
| 02 Common authority | Findings L215–236 | PASS；同 step 不能拼 Main/Adam |
| 03 Index 权重、Adam 不移植 | Findings L224–236 | PASS；2.989763→0.224693 仅是初始化收益 |
| 04 三层迁移验证 | Findings L224–236，Progress L112–143 | PASS；FF parity / 30 param state / one-step smoke 分层 |
| 05 KL mean | Findings L205–214 | PASS；各层 KL 与 grad 仍需独立观测 |
| 06 四态因果拆分 | C07 Task Evidence Contract，Findings L253–276 | PASS；I 非零不必然为误差放大 |
| 07 CPU 单例边界 | Findings L253–276 | PASS；连续传播不必产生 support flip |
| 08 population 终局 | Findings L389–402，Progress L241–275 | PASS；28/28、0.228%–0.488% 限于当前样本/模型 |
| 09 hindsight 范围 | Findings L125–165，Task Plan L39–55 | PASS；SF 20010，FS 20100 fallback，非最优 oracle |
| 10 不同 horizon 比较 | Findings L330–366 | PASS；SF@20100 和 FS@20200 各比同 step sync |
| 11 FLOP 代理成本 | Findings L266–291 | PASS；Main-only 65.12% ≠ whole-model 1.88% ≠ kernel wall time |
| 12 不混 FP32/BF16 | Findings L344–378 | PASS；模型参数 exact 不等于评价数字完全一致 |
| 13 held-out 恢复时序 | Findings L378–402 | PASS；冻结 population 不能替代 train/held-out 同 cadence |
| 14 Gate 合同 | Gate P2 Handoff/Findings | PASS；历史 PASS/77 tests 不包括长上下文/生产 kernel |

## 三图的语义验收

- **ownership.svg**：唯一训练 authority + layer0 donor 只移植 Index weights + 迁移后 FF parity/smoke；未图示成 Adam 跨轨迹合并。
- **propagation.svg**：FF→SF / FF→FS / SF→SS 对应三种因果对比，I 表示非加性交互；不会让读者把四态误作四模型。
- **schedule.svg**：真实 `step=20000/20010/20100/20200` 的比例时间轴；FF 是 control；SF 与 FS 各自使用匹配的同步 horizon。
- 所有图片是**手绘机制图，不是本地原始 run plot**；没有凭视觉增加观察结论。正文图不重复显示。
 
## 可用性、重复与边界

- 默认学习入口只有 QUICK_RECALL 与 INTEGRATED_STUDY_GUIDE；第二阶段两篇深读保留供进一步推导，原 CLAIMS/QA 和历史原始文档保留证据功能。
- 9 页机制 PDF + 2 页快读 PDF 已在当前环境中实际生成，PDF 使用嵌入式中文字体和矢量图，逐页渲染检查；手机链接使用简单英文根目录路径。
- 未重跑任何训练、FP32/BF16 replay 或数据日志；local-only `runs/c07_*` 的可访问性继续交由已有 LOCAL_CODEX_FOLLOWUP，**无需另开重复 Codex 提取任务**。
- `material_quality=PASS_WITH_SCOPE`、`source_coverage=PARTIAL`、`user_acceptance=PENDING`，**STOP，不自动合并**。
