# Template v3 · 新材料 Pilot 独立自审

**评估对象**：[PILOT_WORKFLOW_DEBUG](PILOT_WORKFLOW_DEBUG.md)；**冻结输入**：[原始调试工作流](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTEST_DEBUG_WORKFLOW.md)。这是对**未参与七类模板归纳的材料**的一次 out-of-sample **写作结构演练**，不是统计意义上的独立盲测：同一个 reviewer 选择了样本、写稿并做静态 QA，可能存在选择与确认偏差。

## 1. 生成前的类型预测与实际选择

- 预期任务：读者能够在新的 learner-owned 实现错误中定位第一个错误语义步骤、选择对应 test lane、区分预期失败与 baseline regression。
- 原 7 类最接近 I 算法/接口、S 状态，可是**它不是实现一个算法，而是执行调试动作顺序**。因此按 v3 中“开放类型、不机械套型”的规则新增 **P / Procedural troubleshooting**（操作协议与排错流程）作为试验标签。
- 实际交付只产生一个 Main；Quick 不单独创建，因为原工作流已经简短，现有 3 个自核题和起始案例够用；Deep 不创建，因为真实源工作流和已有章节源码可直接承担详细查账。

## 2. 源合同逐项核对

| 核查项 | 原始源明确写了什么 | Pilot 实际怎么用 | 结论 |
|---|---|---|---|
| 调试真实函数 | deterministic pytest driver → real `src/msa_lab/` → debugger inside learner-owned code → shape/values/dtype/device → first semantic transition | §1、§3 的症状→输入→断点→最小 patch→再验收 | **PASS_SOURCE_SCOPE**；没复制第二实现 |
| 测试四通道 | `learning_debug/` may fail、`learning_tasks/` active until complete、`tests/` stable green、`learning_transfer/` optional | §2 四通道与失败升级规则 | **PASS_SOURCE_SCOPE**；不同 PASS 不混 |
| Test Explorer | 只发现默认 stable `tests/`，其它 lane 用命名 task | §2 说明 Test Explorer 绿不等于 chapter 过关 | **PASS_SOURCE_SCOPE** |
| C01 Watch | block_ids / token_ids / group_mask / torch.where / any 轴 | §3 的 `-1` 错误**假设**、形状与 index 观察 | **PASS_WITH_CONSTRUCTED_HYPOTHESIS**；没有指控源码实际 bug |
| C04 ladder | one gradient row→one-token boundary→acceptance→core gate→optional low precision | §4 分阶段，不提前把 transfer 当 gate | **PASS_SOURCE_SCOPE** |
| Code assistant | 只带 checkpoint/intent/failure/traceback/observed values/explanation/hint H0-H5 | §5 复制必要求助字段，不默认让 Codex 改完全部代码 | **PASS_SOURCE_SCOPE** |
| 完成证据 | 真实命令、实际结果、语义 invariant、deferred next concern | §7 要求命令、stderr/exit、首个错误、patch 与回归 | **PASS_SOURCE_SCOPE** |

**没有执行任何 IDE/pytest/GPU**，因此这里的 PASS 只指**写作内容与文档合同相符**。

## 3. 新情境是否真的可从文本做决策？

| 题 | 能否由本 Pilot 得到操作判据 | 代价与缺陷 |
|---|---|---|
| P1 Test Explorer 绿但 task 红 | 是：§2 明确 stable baseline ≠ active acceptance，返回 active task 的首个失败语义步骤 | 仍需实际输入/traceback 才能定位具体错行 |
| P2 notebook 复制版 PASS | 是：§1/§4 明确真实 `src` 与真实 pytest 是接线证据，不接受第二实现替代 | 实际断点要用户/IDE 执行，本文不能预知 bug |
| P3 optional FP16 fail | 是：§2+§4 按当前 Gate/可选 transfer 判别阻塞级别 | 如课程 Gate 后续改变，必须以新的 active task 为准，不能永远把 FP16 排除 |

结果：**3/3 都有可追到源文的判断路径**，但没有让独立人类或隔离模型回答这三个情境，不能称 3/3 答题通过。

## 4. 相对原工作流的增益与代价

- 原版本身就是一份优秀的**操作手册**：覆盖路径更直接，C01/C02/C03/C04 的 Watch 与 VS Code 设置更完整；若读者正身处 IDE 要照单操作，**原文可能更高效**。
- Pilot 的增量是：按“第一个错误语义转移”的**具体反事实案例**演示，明确 expected failing lane vs stable failing lane、合法输入 vs 实现错、复制版 PASS vs 真实源码 PASS，适合新学习者重新建立排错流程。
- 不能宣布 Pilot 胜原文：它省去了不少原始 Watch/命名 task 细节，照着做时要回源文。因此更好的使用方式可能是 **Pilot 做重新理解入口 → 原版做操作 Source**；这是一种类型适配的分层，不是质量冠军。

## 5. 对 Template v3 的修正建议

**发现 v3 未列出的新类型 P**：Procedural debugging / workflow：

```text
触发症状
→ 先判输入/环境/测试 lane
→ 真实对象中的第一个错误状态
→ 诊断分叉/最小修复
→ 最窄回归→扩大回归
→ 记录真实 evidence 与下一成熟度
```

它和 I 的区别在于：I 重点解释要实现的算法不变量，P 重点解释**遇到故障该执行哪些动作以及每一步什么观察会改变下一步**。两种类型可能共存，但不强制凑成两篇。

推荐保留 [TEMPLATE_V3.md](TEMPLATE_V3.md) 作为**pilot 前冻结的设计候选**，以上 P 类型作为 **v3.1 待讨论增补**，而不是悄悄回写 v3 然后宣称一开始已经包含此类型。

## 6. 结论与未完成项

- `NEW_MATERIAL_STRUCTURE_FIT=PASS_WITH_SCOPE`：即使遇到第八类资料，v3 的开放分类仍能避免把操作协议强行改写为数学推导/架构专题。
- `SOURCE_FIDELITY=PASS_DOCUMENT_LEVEL`：源文件的主要规则保真；故障故事仅为设计假设。
- `PILOT_BEATS_SOURCE=NOT_PROVEN`；`ACTUAL_READER_TRANSFER=NOT_TESTED`；`DELAYED_RETENTION=NOT_TESTED`。
- **下一步**：保留两种文本供用户在实际 Debug 场景择用；如需要 v3.1，先把 P 类增补提议和用户反馈一起审核，避免在同一轮中同时当 writer/reviewer/裁判而高估自己。
