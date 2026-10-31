# W02 · V2_COMPARISON：旧稿与类型自适应主文稿对照

> 比较对象：旧 [REVIEW_CANDIDATES](REVIEW_CANDIDATES.md) + [CLAIMS](CLAIMS.md) + [C03 原 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)，与新 [V2_MAIN_REVIEW](V2_MAIN_REVIEW.md)。**比较的是材料结构/自带推理能力，不是用户真实保持率；不宣称已进行盲测。**

## 1. 类型、学习目标和决策

- **主类型 I（算法实现/接口）**；辅类型 C（必要数学与反例）。
- **目标**：在忘记 `scatter`、`sort` 具体 PyTorch API 时，仍能重建 Index→Selection→Main 的中间形状、数学语义、canonicalization、支持集与模块 owner，并能设计最小测试。
- **旧稿优点**：四张短卡压缩率高，正确抓住 ranking vs canonical、block vs token support、producer 更严格、C03 fixed control；已有成熟的 C03 Closure 保存工程讲解，因此旧稿作为**速读/导航**很好。
- **旧稿不足**：四张卡给的是**过程名与边界**，没有一个同一组具体数字贯穿 token→BlockMax→stable top-k→-inf→sentinel→-1→token support；“如果真忘了中间逻辑还能重建吗”缺观察手段。
- **成熟参照**：C01/C02 Task 和 PyTorch Phase2 Notes 提供准确 API/合同；C03 Closure 已提供 ownership、测试和 production map。重复写这些会稀释新信息，因此**不重写 C03 的 11 节和整个 API 字典**。
- **真正增量**：新 `N=14,Bk=4,k=2` 的 `q=9/q=1` 双行手工演算、4 类标记严格区分、7 个最短错误反例与测试、新 `N=11,Bk=3,q=6` 的迁移题。
- **决策**：**RESTRUCTURE**（针对 W02 长期恢复的主文稿；原四卡**保留**作简短索引）。新增 `V2_MAIN_REVIEW.md` + 本比较 + V2 QA。不另造 QUICK_RECALL：旧 `REVIEW_CANDIDATES` 已承担短入口，不增设重复文件。

## 2. 具体恢复任务：旧稿能支持到哪一步？

| 再进入任务（只是文档适配性测试） | 旧稿能提供什么 | 旧稿缺少什么 | 新稿补在哪里 | 相对判断 |
|---|---|---|---|---|
| T1：给 `q=9,N=14,Bk=4,k=2` 的有 tie/未来高分的 score，求出每阶段 score/ID、最终 `valid_count` 与有效 token 数 | A/B 提供正确算法关键字及 `k×Bk` 陷阱 | 缺从原始 score 到 masked BlockMax 的**同例数值**，不能直接对照每一步是否错 | §2 展示 causal token scores、`Midx`、stable ranks、canonical IDs 和 effective support（6 个） | **新版更好**（可手工逐步验算） |
| T2：如果 invalid ID 先置 `-1` 再排序，为什么出错？怎样最小测试？ | B 能说“会跑到前面”，给 `Nb` sentinel 的原则 | 缺具体有效/无效混合 row 和错误实现对照测试 | §2 `q=1` 得 `[0,-1]`；§3 显示错误 `[-1,0]` 和断言 | **新版更好**（反例充分） |
| T3：real 错 fixed 对，如何定位？为什么 GPU Top-k 替换不应改 Main input？ | C/D 对架构和诊断判断已很到位 | 缺完整 Parameter/temporary/metadata 与实例化消费者同图，实操故障判别不够分层 | §5 的 owner 图和两个 producer、一条 Main 路径、差分验收 | **新版小幅更好**；C03 Closure 对完整架构仍更全面 |
| T4：新条件 `N=11,Bk=3,k=2,q=6` 下独立重建 | A/B 有提问但依赖临时自行造例子 | 缺自检、最小测试与不照搬本章样例的迁移条件 | §6 独立题及可对照答案 | **新版更好**（只表示自检入口存在，未测用户） |

## 3. 五轴相对评估（0–3；人工材料判断，无统计显著性）

| 维度 | 旧稿 | 新稿 | 引用具体判断依据 |
|---|---|---|---|
| **F 来源保真** | **3** | **3** | 旧 `CLAIMS` 已准确限定 local/k、sentinel、producer/consumer 与 C03 历史切面；新稿 §1/§5 维持相同原始合同，并在 §2 明言样例为构造输入。没有把 source-reported 写成 reproduced。**持平** |
| **T 类型匹配** | **2** | **3** | 旧 A–D 适合概念索引；新稿 §1–§4 用具体 shape/值/不变量/反例表达 I 类“算法重建”。**新版更好** |
| **R 推理可恢复性** | **1** | **3** | 旧 B 只有排序步骤；新 §2 含 `top_values/top_ids` 和不同 query 的 `valid_count`，§6 给第二套题。**新版更好**，但真实隔周保持待测 |
| **X 新情境迁移** | **1** | **2** | 旧 C 有 Kernel 替换问题；新 §3、§5、§6 能提出错误检测与模块 API 迁移，但没有真实新 Kernel 实测。**新版更好** |
| **N 有效密度/去重** | **3** | **2** | 旧四卡极短且优先链接 Closure；新稿较长，少量形状/所有权与 Closure 重复，靠具体数字链补偿。**旧版更好作速读** |

**结论不是“新版替代所有旧稿”**：对于 **从零恢复实现思路**，选新 `V2_MAIN_REVIEW`；如果只是回忆知识地图，继续使用旧 `REVIEW_CANDIDATES`。究竟哪版更能改善你的实际长期保持，仍然 **需用户验证**。

## 4. 证据与版本边界

- 事实来源锁定 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；新稿额外数值例子由既有合同手工推演，**不是原课程历史 stdout，也不是本轮执行 PyTorch**。
- 未加载全部 GPT 历史/归档对话；任何 learner“当时掌握/现在掌握”的结论只保留源记录的证据等级。
- `src/msa_lab/model/msa_attention.py` 属于后续成熟版本；C03 学习关闭时未验证 Routing-KL、完整训练、正式 GPU kernel。
- 原稿不动；改稿只在本 W02 目录，W90/用户仍可选择旧、新或混合版。

## 5. Dispatch 对照后的第二轮修订（2026-10-31）

**修订原因**：新版 §2 虽已覆盖完整数值演算，仍偏向“看懂一张已经算好的表”；类型 I 的最终目标应是**从中间 shape 与语义重建算法控制流、复用函数边界并设计独立故障测试**。因此维持原判 `RESTRUCTURE`，只对 `V2_MAIN_REVIEW` 做定点增强：

| 对应 dispatch 的验收要求 | 旧 V2 的表现 | 本次实质增量 |
|---|---|---|
| 根据 shape/不变量重写核心算法，而非记流程名 | 有全链路表和一套 quiz，但没有对应可执行控制流 | 新增单行算法骨架：`ranking clone → +inf → stable IDs → top-k values → invalid → count → Nb sentinel → canonical → -1`；说明 tie 的成立条件 |
| 解释 metadata 与 token support | 有完整 token 集合示例 | 补 `effective_keys` 骨架、`[B,N,Hkv,N]` support 的真实物化/消费者关系、第三组 local-only 边界 |
| 遇到 real/fixed 不一致应如何定位 | 单段文字，容易把路径一致性误当 Router 正确性 | 用三种同条件对照矩阵区分 real-to-fixed、known-good fixture 和 same-support Oracle |
| 能自主完成一套新条件 | 题目后马上是答案 | 将自检答案移到文末单独区；仍未进行真实 learner 测试 |

**相对判断**：新版主文稿比旧 W02 四卡更适合算法/接口的“重新动手”；原四卡仍更适合日常高频速读；原 C03 Closure 对完整工程历史更权威。没有必要额外产生 QUICK_RECALL 或把 Review 改写成新的 11 节 Closure。

**测试证据**：新算法骨架在独立标准 Python 环境下通过四组手工 fixture；这验证的是解释性伪代码与文档一致，**不等于**仓库 Reference/pytest/GPU 或用户延迟保持验证。详见 [V2_QA §5](V2_QA.md)。
