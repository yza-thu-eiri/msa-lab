# Round 3｜21 题跨 Work 相对比较（静态证据审查版）

**审查性质**：已读取冻结的 W01/W02/W07 新版与旧卡、W03 新 Probe 与历史旧卡、W04/W06 的入口决策与 MAIN/QUICK、W05 的旧三卡与新版对照及 QA；对 21 个新条件问题，逐项判断这些材料实际提供哪些**可定位的推理支架**。这不是七名独立求解者的 blind evaluation，没有模型隔离/固定阅读时间后的真实作答记录。不能把“文档支持”写成“学习者完成 21/21”。

判题规则：[EVALUATION_PROTOCOL](EVALUATION_PROTOCOL.md)；题目和答案：[EVALUATION_TASKS](EVALUATION_TASKS.md) / [ANSWER_KEYS](ANSWER_KEYS.md)；固定代码/课程事实为 [FROZEN_CANDIDATES](FROZEN_CANDIDATES.md) 的 `be0f2c8`。原 Worker 的 V2_COMPARISON 只用来确认既有稿件关系，不作为独立评价分数。

## 一、逐题对比

### W01 — M 数学/梯度（当前 `f7fedbac`）

| 题 | 原短卡提供什么 | V2 Main 新增什么（可复查章节） | 同用途相对结果 |
|---|---|---|---|
| **M01** 三 Q heads 的共享 KV 梯度 | [旧卡 §2–3](https://github.com/yza-thu-eiri/msa-lab/blob/f7fedbaccc91ffac686ed8bcd54efbecb460b19c/docs/knowledge/workstreams/W01/REVIEW_CANDIDATES.md) 能说明为什么 K/V 累加；没有 `Pᵀ@dO` 的 G 轴收缩实算 | [V2 §2–3](https://github.com/yza-thu-eiri/msa-lab/blob/f7fedbaccc91ffac686ed8bcd54efbecb460b19c/docs/knowledge/workstreams/W01/V2_MAIN_REVIEW.md) 有 `[G,M]`、`[G,D]` shape ledger 与两头数值例；可推广到新 `G=3` | **V2 Main 支持更强**；短卡做 Quick 不失败 |
| **M02** 一 token O/LSE 双路径 | 旧卡 §4 说明「只有一个位置 Q/K 梯度可能零」，但 LSE 独立上游和 softmax score 梯度的关系未成完整步骤 | V2 §4 用 `S=[2]`、`grad_lse` 明确两条反向图；能解释新 `grad_lse=2` | **V2 Main 更强**；不能把“保留 LSE state”冒充 LSE upstream |
| **M03** 多 query 聚合 vs 重复索引 | 旧卡 §3 明确两个 query 同一原 K/V 必须相加 | V2 §3/§5 同时指明 selected-local→原 token、不同 query 写回与一次 advanced-index duplicate 的不同合同 | **V2 Main 更强**，但需限定重复索引仅为假设性扩展，不是 P1 已允许 |

**类型结论**：数学机制恢复应包含 **计算图→轴所有权→具体数值→写回语义**。旧短卡并不因缺细节被淘汰：它适合已经懂了之后的 60 秒唤回。

### W02 — I 算法/接口（`6e9c1cb`）

| 题 | 旧候选 | 新候选 | 同用途相对结果 |
|---|---|---|---|
| **I01** local/tie/invalid 新组合 | [旧卡 B](https://github.com/yza-thu-eiri/msa-lab/blob/6e9c1cb7290b9f316a8f3e708fd2b318792d802d/docs/knowledge/workstreams/W02/REVIEW_CANDIDATES.md) 已给 `+inf/-inf/Nb/-1` 规则 | [V2 §2 + 伪代码](https://github.com/yza-thu-eiri/msa-lab/blob/6e9c1cb7290b9f316a8f3e708fd2b318792d802d/docs/knowledge/workstreams/W02/V2_MAIN_REVIEW.md) 从分数到 IDs/count/support 全过程；能代入不同的 `N/Bk/q/k` | **V2 Main 更强**；旧卡适合规则速查 |
| **I02** causal 与 BlockMax 顺序 | 旧卡 A 提到 `causal mask→BlockMax`，没有具体污染分数 | V2 §2 先对 token 裁未来，再取 max，并演示未来大分数如何污染 relevance | **V2 Main 更强**，但假设起始 token scores 由真实 Index 得到并正确 mask |
| **I03** 三种故障隔离 | 旧卡 C 说明独立函数成功≠整个 Module 成功 | V2 §3/§5 明确 `real-to-fixed`、`known-good fixture`、`same-support differential` 能隔离的不同故障 | **V2 Main 更强**；不能将 fixed parity 说成 Router 最优 |

**类型结论**：算法/接口类最强表现是 **合同→可计算中间态→可实现控制流→失败 fixture**；不等于要求每份知识稿都附完整 Python 实现。

### W03 — S 训练状态/梯度（`47da436e`）

| 题 | 旧三卡 | Main v2 / Probe | 结果 |
|---|---|---|---|
| **S01** 两处 detach 同时失效 | [历史三卡 A](https://github.com/yza-thu-eiri/msa-lab/blob/168a5d1e5444d085f7a03bb5644a2535adf7f437/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md) 给两道 ownership 规则，能够提示方向但无完整 fault 判别 | [Main v2](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md) 解释路径；[Probe A1–A3](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/V2_STATE_AND_GRADIENT_PROBES.md) 的单因素矩阵足以组合推理；“同时移除”并未直接列在原四格，故该题**需要读者真正组合** | **Main+Probe 更强（非直接抄答案）** |
| **S02** warmup=3 | 旧卡 B 给 `s<W` 条件，短时已经足够查答案 | Probe B1 展开 `s=0/1/2/3` 的同类 safe-point 时间轴（例为 W=2），有条件迁移至新 W=3 | **Quick 速答持平；Deep 状态恢复 Probe 更强** |
| **S03** model-only 与早恢复 RNG | 旧卡 C 列状态与初始化不同 | Probe B2–B3 给了 load API 的真实先后、data cursor、Adam/RNG/mode 的可观察检查字段和历史已测 fault 与新构造 fault 的边界 | **Probe 更强**，不是证明任意分布式 crash recovery |

**类型结论**：训练状态类不宜只有参数列表。应该用 **authority→时序 safe point→状态转移→错误注入/对照字段** 组织 Deep；Main 不需要因此重写。

### W04 — D 实验诊断（`006f158e`）

| 题 | 哪种候选能帮忙 | 比较依据 | 结果 |
|---|---|---|---|
| **D01** 新 KL 平台假设设计 | [V2 Quick A/B](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/V2_QUICK_RECALL.md) 把“先列假设与 probe”放在答案前；[FINAL Main §1–4](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/FINAL_REVIEW.md) 给历史判别序列 | 若目的是**先自行诊断**，Quick 适合；若忘记知识要复原，则 Main 适合 | **COMPLEMENTARY**；不能让先看答案的 Main 参加无提示第一屏 |
| **D02** 8row/32row objective | [旧卡 B](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/REVIEW_CANDIDATES.md) 和 Main 都明确不能跨 objective；[ENTRYPOINT §2–3](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/REVIEW_ENTRYPOINT.md) 指向 C06 Findings/Playbook 核对 full-pool、optimizer steps/passes | 数字查账需 Source，Main 只还原原则；新平台自测则 Quick | **COMPLEMENTARY**，没有唯一“长稿胜” |
| **D03** seed/precision 判据 | Quick 能提示“是否匹配 dtype/seed”，但不能保证真实 run provenance | Entry §3 明确真实末窗 raw 曾为空、不能把代码推断当历史 R3 seed config；详细需要原 run | **SOURCE_REQUIRED**；任何复习稿都不能替代缺失实物 |

**类型结论**：诊断型需在两个不同使用模式间分层：**先独立提出竞争假设/判别 probe** 与 **随后按历史证据理解归因**，另设 Source 账本。把它们合成一篇会提前泄题。

### W05 — M+D 数学/功能实证（`a69958e`）

| 题 | 旧卡/成熟 Router Review | v4.1 主稿 | 结果 |
|---|---|---|---|
| **MD01** 同 mass 不同 Value | [旧卡 S1](https://github.com/yza-thu-eiri/msa-lab/blob/b557fc74cffca1e7a2cbcb757c782411a0e08a4e/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md) 有 Value 方向提示、NLL 链，未显式写条件均值公式 | [v4.1 §1.1](https://github.com/yza-thu-eiri/msa-lab/blob/a69958e519a6f79f8d92a1a295299b14e8441981/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md) 定义 `m,μS,μdiscard` 与公式，可直接算新数字 | **v4.1 更强**；成熟 Review 保留全调查上下文 |
| **MD02** Coverage 与 NLL 反向 | 旧卡第二张已指出 mass-Oracle≠任务 Oracle，Quick 速答**并不差** | v4.1 §2 给约束、平均与 tail 机制，把 loss 与 coverage 分成不同对象；题设 NLL 还需从 `logsumexp` 公式计算 | **Quick 规则持平；完整解释 v4.1 更强** |
| **MD03** same-θ gap | 旧卡第三张有双训练分叉图，但较少同权重数学记号 | v4.1 §3.1–3.2 明确 `g(θ)`、2×2 对照、step100 endpoint 与 trajectory5 并非同一轮 run | **v4.1 更强**，不能把跨参数差当纯 execution gap |

**类型结论**：研究型数学总结最有价值的是 **一个可迁移的方程＋受控实验条件＋与任务指标不等价的反例**。结论 `KEEP_EXISTING`，不是重新发明另一份模板正文。

### W06 — A 系统架构/成本决策（`c632e0d`）

| 题 | FINAL_REVIEW / Quick | 五章 Main + 专题 | 结果 |
|---|---|---|---|
| **A01** 两份同 step authority | [FINAL A](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/FINAL_REVIEW.md) 主要区分实验类型，只有简短状态提示 | [INTEGRATED §1](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/INTEGRATED_STUDY_GUIDE.md) + [State Deep](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/STATE_OWNERSHIP_AND_MIGRATION.md) 提供 Main/Adam/Index source of truth 与 init/resume/intervention | **Main+Deep 强**；若只查摘要 FINAL 更省阅读 |
| **A02** 非加性交互 | FINAL B 已给 `I` 定义、support 不变仍可传播，不应低估 | 五章 §2 给 CPU probe 到 BF16 population 的限定性桥接，多一层“从单例到覆盖度” | **同一短问题两者持平；需要论证层级时 Main 更强** |
| **A03** 共同 Q / 累计成本 | FINAL C 有成本公式和负证据 | 五章 §3–4 + [Schedule Deep](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/SCHEDULE_EXPERIMENT_DESIGN.md) 对 comparator、horizon、成本代理分层和实际决策路径更完整 | **Main+Deep 强**，但题设合成 cost 比较不足以证明生产最优 |

**类型结论**：复杂系统需要 **来源 authority→可比干预→多种成本口径→证据强度→可执行决策**；FAQ 风格的 FINAL 是有用的 Archive/短速查，但不再作为并列 Main。

### W07 — H GPU execution（`65a4d388`）

| 题 | 原六张概念卡 | 深度机制稿 | 结果 |
|---|---|---|---|
| **H01** 8-lane 新 Shuffle | [旧卡 §4](https://github.com/yza-thu-eiri/msa-lab/blob/65a4d388e8dad78402de8755159fee204fff8121/docs/knowledge/workstreams/W07/REVIEW_CANDIDATES.md) 能说 warp0/lane0 汇总，并非所有 lane 都获最终值 | [V2 §1](https://github.com/yza-thu-eiri/msa-lab/blob/65a4d388e8dad78402de8755159fee204fff8121/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md) 有逐轮来源集合、mask/width 限制，能迁移到宽度8但需要重新核对参与线程 | **V2 更强**；不能把全 warp 代码直接当非满 warp 正确实现 |
| **H02** 新 Hillis–Steele 输入 | 旧卡 §5 只谈同步不能等价“同时起跑” | V2 §3 的逐轮 Shared Memory 状态、读旧/写新双 barrier 可以替换新四元输入独立演算 | **V2 更强**；不是已在 GPU 上运行新输入 |
| **H03** 新 Blelloch Down | 旧卡 §6 有 Scan 用途、排他偏移和防抢写，不提供 down-sweep 旧值保存原理 | V2 §4 给 Up/down table、`t=old_left`、parent prefix 的顺序，可迁移到新4元素 | **V2 更强**；单 block/2幂前提保留 |

**类型结论**：GPU 类不能只给术语与类比，应给 **lane/thread owner→每轮状态→同步范围/内存可见性→代码片段→边界与实际成本**。旧卡作为概念速查仍有作用。

## 二、跨类型共同发现（没有全局冠军）

1. **“深稿胜出”只限重建型任务**。W01/W02/W07 的 V2 主稿明显多了中间状态，不证明它们在 60 秒快速唤回上胜过旧卡。针对学习场景比较，不能用长度作为胜负原因。
2. **状态类需要可观察故障**：W03 若只列 checkpoint payload，难发现 RNG/cursor/mode/optimizer 各自的状态断裂；Probe 对反事实显著增值。
3. **诊断类有天然的两个入口**：W04 Quick 提前让读者判断，Main 后给历史案例；W06 Quick 与 Main 同样分工，但 W06 Main 必须整合系统 authority 与成本，不是把实验树换个标题。
4. **研究型公式需可推导且有边界**：W05 的 `m(μS−μdiscard)` 与 `g(θ)` 是可迁移工具，而不只是高度浓缩的实验数字。
5. **原始来源与复习材料职能不能混**：W04 原窗口实物如果缺失，只能 Source pending；不会由于 Main 写得好自动变成实测验证。
6. **不可把旧 Quick 一律判负**：在规则速查、诊断先测、短证据查阅场景，多数旧稿仍有明确优势；合理架构是按需组合，不是七篇全文混合。

## 三、结果等级与尚未完成的外部验证

- `COMPARISON_LEVEL=STATIC_SOURCE_ANCHORED`：21/21 题有逐项候选定位与差异解释；**不是**21 次独立 answerer run。
- `FACT_FIDELITY=CHECKED_WITH_SCOPE`：机制基于已读取冻结文档和部分冻结源码；本轮没有把全部 21 道新输入运行仓库 PyTorch/GPU 测试。
- `ACTUAL_LEARNER_TRANSFER=NOT_TESTED`；`DELAYED_RETENTION=NOT_TESTED`；`TIME_BUDGET_RANDOMIZED_TRIAL=NOT_DONE`。
- `CONCLUSION=TYPE_ADAPTIVE_TEMPLATE_SUPPORTED_AS_DESIGN_HYPOTHESIS`，还需要 [Template v3](TEMPLATE_V3.md) 的**新材料 pilot** 检查迁移，不自动触发 W90。

审查者下一步：检查新材料在本身无对应 V2 历史模板时是否仍能生成一份结构合理、能指导学习的稿件；再由用户选择是否开展真实延迟自测。
