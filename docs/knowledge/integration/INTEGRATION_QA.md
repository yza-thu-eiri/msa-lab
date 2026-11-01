# W90 · W01–W07 集成质量审查

> 执行日 2026-10-31。**已执行的是 GitHub 远端 tree/diff/引用检查和文档内容/冲突审查**，不是运行 PyTorch、CUDA、训练、W10 Wiki lint 或真人延迟测验。用户只授权了 W01–W07 的串行 staging 与最小修补；`learn/phase3` 没有修改或创建自动合入 PR。

## A. 严格写入范围：PASS

- 集成分支 `knowledge/integration-staging` 从最新 `knowledge/dispatch-base@01fdb13f914bf32d9c0f98078ef2b66feaddcc29` 建立。
- 对七个 worker 的 `merge_base` 逐个检查：全部等于 W00 `f533c6411a0b5c4b16f5eac7087618a733769321`；相对 W00 全部 diff 仅在各自 `docs/knowledge/workstreams/WXX/`。
- 七个 worker 通过 Git tree **按固定完整源 SHA**、逐包专属目录加入 staging，共 85 个文件；7 次有序提交及 head SHA 见 [MERGE_LOG](MERGE_LOG.md)，并使用 expected-SHA 原子分支推进。
- 集成最终 diff 相对 dispatch-base **88 个新增文件**（85 个 WXX + `integration` 中此前已新建的 3 个 W90 文档；本 QA 加入后为 89）。所有文件名均落在 W01–W07 专属目录或 `docs/knowledge/integration/`，**无越界路径**。
- `src/`、`tests/`、`CURRENT_STATE.md`、原 Phase1/2/3 Source/Gate/Findings、其他 WXX、原课程任务卡 **没有被此分支修改**。

## B. 原始文件完整性：PASS

| Work | 从 worker 固定 SHA 复制的文件 | Staging 可见 | 对源存在内容差异的文件 |
|---|---:|---:|---|
| W01 | 10 | 10 | 0 |
| W02 | 8 | 8 | 2：`V2_MAIN_REVIEW.md`, `CLAIMS.md` |
| W03 | 12 | 12 | 2：`REVIEW_CANDIDATES.md`, `V2_STATE_AND_GRADIENT_PROBES.md` |
| W04 | 12 | 12 | 3：`FINAL_REVIEW.md`, `V2_QUICK_RECALL.md`, `REVIEW_ENTRYPOINT.md` |
| W05 | 13 | 13 | 0 |
| W06 | 21 | 21 | 3：`INTEGRATED_STUDY_GUIDE.md`, `REVIEW_CANDIDATES.md`, `V2_QUICK_RECALL.md` |
| W07 | 9 | 9 | 1：`V2_MAIN_REVIEW.md` |
| **总计** | **85** | **85** | **11** |

对照冻结原 Git tree 的每个文件路径+blob SHA，验证了全部原文件存在，且唯一改变的恰好是上述 11 个。**并非**将同一来源目录的历史 Source/QA 内容重算或覆盖。W06 三张 SVG 在 21 个源文件中被原样保留。

## C. 主张与来源：PASS_STRUCTURAL_WITH_SCOPE

- 七包各自有非空 `SOURCES.md`、`CLAIMS.md`、`QA.md`，Claims 均至少 8 条；已核对原 worker QA 和 [Round3 逐题文档适配审查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/template-eval-round3/docs/knowledge/template_eval_round3/COMPARATIVE_AUDIT.md) 的不同证据职责。
- 在每包 `CLAIMS.md` 选前 8 条**共 56 条**，提取其指向 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的引用；冻结初稿合计 **92 处**，逐一核对 SHA 与源文件路径 **92/92** 存在；另按各条的**第一处源锚点**读取对应固定源码/文档正文段落，确认核心叙述与原文方向相符。W02-03 的首选链接原本只指章节 Gate，已追加更直接的 C01 数学合同链接，故**集成后该 56 条合计 93 处引用**。
- 这次还实际读取并检查了 **56 个主张的第一处原文附近**，但并非对每个主张的**所有第二/第三个来源、全部限定与全段原始上下文**做穷尽复核。原 worker 更完整的 CLAIMS/QA、Round3 的 21 题审查及 W04 的原始日志复算另有证据等级；没有运行 GPU/模型试验。
- 对实验数字的口径不改：W04 R4/R5/R8 末窗 1000×3 及 R8 全池 200 条的后来重新统计**有独立远端来源**，仅在 W04 导航中追加 2026-10-31 状态，并**保留冻结 W04 当时远端为空的历史记录**。

## D. 阅读导航与链接：PASS_SCOPE

- 对 **13 个关键文档**（W01/W02/W03/W04/W05/W06/W07 主稿，W03 Probe，W04/W06 Quick，W04/W06 Entry 和 W06 archive）检查所有 Markdown 本地相对链接：未发现目标不存在。图也通过同一规则检查。
- 新建 [唯一中文阅读入口](LEARNING_ENTRY.md)，其中 **11 个相对链接全部存在**，按 W01–W07 的不同问题直接指向正确 Main/Quick/Deep；没有要求用户同时读完 85 份文件。
- **W06 版本导航已纠正**：五章主稿不再把旧 `QUICK_RECALL.md` 作为当前推荐 Quick，而指 `V2_QUICK_RECALL.md`；旧候选卡转指唯一 `REVIEW_ENTRYPOINT.md`。旧文件仍可在 Archive 查阅。
- **W04 Quick** 的竞争假设示例不再在第一题括号里提前告知；答后区仍留完整判断树。

## E. 跨 Work 边界与认知合同：PASS_DOCUMENT_SCOPE

1. **W01 与 W02 对 raw block IDs 的“顺序”不冲突**：W01 support 消费者接受合法、可无序、无重复的有效 IDs；W02 selection producer 额外输出升序、尾 `-1` 的 canonical 元数据。**生产者严格于消费者**，不能互相覆盖合同。
2. **W02 选中块数与 W03/W05 的概率支持集**：W02 `valid_count` 是块槽位计数；W03 KL 及 W05 attention 功能都作用于**实际可读 token 集合**。本次对 W02 加了最后三项检查，防止将二者混成一个数。
3. **W03 Routing-KL 与 W04/W05 最终指标不能混淆**：KL 只比较已选中位置的概率，不能直接监督未选块；W04 的平台训练目标、W05 的 NLL/覆盖率是不同问题，不能用 KL 降低宣称语言预测误差必降低。
4. **W03 单层恢复与 W06 双层干预**：前者讨论同合约的 `global_step`、RNG/optimizer/data 恢复；后者在受控保留状态下故意改逐层模式来比较策略，**不能冒充普通 exact resume**。
5. **W06 的四态不是四模型**；W07 的 S08 课堂计算与 GPU 性能/Kernel Gate 也不是一回事。W07 没有擅自宣布 S09 已完成或训练成果已生产成熟。
6. **相同证据的时间不能抹平**：W04 旧入口记录的是修复前空 JSONL；Stage G R3 记录的是修复后远端可重算。这是先后两段审查事实，不是矛盾的原始训练结果。

以上为审查者对已有冻结资料的**文档合同和跨稿文字一致性**核对，不是新学习者在七域全部答题正确。

## F. 教学质量门：PASS_SCOPED，仍需读者抽样

按照 [Template v3.1](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/template-eval-round3/docs/knowledge/template_eval_round3/TEMPLATE_V3_1.md)：
- W02 主文原已有 `valid_count`/tokens 区分，这次补结果检查；`CLAIMS` 的 W02-03 再补直接的数学合同来源锚点，不改变主张；
- W03 用普通中文先介绍 Index/Main/KL 的职责与恢复训练的完整状态，新增 `s`→第 `s+1` 次计算时间线，Probe 首次解释前面网络；
- W04 主文先讲异常、Quick 避免先提供候选假设；
- W06 首屏解释四态、Quick 先给词义，统一唯一 Main；
- W07 首屏改为线程持有值/交换值/同步的具体动作，完整 GPU 逐轮算法未删；
- W01/W05 主体 KEEP；没有理由按模板制造新冗余。

**这证明了文档差异符合预定修改要求，不代表用户阅读后的即时恢复率或延迟保持已经实测。** 如果用户觉得任何段落仍是术语堆叠，应优先修正语言，而非判用户基础薄弱。

## G. 仍然没有完成的门（故不宣称全 W90 PASS）

- `W08 / W09 / W10` 未在授权范围；尤其 W10 的 Wiki lint、fixtures 与 Archive+Review+Wiki 成本比较在此轮**未执行**。
- 未为这些改动运行新的代码测试/GPU 基准：修改仅为知识文档及导航，不触碰执行源码。
- 未对七份文档进行独立读者随机化分组或跨周保持率验证；仅有 W02/W03/W07 v2 的同日闭卷原始数据，见 Round3 记录。
- 用户最终**阅读抽样确认**与是否向 `learn/phase3` 申请 PR 仍待确认，`learn/phase3` 和 `main` 保持原状。

**2026-10-31 后续用户确认**：已查看整理后的中文统一阅读入口，反馈“还不错，OK”；因此 **W01–W07 的阅读体验抽样 = ACCEPTED_BY_USER_WITH_SCOPE**。这不是延迟学习试验，也不授权自动合并。W08–W10 尚未验收，`learn/phase3` 未动。

**W90 slice 状态**：`W01_W07_STAGED / SOURCE_LINK_QA_PASS / CONTENT_PATCH_QA_PASS / USER_READING_SAMPLE_ACCEPTED / W08_W10_NOT_ADMITTED`。

---

## H. 2026-11-01 用户批准后三包接纳的全十包 QA

**时间边界**：上面的 A–G 是 2026-10-31 W01–W07 第一轮结论。这里是在用户明确接受 W08/W09/W10 为 `ACCEPTED_PARTIAL` 后，独立核对的新时点事实，**不复写前轮的“尚未纳入”历史描述**。

### H1. 文件及源身份：PASS

- 原 W00：`f533c6411a0b5c4b16f5eac7087618a733769321`；三个新增 Work 与此 base 比较，`behind_by=0`，专属范围 W08/W09/W10 没有越界。
- staged 新接纳：W08 10 文件（源 `1a57a715...`）；W09 16 文件（源 `b42cc9fa...`）；W10 13 文件（源 `f0999a7...`）；严格串行 stage commit 见 [MERGE_LOG](MERGE_LOG.md)。
- 通过远端递归 Git Tree 逐个对比 **十包 124 个源文件的路径+blob SHA**：没有丢失文件或新增 Work 内杂项。W01/W03/W04/W06/W07 等有 **11 处历史获授权修订**；W08/W09/W10 合计 39 个文件在 staging 与原 worker 的 blob SHA **全部一致**。
- 与 dispatch-base `01fdb13f...` 比较，GitHub 返回 **129 个 changed paths = 124 Work 文件 + 5 个 integration 文件**（补本 QA 前）；无 `src/`、`tests/`、`CURRENT_STATE.md`、课程旧 Gate/Findings 修改。阅读入口、日志、归属表与覆盖表均只在 integration 目录新增/修改。

### H2. 导航/去重/主张口径：PASS_WITH_SCOPE

- 静态检查 **24 份关键主稿、入口、QA/来源页**合计 **118 个 Markdown 本地相对链接**；除 W10 README 中 `fixtures/` 是一个真实 Git tree 目录外，其余目标均为 Git blob，未发现失效相对路径。原 W01–W07 第一轮检查保留。
- [OWNERSHIP_AND_DEDUP](OWNERSHIP_AND_DEDUP.md) 固定 12 组知识 owner：W02 负责选块/合法 token 合同；W03 负责 Index 与 Routing-KL/恢复训练；W04 拟合诊断；W05 下游指标；W06 双层切换；W07 GPU；W08 真实学习行为；W09 证据身份；W10 结构化 Wiki。**不复制其它 Work 的成熟主稿来制造冗余**。
- W08 的个人学习聊天取证是匿名化审查；**594 个导出会话、34 个主 MSA 对话、21 条审核事件**不能当学习通过次数。
- W09 旧文的 `LOCAL_RUN=NOT_OBSERVED` 是当时事实；新文件说明 Stage G 后续恢复/独立数值复核。W04 的三组 last20k JSONL 能重算 KL，但**不等于训练重新执行**；无法复原的 dirty patch 仍未证。
- W10 的 Wiki 页用于来源版控与跨章引用，不成为 P1–P3 技术正确性或个人记忆的新 authority。Karpathy 原始 `llm-wiki.md`（2026-04-04，Gist `442a6...`）已核对三层结构（Raw / Wiki / Schema）、ingest/query/lint、index/log 的原文，**不是 MSA Wiki 使用收益实验证据**。

### H3. W10 程序 QA：LOCAL_EXECUTION_PASS / STAGED_STATIC_CHECK_PASS

**真正执行的检查**：在本次可用的本地 Python 3 环境，对 W10 原始生成工作目录 `/mnt/data/work_w10/` 的 `lint.py` 与 `fixtures/run_cases.py` 执行：

```text
python lint.py --root fixtures/good --json
exit 0, status PASS, pages 2, claims 2, errors []
python fixtures/run_cases.py
exit 0, SUMMARY 14/14  （1 正例、13 负例）
```

十三种负例依次覆盖：来源缺失、引用未知来源、重复 page ID、断链、claim 锚点缺失、目录缺页、日志格式、私有来源类型、路径越界、未固定来源版本、缺负面边界、无效日期、引用不存在的被替代主张。

**GitHub staging 单独检查**：真实读取已提交 `lint.py`、`cases.json`、runner、两个样本页、索引、日志和源文件。13 个用例的名称互不重复，所有 `expect` 错误码在已提交代码中都有对应检查分支，样本页引用 40 位冻结来源 SHA，runner 确实调用 Python 子进程并检查退出码。这是**远端源码静态核对**。

**重要限制**：实际运行的是原工作目录中的版本；**并未将已提交 Git blob 的字节下载后再执行一遍**。两份文件并非严格相同的 Git blob SHA，因此不能声称“本次在云端重新执行 staging 版本 14/14”。W10 的原工作包 QA 报告与 staged 静态检查作为两种不同证据记录。由于 W10 按 `ACCEPTED_PARTIAL` 接受，这一限制留给部署或正式 PR 前的实际 checkout/CI 确认；绝不冒充 production CI。

### H4. 仍需用户最终验收或新的实验

- W08 原始 10 月中旬 R0–R8 网页对话未定位，且未进行真人新题跨周无提示测量；**缺失不自动重判 W04 技术实验**。
- W09 原 dirty patch、部分失败 stdout、完整历史训练重跑仍不可证明。
- W10 `EVALUATION.md` 的 **Wiki vs Archive+Review 同源 A/B 未执行**，准确率、人工审查成本和检索效率收益保持 `UNKNOWN`。不能据静态 lint 宣布 Wiki 比现有学习总结更好。
- W01–W07 此前用户已确认阅读样本，但 **W08–W10 新加入内容与全十包最终结构仍需用户一次集中验收**。最后由用户决定是否申请向 `learn/phase3` 的 PR；这里不创建 PR、不改学习分支、不合并到 `main`。

**综合状态：`W01_W10_STAGED / WORKSTREAM_FILE_QA_PASS / CROSS_WORK_OWNER_PASS / W10_LOCAL_FIXTURE_PASS / W10_STAGED_RUNTIME_NOT_REEXECUTED / A_B_UNTESTED / FINAL_USER_ACCEPTANCE_PENDING`。**
