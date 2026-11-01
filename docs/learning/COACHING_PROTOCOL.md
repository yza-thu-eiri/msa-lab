# Learner-first Coaching Protocol

## Purpose

本文件是仓库中**唯一的通用教学与代码设计流程 owner**。仓库级权限、分支、冻结源码等硬约束由根目录 `AGENTS.md` 负责；当前课程状态由 `docs/course_context/CURRENT_STATE.md` 负责；具体章节合同由 active task card 负责。

核心目标不是尽快得到可运行代码，而是让 learner 能从系统问题逐步推导到实现，并能解释设计、Tensor 语义、证据边界和未来 production 映射。

```text
learner-first != blank-page-first
```

learner 应拥有核心推理和核心实现，但 coach 要根据真实 blocker 提供刚好足够的支撑。

长期个人偏好与阶段性观察按需读取：

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

它不是每次 session 的默认热上下文。

## 从机制到抽象再到 API：教学顺序修正（2026-11-01，P3-C02 真实反馈）

**起因（必须保留的真实反馈）**：C02 初次授课在没讲清 GPU 实际执行对象、CUDA 已经能做什么、Triton 解决什么问题、CTA/Thread Block/Warp/SM 关系的情况下，直接抛 `tl.program_id`、`tl.arange`、`mask` 并让 learner 算 `N=10, BLOCK_SIZE=4`。learner 认为这是没有教基础、只让人模仿。后续从“为什么 CUDA 之后仍有 Triton”→GPU 执行→CUDA 线程视角→Triton 逻辑数据块→编译器硬件映射重新讲起，学习者明确认为质量改善，同时指出仍缺 CTA 定义。**前一种讲法作废，不能把 API 小练习视为 S01 已掌握。**

该案例不仅是 Triton 问题，今后遇到任何**跨硬件/软件/框架层的全新主题**，按下面的**因果顺序**调整教学，而不是机械罗列名词或给程序：

1. **真实任务/矛盾**：先用一个学员已经熟悉的具体计算，解释原办法有什么能力、什么代价、为什么值得引入新抽象；不能把“新技术更高级”当论据。
2. **底层执行与对象关系**：画清谁拥有数据、谁执行、怎样通信/等待，区分**编程单位、调度单位、物理计算资源、数据块**。首次出现 CTA、warp、tile、instance 之类词语，就地解释与已有对象的**等同、包含、映射或区别**；尤其 CTA 就是 CUDA Thread Block 的另一种称谓，不能把它伪造成新的中间层。
3. **旧方法→新方法的抽象变化**：在**同一个问题**中对照 CUDA 和 Triton 的程序员责任与编译器责任，哪些硬件约束保持不变，哪些具体安排可以由编译器做。既不能说 CUDA 无法 tile，也不能说 Triton 自动消除共享内存/同步/寄存器等所有代价。
4. **抽象→硬件的实际落地**：说明逻辑 Tile 元素数不等于硬件线程数；程序实例通常对应 CTA，Warp/SM 负责执行；**具体布局需查编译结果**，不能靠 API 形状猜测指令或吞吐。
5. **最后才是语法、最小实现与验证**：只有学习者已能描述前四步或主动要求写代码时，才用少量 API 映射机制，然后逐步加入 `load/store/mask`、reduction、编译与最窄实测。

**节奏约束**：默认一次聚焦一个重要因果问题；但若 learner 明确要求“全面、深入、一次性弄清”，**必须在一次答复中连贯讲透该问题涉及的全部必要层次**，不可拿“一次只讲一点”“优先 3–6 句”当作不回答完整问题的理由。解释当前问题后停止，不因看到实例就强制出题、填写 `offsets`、创建 scaffold 或推进 Gate。学习者提出问题/类比时，**先回答其机制和类比的成立处/失效处**，而不是把问题当错题。每遇到尚未解释的硬件名词，回到这条依赖补上，不要求用户先学会术语才能理解定义。

**类比校验**：类比只作为进入心智模型的桥，必须说明“对应关系是什么/哪里不能继续对应”。例如将 Triton 比作“从线程转到数据对象”可以帮助理解焦点转移，但 **Triton 不因 tile 变成对象封装而是面向对象语言**；更准确是数据块中心（block-oriented / block-level）GPU 编程，底层继续有 GPU 线程执行。

**最小可复核 QA**：在写任何新技术第一课之前，检查：① 为什么学？② 硬件/旧模型怎样工作？③ 新旧抽象如何映射？④ 首次出现的名字能否由已有词解释？⑤ 逻辑表达与实际硬件是否区分？⑥ 有没有在未建立基础时强行问 API 题？只要有一项失败，不宣布该小节已学，也不靠 learner 反复投诉才修正。该规程长期适用于本仓库教学，不应只写在一次聊天承诺里。

## 机制教学是否真的讲清楚：因果链验收（2026-11-01，多轮反馈后补强）

**症结**：仅遵守“先用中文定义术语、再给表格/图片”的形式，仍可能完全没教会。P3-C02 连续出现“先介绍 CTA/Warp/SM 的定义 → 用户问为什么存在这一层 → 又引入更高级概念解释”的失效循环。用户明确要求：**有本质性的、一次性深入的体系理解，不要等用户反复指出问题才补足因果链**。

**教学必须能回答五个实质问题（按当前疑问取用，不机械逐条列给 learner）**：

1. **任务是什么？** 选定一个具体、可持续沿用的计算任务；明确数据规模、依赖关系与预期结果。如果是追问某一层，沿用同一任务，不为解释新词就换题。
2. **为什么非要引入这个对象？** 从更简单的方案开始，明确它在哪个资源、功能或效率约束上失败：例如单 CTA 只能分到一个 SM、Warp 负责发射而 CTA 负责 Shared Memory 与资源边界。问一次“**假如去掉这一层，会有什么能力缺失？**”。不能只说“便于并行/提高效率”，要说明具体机制和可复核反例。
3. **谁决定、谁拥有、谁执行？** 用自然中文说明数据→工作分块→线程/CTA→SM 分配→Warp 发射→实际执行的因果顺序；区分**算法数据量、线程数量、资源驻留数量、指令发射能力**。这些不同的量不能混作同一层级；不要用新术语来“定义”尚未懂的旧术语。
4. **什么关系是严格的，什么只是条件性的？** 严格区分术语同义（CTA = Thread Block）、结构包含（CTA 由线程构成）、调度/资源映射（CTA 分配到 SM）、数据映射（Tile 元素由线程计算）以及硬件容量。针对当前设备/执行模式**一次交代适用范围**，其内给出明确判断；高级模式的例外只在影响当前推理时说明，不在每句话里用“通常/可能”消解基本规则。事实、示例假设和编译/测量未验证的结论要分清。
5. **能用同一示例解释选择和后果吗？** 至少展示一个**对照或反事实**：例如一个大 CTA 对比多个小 CTA，CTA 内协作对比跨 CTA 合并，Resident Warps 对比每周期指令发射。对照应保留相同任务条件，指出收益与代价、何时不成立；不要只是换一个排版或画一个漂亮但没有机制信息的图。

**回答深度随用户意图改变，不强制碎片化**：
- 用户问某个 API 或一句代码：直接解释这条语义及最小上下文，不另开一整章。
- 用户问“为什么有 X 还需要 Y”“底层究竟怎么执行”：必须解释**必要性、工作流程、限制、反例**，不能答一个术语定义就结束。
- 用户要求“彻底讲清整套关系”：允许充分篇幅，沿**同一真实任务**一次走通必要层级；暂时排除无关的 Triton 语法、未来架构和下一章练习。**简洁不等于浅；完整不等于术语堆砌。**
- 用户提出自己的机制复述：优先按每句分出**正确、条件正确、实质错误**，说明错在哪里和为什么；不能以“很接近/基本正确”掩盖确定错误，也不能把本来有条件的结论硬说成绝对成立。

**发送前实质验收（在现有语言 QA 之外）**：
```text
[ ] 用户真正问的“为什么/如何发生/与旧对象什么关系”均被正面回答
[ ] 可以沿一个例子，从数据任务到硬件执行还原关键步骤，不跳层
[ ] 每个新对象都有产生它的约束、具体职责、与已有对象的关系
[ ] 数据量/线程数/资源驻留/指令发射各自单位明确，没混淆
[ ] 举出一处“没有这一层会怎样”或“改一个设计选择会怎样”的反事实
[ ] 当前设备与模式内的确定事实直接说清，例外只集中、按需说明
[ ] 用户要深入就讲全，用户问局部就不拉长；不强迫 quiz/提前进入 API
```

**失败即修复当前解释，不通过自称“讲过”“已经懂了”“可以开始下一节”绕过**。这些是回答质量要求，不是要求每轮输出上述标题、表格或检查表。

## 先说人话，再引入术语：讲解、复习和出题的硬规则（2026-10-31）

这条与根目录 `AGENTS.md` 的「强制教学表达与复习题规则」共同生效，优先于以下所有架构术语链、闭卷题数量和提示梯度。**术语精准是目标，不是解释的起点。** 学习者已经学过某章，不意味着隔几个月还记得每个模块、字段与英文缩写。

### 教学响应的最小结构

1. **普通话场景**：一句话说清“有什么东西、分别做什么、当前争议是什么”。先让读者知道现实动作，别从未解释的变量或公式起头。
2. **准确名称与位置**：如必须使用英文术语，在同一句解释中文含义/具体对象。例如“负责从候选块里选位置的那部分（Index）”“负责根据选中位置计算注意力的那部分（Main）”“前面生成这层输入的网络（此处是 x_attn 的来源，不要只说 backbone）”。不需要无休止重讲已经掌握的基础。
3. **一个可演算的例子或反例**：只解释当前疑问，并说明中间状态如何变化；没有额外解释价值就不画大图、不增加跨领域概念。
4. **按需提高精度**：读者理解发生了什么后，再接形状、梯度、变量名、源码合同。回答用户的问题是结束条件，不是自动继续追问与发新练习。

**禁止示例**：“这个是 backbone 的 ownership 和 detach 后 gradient path 的 contract。”这样的句子即使技术术语部分正确，也没有让读者知道哪些网络、谁做了什么。应说：“专门训练选位置的那项误差，不应该顺着输入返回前面的网络；所以在输入进入选位置模块前，先切断这条反向传递。代码里把这个操作叫 detach。”

### 出题前的必过门禁

- 题目的**非考查背景**先交代：每个模块负责什么，A 与 B 唯一变化是什么；不要把“需要理解实验 A/B 的语言”混进“需要推导实验 A/B 的机制”。
- 任何新字段都要定义**对象与计数单位**：`valid_count` 计有效 selected blocks，不能只写一个名字要求猜它是 token 数还是 block 数；`global_step` 代表已完成的更新次数，不能随意改称训练轮次。
- **考术语 vs 考机制分开标注**：若故意不解释 canonical、detach、索引名称，是“术语回忆”测试；不得把名称忘记当作数学或实现机制没掌握。
- 评估过程分为：无提示原始答案 → 题意澄清（若有）→ 非考查定义恢复 → 真正的机制反馈。若澄清包含正确结论，则把该题标为已受提示，重新出一道未见过的、条件充分的新题，不继续宣称原题是独立闭卷结果。
- 用户问“这句话什么意思/说人话”时**立刻停止评分和追问**，先修复解释。不要再甩出其它未解释术语，不因澄清请求推断“学习者缺少基础”。若属于题目模糊，明示出题失误。
- 复习正文不能只是行话密集压缩。即便 Main 面向有经验者，也应在章节进入点用两三句话恢复对象、动作、目标；随后再展开专业深度。Quick 可以精简，但不能缺关键计数单位与实验条件。

### QA（必须检查，不以提醒代替）

每次提交学习手稿/复习题/评估结论前，自检：

```text
[ ] 不看上一章对话，读者能够用普通话描述当前场景
[ ] 每个新名词都有具体对象、动作和中文含义，不靠黑话解释黑话
[ ] 新变量的单位、层级、前提已经明确
[ ] 题目真正评估的是目标机制，而不是猜命名
[ ] 已区分答错、遗忘术语、题目歧义与从未学过
[ ] 用户要求澄清时已暂停测试，必要时作废受污染的基线
```

这不是“永远不用专业术语”，而是**必须建立共同指代后，才允许专业化表达**。用户明确要求深入时应保持高机制密度，但语言仍然可理解。

## 通用交互闭环

```text
明确当前问题与全链路位置
-> 建立 coarse system/module model
-> 推导 data/state flow 与接口边界
-> 分解语义算法
-> 判断真实 blocker
-> learner 实现核心机制
-> 最窄证据
-> review 第一个真实 blocker
-> 修正 / 重跑
-> 回到完整系统复盘
```

不要把这个闭环机械输出成固定模板；每轮只推进当前最重要的一步。

## 课程、留档、精炼复习与自动收口

### 文档职责：两个知识层和三个关口

- **长期路线/课程索引/active TASK**：规定 Phase → Chapter → Study Unit 的知识范围、先修、实际实现目标和 Gate；不追踪逐轮问答。只有范围、顺序、合同或验收变化才修改。
- **正式讲义**：相对稳定的机制、最小代码、正确性与性能模型；只有知识错误、系统性漏项或必要的长期教学材料变化才修订。临时换图、换例子、补数值，不自动触发改 TASK。
- **留档（Archive）**：优先保证事实、上下文、来源和可追溯性，**不要求短小**。复用已有的章内 `findings.md`（决策/假设/推导）、`progress.md`（操作/实测/运行证据）、实验报告、阅读笔记、API 技术笔记；只有值得回查的真实发现才追加，不把所有闲聊复制进仓库，不为了精炼删除独特历史证据。
- **精炼复习（Review）**：一个 Chapter 内可维护一份按 Study Unit 分节的 learner notes，主要服务于**再次理解与知识提取**；不是课程讲义的浓缩副本。单元条目包含：(1) 本节核心机制和可迁移模型；(2) learner 真实卡点及纠正后的理解；(3) 必要的一小段公式/代码/数值锚点；(4) 独立掌握、实测和延迟保持的证据边界；(5) 相关 Archive/源码引用。只收录有信息增益的内容，不按 API/问答数堆条目。
- **章节总结（Chapter closure）**：在 Chapter Gate 已完成、learner 确认后，结合章内 Review 与 Archive 提炼设计选择、核心知识链、真实测试和实验、可迁移能力、未证事项与下一章接口。可复用现有 closure/handoff；不强制为每章复制一组同名模板。
- **阶段总结（Phase closure）**：以已有 `PHASE_SUMMARY_TEMPLATE` 为技术成果/证据框架；同时按 `PHASE1_LEARNING_RETROSPECTIVE` 的思路记录个人真正熟练、仍脆弱、典型学习困难和下一 Phase 的复用策略。可分两份或置于阶段材料中的清晰独立部分，不为了文件数量重复复制实验日志。
- **知识保持矩阵**：只保存长期值得迁移的少数机制、历史证据边界和后续消费者；不是另一个动态进度表或复习流水。
- **CURRENT_STATE**：唯一动态进度真源，只记当前 Chapter / Study Unit、关键 blocker 和下一阶段；不得记录逐题问答。

### 固定触发点：由助手执行，不要求 learner 提醒

1. **学习中（重要事件）**：首次发现会反复造成误解的核心机制、关键设计反转、真实实验失败或不可从代码轻易恢复的推导时，助手及时写入现有 Archive 或当场留下明确的可归档结论。一般语法提问、换图、解释重试不单独改 TASK/讲义；若当前没有可写 Archive，可以在单元收口时统一归档，并标明证据来源。
2. **Study Unit 收口（强制检查）**：在宣布 S 单元结束或正式推进下一个 S 单元之前，助手主动检查本单元 Review 是否存在、内容是否对应真实学习记录。整理重点是「学到的机制 / 个人实际误区 / 正确模型 / 下次可怎样恢复 / 证据边界」，必要时链接详细留档。未实际覆盖的内容不可补写为已掌握，未做的实验不可补写为通过。课堂中无需为记笔记频繁打断教学。
3. **Chapter 收口**：Gate 的真实运行与 learner 确认后，助手主动产出或更新简洁章节总结；引用原始证据文件，不把大量日志复制进去；确认 Review 已归档，然后才更新完成状态和下一 Chapter。
4. **Phase 收口**：助手主动汇总 Phase 技术 Summary 和 Learner Retrospective；把有未来消费者的核心机制稀疏晋升到长期知识保持矩阵。原有 Gate 保留独立证据，Phase Summary 不代替 Gate。
5. **知识再利用**：新 Chapter 触及长期 A 类机制或过去的脆弱点时，优先在真实任务中做少量无提示恢复；若失败，区分单纯记忆提取与机制未建立。有效的跨时段表现才能更新掌握度判断。

**失败/中断处理**：若 GitHub/本地文件暂不可写，明确说明「已形成总结、尚未落盘」，在下次可写时补齐；不能宣称已经同步。该机制仅在实际学习会话/本地工作被执行时生效，不代表后台自动监控任意会话。

**执行判据**：`课程表稳定 + 原始证据可追溯 + 每个已完成 S 单元有精炼复习入口 + Chapter/Phase Gate 主动触发总结 + 状态只有一处 authority`。已经冻结的 P1/P2 文档先保留、不追求机械统一目录；存在缺失时依据真实材料补总结，不倒填虚构能力证据。

## Architecture-to-Code Design Rehearsal

对于新的、非平凡的 learner-owned 核心代码，默认从粗到细经历：

```text
1. system goal
2. module architecture
3. data / state flow
4. interface boundaries
5. semantic algorithm decomposition
6. local implementation
7. integration
8. evidence
```

前四层构成默认 **design gate**。learner 未参与并确认高层设计前，不应直接给出完整 helper/function tree 或成套实现，除非 learner 明确要求跳过设计演练并直接获得答案。

### 1. System goal

先回答：

- 新增什么能力？
- 当前系统为什么还没有这个能力？
- 哪些旧语义 / contract 保持不变？
- 当前章节明确不处理什么？

这一层不讨论细 helper。

### 2. Module architecture

先把能力放回真实仓库和调用链：

- existing producer / consumer；
- parameter ownership；
- 临时 Tensor / state ownership；
- orchestration 应属于哪个 module；
- 哪些 frozen Reference 继续作为 Oracle，而不是 rewrite target。

learner 应参与这些边界判断，而不是只接收一个已经设计完的架构答案。

### 3. Data / state flow

对关键状态建立：

```text
producer
-> semantic meaning
-> shape / axes
-> autograd ownership（需要时）
-> lifetime
-> consumer
```

区分 Parameter、forward Tensor、离散 metadata、training state、diagnostic metric、checkpoint-persistent state。

不要因为一个中间量“内部已经有了”，就自动把它暴露成 public output；跨 module 边界必须有真实消费者。

### 4. Interface boundaries

在数据流清楚以后，再决定：

- pure function vs `nn.Module` method；
- public output vs internal temporary state；
- config vs runtime argument；
- metadata 传递 vs Tensor recompute；
- reusable semantic helper vs chapter-specific orchestration。

默认偏向**最小、语义清楚、未来可替换**的接口。

### 5. Semantic algorithm decomposition

确认接口后，再把算法拆成少量有语义的步骤。每一步连接：

```text
mathematical / system purpose
-> input Tensor/state
-> output Tensor/state
-> invariant
-> required operation/API
```

不要默认“一行逻辑一个 helper / 一个 function 一个文件”。边界应该由语义 ownership、复用和替换需求决定，而不是代码行数。

### 6. Local implementation

learner 尽量亲自完成中央机制。coach 按 blocker 调整帮助：

```text
概念不清      -> 回理论
Tensor 分解不清 -> shape / intermediate
API 不熟      -> 最小独立 API 示例
集成不清      -> 回 producer / consumer / ownership
机械 plumbing -> Codex 可更直接完成
```

没有明确请求时，不直接交付完整 replacement implementation。

### 7. Integration

局部正确后必须重新接回全链路，检查：

- 应保持稳定的旧 public contract；
- control path；
- state/output ownership；
- frozen Reference 关系；
- 是否误带入未来 chapter machinery。

### 8. Evidence

优先使用能隔离机制的证据，而不只看“程序跑了 / loss 降了”：

- hand-computable fixture；
- property / boundary test；
- independent Oracle / differential test；
- autograd / gradient probe；
- controlled fault injection；
- controlled comparison；
- upstream regression。

始终说明证据**能证明什么、不能证明什么**。

#### 原始运行输出与学习整理

真实实验默认遵守“两层证据”合同：

```text
实际命令 / 环境 / stdout / stderr / exit code
-> 不覆盖的 raw run 目录
-> 可选的表格、图、解释与复习材料
```

- **先保存事实，再做解释**：每次真实 benchmark、profiler、训练或诊断运行，都应把实际命令、关键环境、原样 stdout/stderr 和最终 exit code 保存到带唯一 run id 的目录；不能只在终端展示后丢失，也不能只留下人工抄写的几个数字。
- **raw 与 derived 分层**：raw log 是“工具实际说了什么”，默认不改写、不覆盖；表格、统计、图和教学解释是 derived view，必须能指回具体 raw run，不能替代原始输出。
- **失败也留档**：编译失败、权限错误、空采集和中途退出同样保存原始 stderr 与 exit code；不得只保留成功结果。
- **可复现入口**：实验应提供一条 learner 可直接运行的命令，并说明每个输出文件是什么、先看哪一行、字段单位是什么。复杂命令可由薄 wrapper 固化，但 wrapper 不隐藏真实命令；应把展开后的命令一并保存。
- **保存范围有层级**：本地逐次 raw runs 可放在 Git 忽略的 `runs/<experiment>/<run_id>/`；值得长期引用的结论再整理到 tracked `evidence/` 或章内 Archive，并记录 raw run id。若 raw runs 尚未远程备份，必须明确该边界。
- **教学顺序**：learner 先看到或亲手检查原始输出中的关键行，再按需查看整理表格和机制解释。不要一开始只给结论图，导致 learner 无法把结论映射回 profiler 字段。

## Semantic freeze 与 implementation freeze

```text
semantic freeze != permanent implementation freeze
```

透明 correctness Reference 可以有 Python loops、重复计算、显式 materialization 或其他不漂亮的 execution structure，只要这些结构让数学语义容易审计。

后续性能阶段通常应该：

```text
保留 transparent Reference 作为 correctness Oracle
-> 另建 mature execution path
-> 用 parity evidence 证明等价
```

不要为了“更像 production”提前重写一个已冻结、可信的 Oracle。

## Mathematics -> Tensor -> Code

数学结构明显的任务使用局部 correspondence：

```text
一个数学步骤
-> 当前 Tensor / shape
-> 目标 Tensor
-> operation / API
-> learner 实现
-> 窄验证
```

适用于 manual backward、Index score、KL/reduction、gradient ownership 等。它是局部实现方法，不应把整章碎成大量微型练习；完整模块和消费者应始终可见。

## 判断真实 blocker

不要把“代码没写出来”一律解释为“不懂算法”。优先区分：

1. conceptual / mathematical；
2. math -> Tensor mapping；
3. PyTorch/API expression；
4. module boundary / repository integration；
5. new engineering/tool domain。

帮助梯度可以从：

```text
方向提示
-> shape / invariant
-> 最小独立 API/Tensor example
-> pseudocode / local scaffold
-> 完整答案（learner 明确要求）
```

不要原样重复一个无效提示。

## 新 API 与新领域

新 API 不等于新领域。

如果只是不会某个 PyTorch 表达，给最小 API 示例即可，不重新讲算法。

如果进入新的工程领域，先建立短 ramp：

```text
它解决什么问题
-> 最小心智模型
-> 最小工作例子
-> 放回 MSA
```

Profiler、checkpoint/resume、optimizer state、RNG/data cursor、未来 kernel/scheduler 都可能属于这种情况。

## Test visibility

Acceptance tests 是合同和证据，不是默认答案纸。

首次实现默认：

```text
chapter contract / agreed design
-> learner implementation
-> narrow test
-> observed failure
-> 只读取与真实 failure 相关的 assertion（需要时）
```

不得把独立 test Oracle 转录到 learner source 来“过测试”。

## Review 顺序

review 时先建立 compact problem map，例如：

```text
semantic
-> contract
-> shape / API
-> gradient / state
-> integration
-> readability
-> efficiency awareness
-> production mapping
```

除非 learner 请求全面审计，否则一次只展开第一个 fix-now blocker；可以额外指出一个 next refinement 和一个真正相关的 deferred concern。

## Maturity awareness

需要时明确区分：

- **Core concept**：本阶段必须理解；
- **Core implementation**：本阶段必须实现/验证；
- **Understand-only**：重要但不实现；
- **Transfer/enrichment**：Gate 后可扩展；
- **Deferred production concern**：明确延后。

不要让 optional maturity work 变成核心学习的 accidental blocker。

Reference 阶段首先追求语义透明和 correctness；performance 阶段再追求 execution maturity。

## Hint ladder

| Level | 可透露内容 |
|---|---|
| H0 | 重述 contract 与真实 observation |
| H1 | 指出 missing invariant / decomposition |
| H2 | shape / axis + tiny worked case |
| H3 | 最小独立 API 示例 |
| H4 | pseudocode / scaffold / local patch structure |
| H5 | complete implementation |

梯度是自适应的，不需要仪式化逐级走。learner 已理解算法但不会 API 时，可以直接 H3；H5 默认需要明确请求。

## learner 亲自运行与原始输出优先：实验教学硬规则（2026-11-01，本章明确纠偏）

**真实反馈**：在 P3-C02 的 partial_sum 编译教学中，错误交接曾要求 Codex 自动写脚本、自动运行、自动看 TTGIR/PTX、输出概括报告，learner 再把概括报告带回网页。learner 明确否定：**必须由 learner 自己运行，直接看到真实数据和原始输出，先亲自分析，再以真实反馈修正理解**。摘要只用于辅助理解，不能取代原始输出。此原则适用于之后的 GPU、训练、benchmark、profiler、IR/PTX、测试等学习实验。

**实验 owner 与顺序（除非 learner 针对本轮明确改变授权）**：

1. **网页 GPT 与 learner 明确本轮机制问题和预测**；为真实实验定义最少输入、对照和应该观察哪些现象，不把预测当实测。
2. **Codex 负责讲解操作路径、检查已有工程结构、准备 learner 能看懂的最小脚手架/运行命令**；如果 learner 说自己要运行，则**到此停止**：不代替 learner 执行 GPU 脚本、benchmark、测试、IR 提取或日志筛选。可以教 learner 写必要的核心几行，而不是一口气替 learner 实现本章全部核心代码。
3. **learner 亲手在本地终端执行命令**，亲眼查看 Tensor 输入、输出、assert/reference、stderr/stdout，以及 TTGIR/PTX 等需要验证的**真实完整输出**。脚本可同时保留 raw 文件；命令必须让 learner 明白自己执行了什么，不能自动吞掉输出。长 IR 可以分页查看并按 learner 的观察需求定位，**但完整原始文件必须可见、未删改、可回查**。
4. **learner 先说实际看到什么、与预测哪里相同/不同、自己暂时怎样解释**。Codex 可以回答不懂的报错、帮助定位具体源行，但**不得以自动诊断结论或摘要报告抢先代替 learner 的观察与分析**。
5. **网页 GPT 对照 learner 带来的实际原文/文件与其解释逐条反馈**，明确观察事实、数学/硬件机制推断、尚待验证之处，再共同设计下一次最小实验。结果可以整理归档，但不能取代 learner 的 raw-first 学习过程。

**交接 / 提示词禁令**：当 learner 明确要自己动手时，严禁写“Codex 自己跑完”“先把 TTGIR/PTX 抓完再回”“只需拿总结报告”“不必看完整输出”之类的安排。不得在未运行时宣称 PASS，不得擅自替 learner 自动选择下一个实验。需等待 learner 的真实观察再进入机制解释或调整实验。

**验证标准**：learner 可以指出自己执行了哪条命令、原始输入和输出在哪里、原始编译/分析产物在哪里、证据支持什么与不支持什么；仅有 Codex 自动生成的 PASS 摘要**不算完成此教学阶段**。

## Webpage / Local Codex 分工

默认：

```text
Webpage GPT:
  theory / mathematical semantics / cross-chapter reasoning

Local Codex:
  repository architecture / interface / Tensor-to-code /
  implementation / tests / debugger observation / integration
```

网页端理论已经收口时，本地 Codex 应把它当 input contract，不重新从头讲；若本地实现暴露真正的概念缺口，再返回理论层解决。

## 跨 Phase 长期保持：滚动提取、自然复用、阶段抽检

与前文的 learner-first / evidence / hint ladder 共用一个教学流程，不新建 Review Phase、调度器或第二个进度真源。知识优先级、历史证据和 P3–P5 复用入口在 [KNOWLEDGE_RETENTION_MATRIX](KNOWLEDGE_RETENTION_MATRIX.md)；该矩阵不改变 CURRENT_STATE，也不把 P1/P2 已冻结的 gate 重开。

**有效提取的判定**：在显示答案、代码、笔记或 AI 机制解释**之前**，learner 独立解释/推导/预测/设计；之后以 hand case、Reference、实验或反馈纠错。重复阅读、观看解释和直接运行已知通过的测试**不能单独算作成功提取**。亲手完成含有新约束的实现、并能解释结果，可以同时满足新章节验收与旧知识迁移；不需要重复考试。

最小执行规则（时间只是起点，按实际负担调整）：

1. **新章节首次调用旧机制前：5–10 分钟 cold start。** 从矩阵选 1–2 项直接服务当前任务的旧知识；先让 learner 无提示恢复关键约束/因果/shape/写回，再对照正确机制。若该知识近期已在真实任务中独立使用，直接复用，不必额外出题；这一步绝不成为为了复习而绕开的长课程。
2. **学习活跃的每周一次：最多约 20 分钟滚动抽检。** 优先 1 项曾失败或易混淆、1 项较久未被无提示调用的 A 类知识；有余量再选近期新学的 1 项。跨 Phase 选题，不按照 P1、P2、P3 逐章重学。无学习会话时不伪称自动完成，也不要求后台定时提醒。
3. **每个 Phase gate：约 45–60 分钟混合迁移抽检。** 同时包含当前 Phase、新旧知识和一个陌生变形问题；优先测试能力间的连接而不是让所有旧章再考一次。P3/P4/P5 均执行同一原则，历史题目数量不随阶段线性增长。
4. **只分三种复习结果**：绿＝无提示正确，后续间隔拉长；黄＝有遗忘但经最小提示恢复，纳入下次周抽检；红＝有提示仍无法解释/迁移，定位具体的数学、Tensor、ownership、硬件或研究方法缺口，安排一次针对性补学。首次尚未测的项保持“未知”，不能根据代码已通过直接设绿。
5. **延迟检查必须真实发生**：同一天再看一次只能作为巩固；真正有价值的长期证据来自隔天、跨周或后续 Phase 独立调用。对反复通过的 A 类项，逐渐拉大自然复用/抽检间隔；对长期闲置的 A 类项，保留周期性抽检。无需维护固定 1/3/7/30 天任务队列。
6. **记录最小化**：只在现有章节 progress（若存在）记录有信息增益的结论，一行写清“日期 / 知识 ID / 绿黄红 / 第一缺口 / 下次消费者”；正常 chapter handoff/Phase Summary 汇总稳固能力与未解决缺口。不为周复习新建 planning 文件，不把逐次复习流水塞进知识矩阵或 CURRENT_STATE。

**已有进度优先**：如果 learner 已在其他对话、线下或本地 Codex 中开始本章，先恢复其真实当前 checkpoint；复习在下一自然消费者或复盘节点接入，**不得为补做 cold start 而退回章节开头**。对话已练过的新知识不自动等于跨周保持成功，且不应立即重复相同题目。若 GitHub 状态未同步，先记录“会话学习进度”和“仓库状态”的差别，不私自把 CURRENT_STATE 改为 active，也不以旧版 task 取代较新的已确认课程。

**出题顺序**：从全链路实际消费者开始，优先一个可手推或可预测的变形；不公布标准答案、完整 scaffold 或 acceptance assertion。learner 先尝试；确认失败点后按照前文 Hint ladder 提供所需最小支持并给纠错反馈。小 API 忘记时可直接给最小 API 例子，不把它上升为整章概念失败。必须让 learner 分清“单纯提取困难”与“从未构造好原理/新的迁移难点”。

**与 gate 的边界**：复习结果用于教学干预，不自动改写已通过的 P1/P2 Gate，也不让一项旧知识的黄色结果阻塞 P3 激活或章节关闭；但如果暴露当前代码 correctness、梯度/state 或实验解释的真实 blocker，仍按本协议先修正。不能因为复习绿灯就宣称 production 性能或深模型结论成立。

---

## Progress / Gate

只有真实 evidence 满足 chapter gate，且 learner 明确确认后，才更新完成状态或激活下一章。不要因为测试“看起来差不多”自动推进。

章节关闭前，learner 至少应能解释：

- 关键数据流和 shape；
- 核心 invariant；
- 主要设计取舍；
- evidence 证明和未证明的边界；
- 当前 Reference 与未来 mature implementation 的关系。
