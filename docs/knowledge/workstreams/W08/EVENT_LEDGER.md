# W08 · EVENT_LEDGER：按时间恢复的细粒度学习事件（第 2 轮）

> 提取日：2026-10-31。**52 条独立候选事件，不等于 52 条已经完整读取的 GPT 对话消息。** 这是历史对话检索与当前项目可见原始用户消息的结构化索引；不能用本表宣称扫描了所有聊天或归档。前 18 条粗粒度主张在 [CLAIMS](CLAIMS.md)，本表补“时间、主动行为、证据边界”。

## 取证方法和证据等级

- **D**：本项目历史上下文中可见的 user message 片段（可确认用户确实表达过）；不是完整聊天全文、无永久 message ID。
- **H**：历史对话检索返回的 *U@date* 用户事件概述，有日期和行为，有时包含短语，但未取得完整 message/thread；**不能逐字引用**。这是比二次课程总结更接近用户行为的线索，但不是 full transcript。
- **R**：仓库复盘或学习 notes 的二次证据；以下表格**不靠 R 冒充用户原始消息**。
- **D+H**：两种来源共同支持该事件的有限行为。**归档属性一律 `UNKNOWN`**：历史检索不能区分该聊天现在是否已归档。
- 本表不是能力分数，也没有推断“理解/遗忘率”。历史知识牢固度仅可由新的延迟无提示实际表现确认。

## 逐事件账本

| ID | 日期 | 阶段 | 观察到的用户动作（简述，非逐字转录） | 来源 | 认知/工程焦点 | 不能外推为 |
|---|---|---|---|---|---|---|
| E001 | 2026-07-26 | P1 | 加入其他项目对话后要求检查；检索未返回会话 ID | H | 项目设置/对话集合 | 仅用户曾提出此请求，不能据此枚举全部对话 |
| E002 | 2026-07-28 | P1 GQA | 用 Hq=8、Hkv=2 回答 Q6→KV1、KV0 对应 Q0–3 | H | head→group 映射 | 单题当场回答，不等于长期 GQA backward 熟练 |
| E003 | 2026-07-28 | P1 GQA | 用 Hq=12、Hkv=3 回答每 KV head 对应 4 个 Q heads | H | group ratio | 当场一次回答 |
| E004 | 2026-07-28 | P1 GQA | 解释共享 dV 要聚合来自多个 Q heads 的贡献 | H | 共享梯度 ownership | 只见检索摘要，缺完整推导 |
| E005 | 2026-07-28 | P1 教学 | 指出初级复杂度/陷阱检查太简单，希望进入实际实现调试 | H | 难度校准 | 教学偏好，不等于全局 FLOPs 已内化 |
| E006 | 2026-07-28 | P1 教学 | 对正在做的章节目标产生困惑，要求解释其在全链路的位置 | H | goal→chapter 对齐 | 只见检索概述 |
| E007 | 2026-07-28 | P1 编码 | 要求建立 VSCode 可观察的练习与调试框架 | H | 观测工具链 | 不是已通过调试测试 |
| E008 | 2026-07-29 | P1 ownership | 明确由自己编写核心实现、AI 只引导/审查 | H | learner-first | 权限与学习策略，非结果证据 |
| E009 | 2026-07-30 | P1 C01 | 要求检查已写的 naive block→token→causal mask 后再进行优化 | H | baseline→optimization | 不能从代码存在推出由谁独立完成每行 |
| E010 | 2026-07-30 | P1 C01 | 质疑此前把 learn/p1-c01-c02 分支判成不存在的检索结果 | H | 证据核查 | 反映验证习惯；不是技术误解 |
| E011 | 2026-07-30 | P1 Tensor | 要求每行代码能实测，任务配套调试入口和环境 | H | math→code 可观测性 | 不能把请求当运行结果 |
| E012 | 2026-07-30 | P1 工作流 | 明确网页学理论、Codex 做代码/测试、模块结束回网页 | H | 教学分工 | 流程设计已确认 |
| E013 | 2026-07-30 | P1 工作流 | Codex 只展开首个阻塞、当前 checkpoint 小步 patch、默认不看 acceptance assertion | H | first-blocker review | 防止 AI 代写 |
| E014 | 2026-07-31 | P1 C02/C03 | 完成 C01 后要求继续 GQA、support mask、-inf 与 key-axis softmax 的计算练习 | H | 语义迁移 | 无原始逐题回答 |
| E015 | 2026-08-01 | P1 C02 | 要求将已讲解的 C02 实现转交本地 Codex | H | web→local handoff | 不等于代码已成功 |
| E016 | 2026-08-01 | P1 C02 debug | 报告 Run/Debug 错误并要求清理冗余 debug，纠正误标为 C03 的章节 | H | 工具链障碍 | 特定 IDE 错误不能冒充核心算法错误 |
| E017 | 2026-08-02 | P1 C04 | 提出 fixed selection 数学依旧依赖 block_ids 的困惑 | H | 离散选择 vs 固定支持求导 | 相关解答由助手提供，不等于用户独立证明 |
| E018 | 2026-08-02 | P1 C04 | 回答 GQA 梯度路径数时把四条误答为两条 | H | shared KV 多路径聚合 | 检索明确提到纠正，但没有完整题设 |
| E019 | 2026-08-02 | P1 C04 | 误以为 duplicate metadata 自动报错；被指出可能静默 scatter-add | H | 重复 ID 与数值累加 | 需要实际 validator / adversarial case 才能检验迁移 |
| E020 | 2026-08-02 | P1 C04 | 只授权准备任务卡、空接口、测试和脚手架，不允许 AI 实现 backward 核心 | H | 算法 ownership | scaffold 已准备≠ learner 代码完成 |
| E021 | 2026-08-26 | P1 复学 | 中断后返回 P1 C04-A2，要求先恢复函数设计/理论而不是只看测试 | H | 长期保持/恢复 | 未量化遗忘率 |
| E022 | 2026-08-26 | P1 C04 | 明确 backward 应按 replay→dP/dV→dS→dQ/dK→scatter-add 推进 | H | 整体 backward 图 | 检索给出设计路径，未确认独立全部写出 |
| E023 | 2026-08-26 | P1 Profiler | 要求重点增量解释 Profiler 新增参数和语法，而非旧主体逐行复述 | D | 增量教学 | 原文片段见项目历史上下文 |
| E024 | 2026-08-28 | P1 C04 | 同意注释级整理，强调保留语义和 shape 的学习笔记 | H | 代码注释作为检索 | 不能把注释等同主动回忆测试 |
| E025 | 2026-08-28 | P1 backend | 询问 dense_sdpa.py 来源与其在课程中的地位 | H | 成熟 backend / learner Reference 边界 | 需要避免后端归属错判 |
| E026 | 2026-08-29 | P1 C05 | 亲自限定三 backend 的 profiling：固定 case、warmup/构造/检查置于捕获外 | H | 测量边界 | 能提出配置要求，不等于完全熟练全部 API |
| E027 | 2026-08-29 | P1 C05 | 要求 CPU/CUDA 分表、self-time 排序、记录 input shapes | H | Profiling evidence format | 具体 trace 是否成功另查 runs/log |
| E028 | 2026-08-30 | P1 复盘 | 强调 Backward 最大挑战是 Math→Tensor→Code，Profiler 是新知识领域 | H | blame classifier | 本人历史反馈，非永久能力标签 |
| E029 | 2026-08-30 | P1 复盘 | 主动重写代码注释以连接语义、shape 和新 API | H | 学习恢复策略 | 需要看具体 diff 才能判定注释归属 |
| E030 | 2026-08-30 | P1 课程 | 要求先 Why/最小例子，再 shape/公式/代码；一次一个主要认知跃迁 | H | coach pacing | 教学偏好，不是学习成绩 |
| E031 | 2026-09-02 | P1 backward | 历史检索称 dV 转置手推曾漏写，随后纠正 | H | 矩阵方向/梯度推导 | 未取得原始手写证明和题设，单独待核 |
| E032 | 2026-09-02/04 | P1 IO | 不愿重复 FLOPs，转而追问保存/重算与 Data Movement | H | cost model 深化 | 属于历史检索概述 |
| E033 | 2026-09-05 | P2 C01 | 只授权准备 C01 task / acceptance / debug，先不创建 learner 实现 | H | scaffold-only | 不能误作 C01 完成 |
| E034 | 2026-09-06 | P2 C01 | C01 做完后主动要求审查 Git commit，再设计 C02 | H | 阶段迁移与 Git evidence | Gate 数值属仓库记录 |
| E035 | 2026-09-06 | P2 C02 | 询问 torch.topk 可否用，表示希望先提出自己的 selection flow | H | API 与算法 ownership | 尚未直接取得草案全文 |
| E036 | 2026-09-03/06 | P2 C02 | 先质疑 -inf 是否应更早丢弃，随后主动形成 +inf local→选值/索引→invalid→sentinel→-1 | D+H | canonical selection | 有用户原文片段；不等于跨周保持 |
| E037 | 2026-09-03 | P2 C02 | 指出重复式 defensive validation 是 AI 自己写规则、测试和代码 | D | Reference validation budget | 设计约束，不否认外部接口校验的重要性 |
| E038 | 2026-09-07 | P2 C03 | 纠正当前是 P2-C03 而非 P3-C03，要求先看完整 forward 目标 | H | 课程 context 防错 | 项目切面问题 |
| E039 | 2026-09-07 | P2 C03 | 明确要缝合 C01/C02/Main，拒绝重读自己写过的 gather 主体 | D | whole-path integration | 高价值直接用户纠正 |
| E040 | 2026-09-07 | P2 C03 | 质疑透明 Reference 循环和繁复校验是否应带入正式实现 | D | Reference/production boundary | 不能推断真实 kernel 已实现 |
| E041 | 2026-09-07 | P2 C03 | 连续询问 class vs standalone module、文件拆分与独立优化、block_ids/aux 作用 | D | Parameter/metadata/consumer | 多次主动追问，不等于未掌握 softmax |
| E042 | 2026-09-13/16 | P2 C04/05 | 项目历史消息能看到续学以及部分“较好理解”评价 | D | 可见会话稀疏 | 不能由短句判断 KL 梯度掌握 |
| E043 | 2026-09-16 | P2 C05 | 要求 Codex 只做 mode/schedule 接口与测试，A/B/C/D 分阶段，不能直接包办实现 | H | FULL/SPARSE ownership | 训练语义有历史说明，但无原问答链 |
| E044 | 2026-10-08 | P2 C06 | 再次强调用户主导研究设计与核心实现，助手只做引导/审查 | H | learner ownership | 属于流程决策 |
| E045 | 2026-10-09 | P2 C06 | 建议以真实小语料 Dense baseline→单层/多层 MSA 为主线，合成任务降为诊断 | H | 实验问题重定义 | 不能把实验路线当实际已跑 |
| E046 | 2026-10-09 | P2 C06 | 指出 block 需要足够小形成路由竞争但不牺牲有效上下文 | H | 实验敏感度/公平性 | 参数选择仍需真实实验 |
| E047 | 2026-10-29 | P2→P3 | P2 收尾时要求复核并行计算学习内容是否进入新版 P3 | H | 跨课程 integration | 用户明确把硬件基础作为下一步 |
| E048 | 2026-10-29 | P3 S01 | 参与 W=20、Span=10、4 workers 理论下界10、实际12 的算例与并行粒度讨论 | H | Work/Span 与实测分离 | 有时间戳摘要但缺完整逐轮作答 |
| E049 | 2026-10-30 | P3 S07 | 主动询问 occupancy 是 block 还是 warp 的量，继续讨论资源约束/spilling | H | SM occupancy ownership | 反映当时提问，不等于始终不懂 |
| E050 | 2026-10-30 | P3 S08 | 推理无同步时第二轮读取时序不确定，并质疑 Reduction 树的效率 | H | barrier / reduction costs | 仅当场理解 |
| E051 | 2026-10-30 | P3 S08 | 把 shuffle 理解成 warp lane 寄存器交换，并追问是否按存储层级做 reduction | H | 线程协作层级 vs 存储层级 | 助手解释归约逻辑，不等于本人完成 CUDA kernel |
| E052 | 2026-10-30 | W02 验收 | 认为 W02 知识整理大体可用，C01–03 主要是编码转化工作 | D | 用户校准学习档案 | 不代表闭卷复现 |

**事件总数 52，按来源标签：H=44、D=7、D+H=1。** 这些事件覆盖用户动作，但覆盖的对话线程数未知；不能用条目数衡量历史覆盖率。

## 从事件链而不是孤立标签得到的观察

1. **GQA/数学→张量→代码**：7 月 28 日能答 head/group/共享 dV，7 月 30 日需要逐行 Tensor debug，8 月 2 日在梯度路径数、duplicate/scatter 上存在真实错误，8 月 30 日本人又总结 backward 在 Math→Tensor→Code 边界更难。*推论*：优先用带维度/所有权的小反例验证迁移，不必重新讲 GQA 初级公式。
2. **模块局部正确→整体 ownership**：7 月持续强调自己写 Reference；9 月 C03 明确希望设计整条 forward 而不是复述 helper、关心 class/module 与 `block_ids` 消费者。*推论*：进入 Kernel/Runtime 时要先给数据流、状态/Parameter/metadata 归属图，再拆 API。
3. **复杂度→GPU 运行证据**：8 月反复明确 CUDA Event/Profiler 应分工；10 月 P3 再从 Work/Span、occupancy、barrier 进入硬件成本模型。*推论*：这是跨期概念迁移机会，但没做延迟测试，不能标为已固化。
4. **自发纠正教学路径**：至少 7 月 28 日、8 月 26 日、9 月 3 日、9 月 7 日，用户主动拒绝过低难度、重复既有代码、过度 validation、先分函数后解释目标。*推论*：教学代理应识别是 API / Tensor / 架构 / GPU 新域的哪一种 blocker，再决定讲解层级。
5. **研究策略与工程实验**：10 月 9 日把 C06 转向真实语料、dense baseline 与受控替换，构成从“纯算子”向“可证因果对照”的思维迁移；但是 C06/C07 详细科研辩论的逐轮原始聊天仍未找到。

## 仍需补的两种完全不同缺口

- **GPT 对话全量/归档**：目前的检索不提供 `conversation_id`、归档状态、逐轮 message，故会话覆盖、完整纠错序列和“AI 提示前/后”的分界尚不可逐条验证。需要 GPT 聊天导出/可审阅的原始对话载体；**Codex 无法代替**。
- **本地 Codex 会话和代码**：查找 7/30–8/30 的 support/backward/profiler 原始 patch、test stdout；9/5–9/16 的 Index/Selection/Module/KL/切换的 learner-owned 编辑及工具交流；10 月 C06/07 的实验日志。这些能验证工程行为但不能还原网页聊天原话。具体 [补充任务](GAP_AND_CODEX_HANDOFF.md)。

## 数据伦理/保留约束

仅保存本项目技术学习活动的简短行为摘要；不写入私人对话、密钥、用户帐号信息、原始完整 transcript。上述行中的 H 是检索摘要，不是逐字引用；不得在 W90 整合时升格成 D。
