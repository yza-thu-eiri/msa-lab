# MSA 历史知识资产审计 · 最终收敛核验与实施审批单

2026-11-20。依据 Gemini《MSA-Lab 最终收敛核验意见：对 GPT 9a292f3 收敛案的独立代码与文本复核》7 页，附件 SHA256 `f40447c9f5f8fb5c8f0b8259888cbe6213b6c4be0f1b066b04d2d7df8e2e0cd5`；直接提取正文并核读第5、6页表格。正式 ref [30a03c751590f88d86da14ac001e875ecd20dbfd](https://github.com/yza-thu-eiri/msa-lab/tree/30a03c751590f88d86da14ac001e875ecd20dbfd)，旧审计 HEAD [9a292f3](https://github.com/yza-thu-eiri/msa-lab/commit/9a292f33db7691728f1d1dda75b7c7060be722cb)。本稿覆盖此前候选冲突，以最新确认的 Delta 为准，保留历史报告，不恢复旧 STATE 零 diff 或重复教学规则。待 learner 批准 Wave0/1；Wave2 删除另行授权。

## 1. 最终裁定

第三轮独立复审后，无路线级分歧。Gemini 的两处新增代码消费者确实存在，三处协议微调与 P5 去重有价值，全部纳入实施候选，但不将可能修复路径的副作用当成当前已发生故障，也不把 dataclass 字段默认值当成语义兼容的充分条件。以下是最终差异，不重开 R7/R8 或新的全仓考古。

| 报告定位 | 裁定 | 处理 |
|---|---|---|
| §2.1-1 forward 前置诊断 | 采纳并细化 | 预算/事件/诊断快照与成功更新对齐；允许必要重算 |
| §2.1-2 checkpoint schema | 采纳并收紧迁移语义 | 两个读取入口、旧 FP16 轨迹不可假设可重建 |
| §2.1-3 退出护栏 | 采纳 | 有界连续失败/attempt budget 与清晰 failure/stop 状态 |
| §2.2-1 已知机制深化 | 完全采纳 | 互动内核首句恢复旧限制→新增控制手段/反例 |
| §2.2-2 孤立 blocker 小节 | 采纳 | 真 checkout grep 及修链后删 L284–287 |
| §2.2-3 L226 术语 | 完全采纳 | 网页主力导师/Codex |
| §2.3 P5-C01 去重 | 完全采纳 | GPU 完整前后向在 C02/C03/P5 Gate，C01不重复 |

报告 §1 对 A1/A2/A4/B1/B2 的认同与此前实际证据一致，继续采用 9a292f3：删除过期端口、STATE 正文定点折叠保 YAML 与风险；P5 必修原件指针在总纲；W08 十个文件同 blob、旧8 commits非祖先，链接统一至 371e5ff（保留可达 ref）；默认预测、约两次止损、跳过不授权完整解、自然透明回访、课堂去法务化与可选第二导师。原 D1–D7 的其余已接受共识不撤回。

## 2. D3 的静态源码复核（未来使用 FP16 前的一个真实工程问题，不新增当前课）

核验固定 blob：engine.py b7d423384f33480faae17578baff97d38896f906；checkpoint.py da84ec2b69445fa88bad91e8e9a572aae8ee778f；state.py 2ff646156c69bb821dbf0c5066ef23aeffba95ff；mode.py b0e4012eb142c768c11cb93aa453081c877841ab；P2 C05 findings bac9f88b6ddcffeda0f1c6240cee7bd0cf66d16a。以下行号均针对 30a03c7。

### 2.1 前置诊断不是简单的 post-step 事件

已核 engine.py L321–332 在 forward 前计算 `compute_routing_kl && (global_step + 1) % log_every == 0`，L472–480 从本次 output.aux 抽取诊断。进一步实读 model/msa_attention.py L196–243：除 routing_kl_gqa 外，diagnostic flag 额外调用 routing_distribution_stats_gqa；reference/routing_diagnostics.py L98–146 用 Main/Index einsum、masked logits、softmax、entropy/top1 及有效行分母统计。重复进入确实有额外工作，并非只是多一个 flag；本轮未测开销数值。

将原先已指出的 post-step 问题和本轮新增 pre-forward 耦合分开：

| 假设 log/eval/ckpt interval 均为 10，KL启用 | naive 只门控 global_step++ 的结果 | 正确语义 |
|---|---|---|
| s=9，overflow skip | 前置诊断为真，s仍9；下一尝试可能再次诊断 | 不能把失败尝试的诊断冒充成功 step10；若需求是成功更新所用 batch 的 pre-update 指标，需要重算或重新组织，不能仅为去重缓存失败批次 |
| s=9，随后成功 | 前置诊断为真，s到10 | 记录对应成功 attempt 的指标和明确 state timing |
| s=10，下一尝试 skip | s仍10，三个 post-step 取模为0，再次触发 | 成功更新周期型事件仅在该次真正推进时触发；attempt/failure 事件另计 |
| s=0，首次 skip | 0%10=0，同样会误触发 | 不把零步失败当第一成功更新；若需初始 eval，应是显式初始事件 |

这不是实跑，而是按现有条件式手推。当前有缺陷版本在 skip 上仍递增 s，因此“同一步号重复”主要是**朴素修复后引入的副作用**，不是已有 skip 轨迹已观测到的表现。Gemini 的反例成立，但“重复诊断一定是 Bug”不成立：在成功步号策略下，下一次训练尝试的参数、数据或随机状态可不同，必要的 pre-update 诊断重算才保持对应关系。若改成 post-update eval 诊断则需显式标不同时间切面，不用它替代历史 train-batch pre-update 指标。

现 metrics.py L28–30 确实 append JSONL，不校验 step 唯一性；L100+ TensorBoard 以 metric.global_step 为横轴；engine.py L481、535、555 确实分别消费该步号，checkpoint.py L37 直接 torch.save(p)。故成功更新事件不能因 skip 在同一个逻辑 step 隐式重复；同名 periodic ckpt 不应被无声明的失败尝试覆盖。唯一性应按 run/segment/event 定义，不要求整个跨 resume/回访数据库全局一个 step 只出现一次（不同 run 可有合法同号，attempt 记录也可同 successful step）。现有 eval/log cadence 若不同，eval extras 只有实际 log 时才写出；不在本轮改既有口径，但未来修复应确保声明的 eval event 不被悄然丢弃或重标。

推荐未来仍保 `global_step=completed optimizer steps`（P2 C05 findings L21），按成功更新推进 scheduler、scheduled mode、成功更新目标步数和周期事件；真实数据/processed tokens/attempt clock 单独定义。明确 skip reason、实际 attempt 与成功 step 的关系；诊断输入、状态快照与 metric 归属一致，必要重算如实计成本。若另用 attempt cadence 记录失败/系统吞吐，采用明确不同 event/键/跳过标记，不把它画成同一条已更新参数轨迹。在 C06 或首次实际启用 CUDA FP16 时再定实现细节与最小实验；不指定现在用哪个 PyTorch private API，不改现有源码。

### 2.2 schema=2 不是单一版本号问题

实际 state.py L8–19 四字段：global_step/tokens_seen/phase/extras，to_dict=asdict，from_dict=cls(**data)。checkpoint.py：
- save L26–37 写 schema_version=2、model/optimizer/scheduler/scaler/config/trainer_state/RNG/data-generator。
- load L50–61 硬校验版本，再校 config、载入各状态，恢复 RNG；engine.py L210–225 再反序列化 TrainerState、恢复 data cursor。
- **额外真实消费者** initialize_model_from_checkpoint L64–79 也硬校验 schema_version=2，但它只读 model/config，意图是初始化而非 exact resume。更改 schema 不可只改 load_checkpoint，导致旧模型权重初始化路径被意外拒绝。
- config.py L224–260 assert_resume_compatible 明列 dtype、warmup/main-mode policy、fixed pool 等 trajectory semantic 字段；steps/log/checkpoint cadence 为 operational。若改变推进/重试 policy 或状态 authority，考虑其 resume 兼容性，而非静默改语义。

Gemini 指出的 TypeError 要按方向分别处理：新代码读旧 dict 时新增必填字段且无默认值会失败；新代码采用有默认值字段可以解决结构加载；旧代码读新顶层未知字段仍会 TypeError（即便新字段自身有默认值）。schema bump 的旧 loader 会显式 ValueError；放 extras 避免这类结构错误，但并不保证旧 loader 理解新增时钟并正确执行。**向后读取能力不等于双向兼容，也不等于轨迹兼容。**

特别是历史 schema2 CUDA FP16：旧 global_step 在每次尝试都增，不是可靠的 successful-update 计数；tokens_seen 按 batch_size*seq_len 递增，反映已处理的尝试 tokens；scaler state 本身不能保证完整还原所有过去 skip 次数。从旧 state 默认 attempt/skipped=0、或简单将旧 global_step 重命名为 successful step，都可能虚构历史。明确可判无 AMP skip 的 legacy 路径可迁移（例如原 scaler 禁用且每次正常到 optimizer.step；attempt=global_step，skips=0），对无法证明 skip-free 的旧 FP16 checkpoint 应显式拒绝 exact resume 或限定/重新初始化模型权重，而非悄悄宣称兼容。若有足够真实独立状态能确切恢复，再定义可验证迁移。当前不仅读版本数字后宣布迁移成功。

选择带默认值字段、extras 或 schema bump 由未来 learner 在实际 consumer 中决定。成功修复应覆盖：
1. 旧非AMP checkpoint 的读入及继续训练合同；新 FP16 checkpoint 跨失败/成功边界保存/恢复 scaler、optimizer、scheduler、成功与尝试状态、下一批/RNG，并与未中断路径对照。
2. 独立的 weights-only 初始化在支持的旧/新 schema 下保持重新开始 optimizer/step/RNG 的原语义；不混作 resume。
3. 对不兼容旧 FP16、未知 schema、错误 config 给明确失败，不虚构状态。若承诺诊断轨迹也 exact，engine 当前独立 eval_generator L194–195/L512 而 checkpoint payload 只保存 training data generator，须限定或恢复该独立评估 RNG；这是当前已存在的评估重现边界，不借本轮新增全量 P2 trainer 修复任务。
4. 验证新/旧 loader 的预期兼容方向，明确旧代码能否拒绝新 checkpoint。不得把未知状态默认填 0 后当作精确轨迹。

### 2.3 fail-fast 是必要运行合同，不是现在就写一个阈值

采纳最大尝试次数/连续 skip 上限等有界护栏。原因是改为成功计数后，连续 overflow 时 while 的成功目标可能永不推进；engine.py L567–568 同时有 should_stop hook，它不能单独替代健康故障判断。正常 run 或 steps=None 有意持续运行与 stuck 在重复 skip 是不同概念。选择连续 skip 上限（成功时重置）或等价明确的实验 attempt budget，并使正常 scale recovery 有机会。记录失败原因、实际时钟与最后安全 checkpoint，停止不能冒称达到目标/正常完成。是否保存一个可恢复的 failed-attempt checkpoint、是否允许 resume 重置计数由实际 policy 决定，勿无条件覆盖最后成功 checkpoint。当前不提前锁数值，不引入额外课程 Gate。

未来测试以极小故障注入：有限 loss 但非有限 gradients → skip → recovery → scheduled mode 边界、diag/cadence 与恢复；含 s=0 或 s=log_every 的失败，以及 s=log_every-1 的失败后成功；检查实际 optimizer update、参数状态、各种计数、事件及诊断来源、旧/新 checkpoint 兼容与退出。仅此是实际使用 FP16 的必要验证范围；若 C06 用 BF16/FP32 不阻塞无关主线，未解决的 FP16 不标已支持。总纲只短标 D3 潜伏 Bug 和实际使用前修复，细化风险及验收方向落 P2 C05 findings 的 dated note/现有后续消费者入口（按最终实施时已有 formal owner），不把整篇源码审计塞入热总纲、不预先写目标代码。

## 3. 教学协议最终文本核验

实际重新读取 397 行原文件（blob 55b026532a3e0b0775b28b1ccf0b540bd04b31ac），解析 9a292f3 的 12 个替换范围，逐项应用 Gemini 三项文本修正：补已知机制深化、增加 L226 术语替换、移除孤立小节。第1项不能只增加“已知机制深化”名词，应保留**从旧模型不足/新约束引出新增控制手段与反例**的因果定位，这正适配当前 C05；Stage A–D 不是复习基础或目标架构提前讲授。L226 替换不改变 learner 亲自运行/先读 raw/先解释的责任。L284–287 默认删除而非维护只有一行的章节；正式 checkout 检查相对路径、GitHub anchor、旧标题的引用，必要修链。如果暂不能安全修链则保留短跳转作为 fallback。当前 GitHub code search 仅默认分支，不能证明 learn/phase3 全树无引用，因此将实际 grep 纳入 Wave0 小步骤，不用未知结果阻塞决定。

基于同一固定全文件，纯文本 dry-run：

| 指标 | 原 30a03c7 | 最终候选（删孤立小节） | 若需保留短指针 |
|---|---:|---:|---:|
| 字符（JS UTF-16 code units） | 16136 | 16065 | 16135 |
| 行数（含末尾空行） | 397 | 385 | 389 |
| 相对原字符净变化 | — | -71 | -1 |

共13个非重叠原文范围（上一稿12+L226，L284覆盖空行），在同一原始文件后向前应用。实际字符串检查 17/17 关键标记存在，且原“网页 GPT/Codex”短语不再存在；这不是对真实模型行为、token 数或个人能力的实验。规则：有适合的关键分岔默认一次预测；明确跳过即继续；约两次有效尝试尚无进展默认升级最小支持，不越权泄露核心目标；四行契约与变式/回访仍由相应章节消费。保持原 Gate/原始证据/学习权，不要求因为本轮修改重新开始 S01。

## 4. P5-C01 去重与最终 D1/D2

实际总纲 L93–98：C02 已要求可信 GPU dQ/dK/dV，C03 要求实际模型/训练 forward/backward，P5 Gate 明文完整可信 GPU 前后向。Gemini 建议去掉 C01 行末额外重述完全合理；此前该句在审计报告里也是解释 Phase 总边界，不必作为 C01 验收条款再写一遍。C01 的新增实际消费者要求不能因此缩水：

- C01 在现有 reverse map/确定性边覆盖基础上，设计并实现代表性实际消费者完整 reverse→worklist→chunked partial O/LSE→stable combine，验证同有效 support exact cover、独立 Oracle O/LSE 等价，计构建/执行/workspace 成本；等价实证可复用。可先透明集成 analog，不预设 production 实现。
- C02 含 grad_lse 的 split/unsplit 梯度等价，与 dKV 并发归约区分。
- C03 同有效 support 的 Main per-head 与 Index selected-support 精确 score/LSE 概率重建、有效归约与梯度归属；专用 KL 核仅条件深化。
- P5 表邻近增加一条按需恢复原件指针；archive README 只做历史编号/路径导航、原件校验；研究变体保留在研究账本。
 
不修改既有 P5 Gate，不另把透明 forward analog 当当前 CUDA backend 已验证。其余 D3/D4/D5/D6/D7 仍按此前收敛案。

## 5. 最终审批入口（不再开新审计）

主依据为本文件；未被本稿修改的具体技术、证据与治理约定继承 [9a292f3 收敛案](MSA_GEMINI_CONVERGENCE_REVIEW_20261120.md)、[文档复审](MSA_GEMINI_REVIEW_RESPONSE_20261120.md)、[引导教学](MSA_GEMINI_GUIDED_TUTORING_RESPONSE_20261120.md) 与 [R6 原审批包](MSA_R6_final_approval_packet.md)。后续不重复解释所有历史原件；按最新决议做真实 diff，旧版的 STATE 零 diff、P5 冷档主动备课、纯适应性无默认线均已被明确替代。

| 待 learner 批准 | 内容与验收 |
|---|---|
| Wave0 优先 | 按附录联动修 COACHING，PROJECT_INSTRUCTIONS 粒度，CUDA playbook/S01 消费指针，C04编号、矩阵及历史复习提示；局部检查引用/真实 diff，正式进度不变，开始正常新教学 |
| Wave1 | D1–D7 精简文档治理及证据恢复，含 D3 FP16 Bug 注记、STATE YML字节不变/正文折叠删死端口、root 原件 git mv+修链、四历史链接统一、历史标记/备份时态；不改 src/tests/runs/raw，git diff --check、真实 owner/引用及远端回读 |
| Wave2 先核验再决定删除 | 正式实际 ZIP bytes/外层SHA、CRC、临时目录13成员SHA；保证最终结论/机制指针进入可达长期 owner、无对 audit ref 的依赖。旧 W08 删除前检查8个独有 commit/分支引用并保 371e5ff 可达。两种删除都另需 learner 明确同意，不扩大为全库分支清理 |

特别提醒：旧 approval start prompt 原写 STATE 零 diff，实际已过时；本轮将其更新为本最终入口，避免新对话读旧 R6 后执行错误方案。该调整只在审计分支内。用户请求审阅不等于批准正式实施。

已验证源码/文档锚点、静态反例、纯文本替换。尚未实际运行 AMP 故障注入、读取远端归档 ZIP 实际字节、在真实 checkout 做全树 grep 或实施正式改动，也未做真实教学效果试验；这些验证不能冒充已通过。除实施时发现实质错误/环境阻塞，不再启动跨模型审计轮。

## 附录 · 唯一最终 COACHING 替换范围（按原 blob 匹配）

实施基准 55b026532a3e0b0775b28b1ccf0b540bd04b31ac；如正式 HEAD 漂移以实际上下文匹配。未列范围保留，不将本附录变成新的日常教学文件。

### 原 L25–36

 ```markdown
### 课堂互动内核：按实际缺口选择主动作

教学不是工程派单。Coach 先教足必要机制与工具，再由 learner 主导目标设计、核心实现和证据初判；随熟练度撤除支架。三档可自然切换，不报档位；复习/验收贯穿三档。

1. **建构讲授（新机制或已知机制深化）**：先定位全链路及旧模型的不足/新约束，再教新增控制手段、具体表达、因果边界与反例。陌生表示先给最小可核锚点，再回原文（CUDA 细则见领域手册）。每个有合适关键分岔的 Teaching Stage，前提给足后默认留一次短预测：先让 learner 推导，再校正。无合适分岔、已自然独立推导或本人明确跳过则不追加；不猜未学知识、不泄露目标设计。
2. **协同建构**：learner 先给方案/假设，coach 确认正确处并优先审查关键不变量；正式审查先亮全部硬阻塞。真实改变 ownership 或语义轴且尚未说清时，先重建四行语义契约（见 Data / state flow）。稳定命名；确需改名时明确旧→新。受控变式、透明放行复核见长期保持。
3. **最小充分支架**：区分概念/新域、轴映射、API、集成、工具导航与导师表达缺口。导师先修正自己的题面，局部 API/工具直接给独立例。同一局部小步约两次有效尝试仍无新进展，默认换为最小充分解释或授权范围内局部解，再把剩余推理交还 learner；明显摩擦可提前，主动想继续试可延长。若局部解本身就是核心目标选择，先用独立例或最窄提示，未经明确授权不泄题。不把提示后完成算独立；可迁移真实错误留一句自检线索。

正常课堂禁止重复附带流程免责及冗余状态汇报；影响判断的技术限定当场准确表达，权限变化、真实操作或收口时再记必要证据。
```

### 原 L54

 ```markdown
4. 连贯性与粒度：Teaching Stage 是知识组织单位，不是单次回复范围。每轮讲清一个可独立讨论的核心机制的完整因果、表达与边界，另一个机制留后续；不固定字数/轮数，不倾倒整阶段或拆成碎片小问答。追问优先；“继续”直接承接进度；若已给预测题后 learner 要求继续，则视为跳过该题，简要解释必要结论后推进。类比说明对应及失效处；复述指出正确、带前提正确、实质错误及成因。局部 API 直接解释，多轮保证机制深度。
```

### 原 L60–61

 ```markdown
- 按互动内核诊断缺口并给足非考查背景、输入输出、字段及单位；如澄清泄露答案，标记 `PROMPT_CONTAMINATED / INVALID_FOR_BASELINE` 并换题，不归咎 learner。
- 不逐小点机械附题；预测和迁移触发按前文互动内核。不懂先修复原解释；验独立性先无提示提取再反馈，讲授与掌握证据分开。
```

### 原 L95

 ```markdown
5. **知识再利用**：按下文长期保持规则在自然消费者中恢复关键旧知识；不将听讲或提示后恢复计为独立保持。
```

### 原 L154

 ```markdown
区分 Parameter、forward Tensor、离散 metadata、training state、diagnostic metric、checkpoint-persistent state。实际换 owner 时用四项短契约（已自然说明则不重复）：

- Global：全局输入输出语义轴、stride 单位，数学 Block ≠ 计算 Tile。
- Owner：固定坐标、展开/归约轴、真实维/物理 padding、slot→ID→offset。
- Validity/Operation：地址合法性、计算归属、数学 support/causal、tail/pad 分开；共享读合法；Load、Score/Reduction、Store 各自条件与补值。
- Writer & State：最终写回、合法 partial/atomic/归约消费者；状态生命周期、shape、广播与合并。复杂问题再展开完整 shape/state ledger。
```

### 原 L186–196

 ```markdown
learner 亲自完成核心机制并有机会独立调试；机械脚手架可委托。按互动内核及 Hint ladder 匹配真实 blocker。没有明确请求时，不直接交付完整 replacement implementation。
```

### 原 L226

 ```markdown
**正确顺序**：双方先明确要验证什么和预期现象 → Codex 提供代码/命令并停止 → **learner 亲自在终端运行，直接看输入、stdout/stderr、输出数值及真实 TTGIR/PTX 等原文** → learner 先指出观察与自己的解释 → 网页主力导师/Codex 才围绕原始证据核实、纠错并设计下一轮。大的原始文件可以分页打开或按位置查阅，但不能只提供事先摘出的结论；未看过的内容不伪称已观察。
```

### 原 L284–287

默认删除此段及紧接的空行。实际 checkout 先查标题/slug/链接；若有引用，优先更新为互动内核或 Hint ladder 锚点，再删除；确实不能同步修链时才保持上一稿的短跳转。

### 原 L319

 ```markdown
正式正确性/安全审查先亮明全部硬阻塞；日常默认只展开第一个 fix-now blocker（全面审计除外），可补一个 next refinement 和一个真正相关的 deferred concern。
```

### 原 L346

 ```markdown
梯度自适应，不需逐级走；局部 API 可直接 H3，H5 默认需要明确请求。按互动内核的局部止损默认线提高支持，不以“跳过”授权完整目标答案。
```

### 原 L350

 ```markdown
**网页主力导师**：主动组织机制教学、数学语义、跨章节连接、自主设计和原始证据后的深度归因，不以命令、任务表或 writeback 代替教学。默认一条主线；关键架构冻结前、受控迁移或复杂证据僵局可按需用 Gemini 等第二导师独立交叉 Review，共享必要真实证据，避免并行派单。
```

### 原 L362

 ```markdown
1. **新章节首次调用旧机制前：短 cold start。** 选矩阵中 1–2 项真正服务当前任务的旧知识；优先改单个关键约束，先无提示恢复受影响的因果/shape/写回，后核对，不重写整个旧 Kernel、不泄露目标设计。真实新任务已独立证明则直接复用。本人放行旧题可继续但不记独立通过；在下一自然消费者透明复核，若再次跳过仍保留未验证。仅真实 correctness blocker 阻塞实施。
```

### 原 L371

 ```markdown
**出题顺序**：优先全链路实际消费者的变式；不给标准答案、完整 scaffold 或 acceptance assertion。learner 先尝试，再按 Hint ladder 补位、反馈。区分旧机制提取困难、新迁移困难及原理未建立。
```
