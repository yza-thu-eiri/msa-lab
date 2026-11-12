# P3-C04 Progress

## 2026-11-10 · 预备阶段（历史时点：当时未激活）

- [x] 核对当前 `learn/phase3` 的 C03 HANDOFF、P2 `gathered_sparse_gqa`、`masked_dense_gqa`、`support.py` 与课程 C04 Gate 合同。
- [x] 拆分 S01–S05 的学习目标、验收、依赖及明确不做的工作。
- [x] 准备 S01 Start Card、最小 hand fixture、Codex 本地安全同步入口和章内任务/规划文档。
- [ ] S01 learner 设计与 CTA ownership 决策（当时未开始，现已完成 Review；见下方 11-11 记录）。
- [ ] S02 Kernel / Host/fixture 设计与脚手架（当时未开始；后续 S02 设计已收口，但 Host/Kernel 仍属 S03）。
- [ ] S03–S05 GPU 编写、正确性、动态集成、性能/Gate（均未开始）。

**无 C04 Kernel、无新 A4000 实验、无测试通过证据；C04 不因本次备课自动激活。** 本地 working tree 已由 learner 口头确认无未提交修改，但本轮仅操作远端 GitHub，未读取/更新其本地状态。开工当天如需 Codex，按 START_CARD 检查当前 HEAD 并安全 fast-forward。

## 2026-11-11 · S01 正式开始；架构讨论完成初稿，待 Review 确认

- learner 正式宣布启动 P3-C04 S01；`CURRENT_STATE.md` 已单独激活该学习状态。
- 与 learner 讨论 C03→C04 producer/consumer、按 GQA group 的 CTA output ownership、不同 Query 的不规则 support、CTA 内 Key Tile 循环、online m/l/acc 以及 CTA 内/间并行性区别。
- learner 主动提出以 (b,q,hkv) 为一个 CTA、组内共享 K/V 的候选，并指出 block_size 和 softmax 更新粒度不应被无依据绑定；讨论后保留性能未决假设。
- 本次知识复盘与可恢复 shape/ownership 决策详见 [findings](findings.md) 2026-11-11 段。**尚待 learner 确认正式 S01 收口，不标记通过、也不自动推进 S02。**
- 未写 C04 Kernel、未运行 GPU/测试/Profiler、无新数值正确性或性能证据。

## 2026-11-11 · S01 Review 收口，启动 S02（设计阶段）

- Learner 已复核 S01 的模块边界、group CTA ownership、循环 Key Tile、online state 与跨 CTA/CTA 内并行差别；在被询问是否确认设计并进入 S02 后，明确要求先检查 Intra-CTA Parallelism 教学安排，“然后继续”。据此确认 S01 架构 Review 完成；不等于 C04 Chapter Gate 通过。
- 核对 C04 TASK、task_plan 和长期课程表后，将 intra-CTA 的逻辑 Tile→Warp/Lane、Reduction/状态依赖、后续 IR/性能证据分别嵌入 S02/S03/S05。细节见 [findings](findings.md) 的 2026-11-11 Review 段。
- S02 已开始的范围仅为手算/dataflow 和设计。尚无 Kernel、GPU/编译运行、正确性或性能证据。

## 2026-11-12 · S02 Design Review 完成，转 S03 learner-owned 实现入口

- Learner 自己完成了 N11/q9 的 token 展开和 causal/tail/padding mask；指出 Load/Score mask 可共享逻辑判据、仅填充值不同；此前已系统学习轴视角，故未重复验证基础 broadcasting/stride 算术。
- S02 经对话确定 D1–D5：`(b,q,hkv)` owner、`range(valid_count)` 循环一数学 Block/轮、QK/PV 使用 `tl.dot`，online m/l/acc 逐 group-head 状态、FP16 输入 + FP32 online、候选 `BLOCK_M=16,BLOCK_N=16,D=64,num_warps=4` 与 N34 主 Fixture。Learner 理解 `acc[G,D]` 是对 V 的加权累计而非 Key 位置信息；识别小 G 可能导致矩阵计算 M 轴 Padding/利用率问题及 KV-outer 作为后续候选的取舍。
- Learner 回答“可以，问题不大”，接受纸面 D4+N34 真实 Fixture 的双层设计，授权收束 D5 并进入 S03 的实现准备。完整手算/地址/fixture/状态合同记录在 [findings](findings.md) 同日段。
- **没有写 Kernel、Host、运行 GPU、编译或性能实验，当前只有设计证据；S03 需要本地 Codex/learner 执行，核心源码仍由 learner 主导。**


## 2026-11-12 · S03 Codex Handoff 准备完成

- 核对了 C04 当前 TASK/plan/findings/progress、C03 HANDOFF 与 Selection producer、C02 HANDOFF 与 Dense FA2 learner-owned 源码、P2 gathered/masked Reference、support contract、仓库 AGENTS/COACHING_PROTOCOL。
- 新增 S03_CODEX_HANDOFF.md：明确 C03 Index/Selection 与 C04 Main 的边界、单 Kernel 内部 fusion 与不做跨阶段 fusion 的区别、C02 代码复用方式、P2 Oracle、C03 metadata int64、Host/Kernel I/O、N34 固定支持集 Fixture、Codex 权限边界及可直接使用的启动指令。
- 新增 docs/learning/phase3/C04_LEARNER_NOTES.md：整理 S01/S02 的核心心智模型、learner 曾出现的 D/acc 误区与修正、轴关系、Mask/Online State、延后假设和证据边界。
- 更新 CURRENT_STATE active_task 指向 S03 handoff；更新 TASK、task_plan 与历史 S01_START_CARD，避免旧的 ready_not_active/S01 未开始说明误导 Codex。
- **本轮只整理 Git 文档；没有新增/修改 Kernel 或 Host 源码，没有编译、测试、GPU 运行、benchmark、profiler，也没有生成 raw-run evidence。**
- 下一步：本地 Codex 在确认 learn/phase3 和工作区安全后，只准备机械 Fixture/Host/Oracle/runner 与单 Kernel TODO 骨架；learner 亲自完成核心 Kernel 并运行实验。
