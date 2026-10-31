# W07 · P3-C01 文档整合质量自验收

> 工作分支：`knowledge/w07-phase3`；共同祖先 W00 `f533c6411a0b5c4b16f5eac7087618a733769321`；冻结学习源 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。此表验收**新整理稿相对原文的忠实性与复习价值**，不重跑 GPU，不给 learner 新 Gate。

## A. 来源覆盖与写入边界

- 必读文件：8/8 已读取并按单元或状态段审阅；详见 [SOURCES](SOURCES.md)。
- 额外工作规则：已核对仓库 AGENTS/COACHING_PROTOCOL 的 docs-only 例外与来源分层。
- 提炼成果：九单元 [四维覆盖矩阵](COVERAGE_MATRIX.md)，22 条 [源文主张](CLAIMS.md)，六张 [通俗复习卡](REVIEW_CANDIDATES.md)。
- 本包不声称能读取全部 GPT/Codex 原始会话。S08 的个人困难只有**冻结 Learner Notes 所报告的当场讨论整理**，不是逐字原始记录；没有独立编码、真实 Scan benchmark 或跨周 recall 的新增证据。

## B. 原始命题与提炼结果逐组核对

所有 22 条 claims 均按冻结源文件完整阅读过的段落比对；同一来源、同一限定条件的问题按主题合并在表中，不降低抽检覆盖。

| 对照的 Claim | 原文位置/主题 | 判定 | 精炼时有意保留的条件、负例与证据边界 |
|---|---|---|---|
| W07-01–02 | S01 Work/Span, Amdahl, W24/D12 | PASS | 已保留固定工作量/同速单元/下界≠必然达到，未用 W/D 推真实 GPU speedup |
| W07-03 | S02 多核/SIMD/硬件线程 | PASS | 三种执行方式分别对应不同类型的并行；未把 thread 当 CPU 核 |
| W07-04 | S03 高 latency/高带宽 | PASS | 把 L=200ns/R=400GB/s/80KB 归为假设例子，不写实测 |
| W07-05–06 | S04 DAG、双缓冲 vs 原地、MSA 先选后算 | PASS | 保留改 update order 可能改变语义、不同 query 可独立的前提 |
| W07-07 | S05 粒度与调度 | PASS | [9,7,3,1] 16→10 属课堂静态例，不声称动态调度真实提高 60% |
| W07-08–09 | S06 IO 16→8B、Roofline 与 Tiling | PASS | 有明确全局逻辑字节条件，不升级为实测 HBM 降低；register/occupancy 代价仍在 |
| W07-10–12 | S07 Block/Warp/SM、驻留、合并访存 | PASS | 保留资源制约及128B有效请求≠128B实际传输；没有物理同时驻留保证 |
| W07-13 | S08 shuffle-down 的结果 owner | PASS | warp lane0 持有结果、数学树有效合并数 ≠ 执行 lane 每轮减少；不冒充 all-reduce |
| W07-14 | S08 两 warp partial 的两位写者 | PASS | 只对64 threads/2 warps 场景；partial 自己定义；整个 block 共同到 barrier |
| W07-15 | S08 每轮 shared-memory barrier | PASS | barrier 把旧读、覆盖、新轮区分，不声称屏障后一齐执行或能跨 block 同步 |
| W07-16 | S08 counts→exclusive offsets | PASS | [2,0,3,1]→[0,2,2,5]；零长度段和独立目的数组的边界均保留 |
| W07-17 | S08 两种 scan 与 Down 旧区间总和 | PASS | Work/Span 的条件保留；右子前缀用左区间总和，而非左子前缀 |
| W07-18 | S08 5.902/5.276µs | PASS | 课程使用人为 launch/barrier/throughput 数值，不列为 A4000/A6000 测量、实际性能上界或阈值 |
| W07-19 | S08 误区→当场纠正 | PASS (source-limited) | 只有冻结 learner notes 的总结，不凭记载认定原始独立答题或隔周保持 |
| W07-20 | S09 三本账和阶段未完成 | PASS | 讲义列目标，W07 Review 把它写成下一节预备问题而非已完成 |
| W07-21–22 | 状态/章节 Gate/L10–L18 | PASS | S01–S07 仅组级涉及，S08 当场笔记，S09/GPU 待做；L10–L18 不补成 C01 Gate |

### 特别检查：避免三个常见的内容升级错误

**错误 1：九节有讲义就当九节已学会。** 纠正：来源 `00`/讲义/题库属于教材；`CURRENT_STATE` 才是动态状态；S01–S07 只有组级“已涉及”，S08 有学习笔记，S09 未完成。覆盖矩阵第三维特意保留“未见逐节独立原始回答”。

**错误 2：当场能跟上 S08 就当能独立实现 Scan。** 纠正：原 Learner Notes 明确把从零写完整 Scan、实机对照、长期保持留到未来；六张卡不以曾读过代码为独立能力实证。

**错误 3：从理论时间模型得出设备优化结论。** 纠正：讲义 1024 元素两种 Scan 的时间估算、P1-C05 性能参考与 S09 新增成本示例均保留来源/实验范围；复习卡仅保留机制，拒绝将 5.902/5.276µs 转成实际 A4000/A6000 阈值。

## C. 复习材料是否真正带来增量、而非另一套教材

- **原正式讲义**：已经覆盖 S01–S09 的完整数学、hardware 与 MSA 迁移；W07 不复制讲义/问题库所有问题。
- **S01 完整教案**：用于初学 S01 的教师分步教学；W07 不要求重新上 S01。
- **Learner Notes**：S08 的真实困难和代码锚点，保留作为最优先的原始复习来源；W07 用三个具体小问题将其改成可快速恢复的解释，而非再次发布 CUDA 详课。
- **复习优先级**：1–3 卡介绍已经涉及的基础，4–6 卡对应实际记录的 S08 困难；S09 只给下次上课的准备问题，避免提前总结。
- **语言**：每卡先举具体情况、再解释为什么、最后一个问题；必须出现的 GPU 术语只在其作用已说明后出现。不是用“ownership”“occupancy”“ABI”等词互相定义。

## D. Git、来源和静态检查

- QA 写入前已检查 `SOURCES.md`、`COVERAGE_MATRIX.md`、`CLAIMS.md`、`REVIEW_CANDIDATES.md` 共 **71 个 Markdown 链接**：本地相对链接均在 W07 目录找到，冻结仓库 blob 链接均使用 `be0f2c8` 并指向源 Git Tree 中实际文件，没有断链。
- 与 `knowledge/dispatch-base@f533c641` 比较，全部新增均位于 `docs/knowledge/workstreams/W07/`；未删除原文件，未修改 `src/`、`tests/`、`CURRENT_STATE.md`、C01 TASK、正式讲义或 Learner Notes。
- **未执行** Python/GPU/CUDA tests、Profiler、continuous/strided memory benchmark，也未验证历史的 Python 代码示例能独立编译：这不是本次文档整合的验收对象。
- QA 提交后应再核对最终 Git diff 和所有链接，防止自验收文件新增新断链。

## E. 最终状态和阻塞

- `material_quality = PASS`，只表示本批新增源文主张、四维区分和复习候选经过文档一致性与去重审阅。用户仍有权退回语言或复习重点。
- `source_coverage = PARTIAL`：8/8 指定文件齐备，但个人逐字对话、原始无提示作答、真实 C01 GPU 实测与长期保持未被回收。**这不阻塞 W07 的范围限定文档交付**。
- W08 将来若提供原始对话，可以补充 S01–S07 独立答题与 S08 纠错；W09 处理本地 Codex/GPU 证据。本次 W07 **不创建这些提取任务**。
- **STOP**：只提交 W07 文件供逐支验收，不合并 W90，不启动 W08/W09 或继续 C01 的正式学习。

## 2026-10-31 · 深度机制 Review 修订验收（取代上文“六卡”质量评价）

**修订对象**：`REVIEW_CANDIDATES.md`（不是 W00 派工词）。原有六张浅层概念卡已经替换为用户试读过的深度机制复习正文；先前 QA 关于“六张卡”“短复习”的描述保留为历史记录，**不再代表当前文件的组织或深度**。

**具体机制可恢复性静态检查**：
1. Warp Reduction：具备 `__shfl_down_sync` 代码和完整 32-lane 参与前提；`delta=16,8,4,2,1` 逐轮说明 Lane 0 有效来源集合；没有把 reduce 说成所有 lane 自动 all-reduce。
2. Block Reduction：明确 64 threads/2 warps、`partial[2]` 明示分配、两位 lane 0 唯一写者、全 Block `__syncthreads()`、最终 thread 0 读取与输出；说明无 barrier 或部分线程执行 Block Barrier 的错误。
3. Hillis–Steele：`[2,0,3,1]` 的逐轮 inclusive `[2,2,3,4]`、`[2,2,5,6]`，再从独立目标缓冲生成 exclusive `[0,2,2,5]`；两次 barrier 被限定为**教学版 shared-memory 原地实现**，而非全部 Scan 必需。
4. Blelloch：`[2,0,3,1,4,2,1,3]` 的完整 Up/Down 状态表与 `t=s[left]` 旧区间和保存机制；说明为何不能混淆区间和与前缀、如何设置根为零。
5. 成本与证据：`O(n log n)`/ `O(n)` Work 与 `O(log n)` Span 不能直接推出设备快慢；课堂 5.902/5.276µs 明确标为假设成本模型，未误认为 GPU benchmark。
6. 阅读层级：§1–§5 为核心；§6 MSA 迁移、§7–§14 跨章节/自测/来源为**可跳过的选读**，不再让补充内容混入必读路径；S09/GPU Gate 仍明确未完成。

**本轮独立算例复核**：用 Python 对 Hillis–Steele 4 元素两轮、Blelloch 8 元素三轮 Up/Down 的每一阶段状态重新计算，最终输出与稿件完全一致；按文档中人为设置的 `T_launch=3µs, T_IO=0.15µs, barrier=70ns, round=20ns, R_add=8ops/ns` 复算得 Hillis `5.902125µs`、Blelloch `5.27575µs`。这些是**教学算例单独核算**，**没有**执行 CUDA、Profiler、跨步/连续 GPU 访存实验或课程 Gate。

**状态区分**：
- `material_quality = PASS`：只指来源范围、算法和算例静态一致性；不代表学习者已经忘后恢复。
- `source_coverage = PARTIAL`：完整 GPT/Codex 逐字对话、跨周自主回答和真实设备测量未被本包采集。
- `review_recoverability = UNTESTED`：有可逐轮追踪的代码与状态；用户表示方向有所改善，但未通过正式的无提示恢复测试，不自动判 PASS。

交付结束后停止；保留 W01–W09 的独立范围，未编辑原课程文件、W00 派工词、其它 worker 或 W90 正式整合内容。
