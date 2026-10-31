# W06 · QA：整合稿与 C07/Gate 原始资料的自验收

> **QA 对象是 SOURCES、CLAIMS 和 REVIEW_CANDIDATES 的整合质量**：不能将此表写成新 GPU 验证或对早期 run 正确性的重新证明。基线 `learn/phase3@be0f2c8`，共同 W00 `f533c641`，分支 `knowledge/w06-p2-c07-gate`。

## 文档事实抽检（覆盖关键类别）

| CLAIM ID | 原档证据（见 CLAIMS 中固定行链接） | 整合稿必须保留的语义 | 自验收 |
|---|---|---|---|
| 01–04 | C07 Findings L53–69、L166–215 | 四状态=相同 dual-MSA 权重的 mode；四路径=训练计划；KL mean/sum 可由 λ 缩放 | PASS |
| 05–06 | Findings L215–236；Progress L99–145 | step20k 两条 run 不能拼 Main/Adam；transplant 只为 layer0 Index；单步 resume 是 smoke | PASS |
| 07–09 | C07 Task Evidence Contract；Findings L253–276 | upstream/local/cumulative/interaction 是不同量；CPU batch1 与 logical Main pair 不等于性能结论 | PASS |
| 10–11 | Findings L277–315 | 100-step SS held-out gap0.000190 非最终 convergence；N=128 proxy0.9812，长 N 仅 geometry 外推 | PASS |
| 12–13 | Findings L125–165、L330–343；Progress L160–195 | SF/FS 中间态恢复不对称；FS 第二切换小 jump 不代表整体更省；仅 coarse hindsight | PASS |
| 14–15 | Findings L344–366；Progress L216–237 | 质量差只有1e-4量级；SF horizon20100、FS horizon20200；FP32/BF16 不能混排名 | PASS |
| 16–17 | Progress L216–275 | 中途 SIGILL 未完成 → 恢复同参数→最终28/28；每 checkpoint3072，而不是整个实验只3072 | PASS |
| 18–20 | Findings L389–402；Router Playbook VII | support change0.228%–0.488%、Jaccard0.99597–0.99822，interaction非零；top1变化双向抵消 | PASS |
| 21–22 | Findings L378–402；Gate Findings L39–49 | frozen population 不能倒填为 train/held-out 同 cadence recovery；同步仅当前默认 | PASS |
| 23–25 | Gate Handoff L1–92、Findings L17–52、Progress L21–59 | Gate PASS/77 tests 为**历史记录**；未证 P3/deep/production；本地 runs 备份未知，‘未推’是当时状态 | PASS |
| 26 | 上传 v1.5 P2 ZIP 中原 P2-C07 optional CPT、2026-10-23 的现行 C07 Task | 历史不同课程版本，非同一状态互相矛盾；此条使用归档实源而非错误固定 Git 行号 | PASS（已修正） |

**覆盖**：以上逐组审阅 **26/26** 条候选主张的结构、数字、否定/限定以及来源归属。没有宣称逐个本地原始 JSON 或 CUDA 输出重算。

## 小阶段 QA 中发现并修复的问题

1. **来源错配**：原先 CLAIM 26 只链接 2026-10 的 C07 task，不能证明 2026-07 v1.5 optional CPT。已改为实际上传的 `02_PHASE_PACKETS_P2.zip/P2/08_P2-C07_OPTIONAL_CPT.md` 与最终 Task 双来源，并明确该包不进入公开 Git。
2. **时态陷阱**：Progress 10-29 早期“SIGILL/未聚合”与同日最终“28/28完成”是不同进展时点；整合稿采用最终结论并保留中途失败历史。
3. **推断强度**：Gate 报告给出 tiny/two-layer 范围；整理稿没有把“同步作为默认”升级成全模型/长期的最优 schedule，也没有把 proxy 当速度。
4. **检索缺口**：已从本项目历史线索与两份上传课程包尝试恢复 C07 对话/旧版本，但缺完整 10-23 逐条消息、local runs。单独输出 `LOCAL_CODEX_FOLLOWUP.md`，范围限定、不凭空补数值。

## 去重与实际整理价值

- 现有 `MSA_ROUTER_REVIEW_GUIDE.md` 是主阅读版，`ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 主案 VII 是深查账版。本次三张候选卡面向跨章转移，**不新增第三份 Router 全章教材**。
- 候选 A：同权重四态与连续/离散层间传播的因果辨识；B：共同质量/累计成本的 schedule 判断；C：population 横截面与恢复时序不能混淆。若未来 Wiki 已有同内容，W90 应保留链接而非再发布一份重复正文。
- 真实 learner correction 在 Findings/Progress 中有记录，但由于缺逐条对话原文，不声称当前长期保持。旧课程归档的 Optional CPT 不覆盖后续两层 C07 定义。

## 工具层静态校验与未知项

- 在本 QA 创建之前，W00 以来修改只有 `docs/knowledge/workstreams/W06/` 下四份 Markdown；核对 38 个 Markdown 链接，**无相对路径断链**。
- 最终落盘 QA 后必须再执行 branch diff 和相对链接检查；当前脚本层静态检查未包含 GPU/pytest。
- `source_reported=true` 的数字：7×4、precision split、checkpoint hashes、77 tests，都由固定历史文档报告，本轮未独立重算。
- 本地未跟踪 `runs/c07_*`：是否存在于原 GPU 工作树、hash 是否一致、完整 config 是否可恢复、当时异常是否有本地记录，仍待只读 Codex；缺失不是本分支文档 QA 错误。

## 自验收结论

- `material_quality=PASS`：声明范围内、与现存源文的一致性自审通过（包含历史版本纠正）。
- `source_coverage=PARTIAL`：仓库核心 C07/Gate 文档读完，但原始 Codex 会话、GPU local runs 和部分历史源码快照尚未取得。
- `user_acceptance=PENDING`：须由用户检查手机 PDF/QA；没有合并 W00、W90 或正式课程。
- **STOP**：W06 暂停，等待独立验收，不自动推进其它 WID。

## 补充小阶段 QA（状态所有权 + 动态实验设计）

**此补充针对新建立的两份机制文档**：[STATE_OWNERSHIP_AND_MIGRATION.md](STATE_OWNERSHIP_AND_MIGRATION.md) 和 [SCHEDULE_EXPERIMENT_DESIGN.md](SCHEDULE_EXPERIMENT_DESIGN.md)。它们是有来源边界的深入复习稿，不新增 C07 实验数据，也不修改此前 26 条原始主张。以下只核查**源文 → 新提炼稿的语义一致性**。

| 抽检项 | 原始章节/核心事实 | 新稿是否忠实与需要保留的边界 | 结果 |
|---|---|---|---|
| O1 四执行态 | C07 Findings L53–68：双 MSA 共享结构，FULL/SPARSE 是 mode | 不把 FF/SF/FS/SS 写成四结构、四组权重；mode 不进 Parameter | PASS |
| O2 mode ownership | Findings L166–192：segment fixed_per_layer 与 intervention，不预建 controller | 模型 forward、segment config、外部 orchestration 三者分工清楚，exact resume 不跨 mode contract | PASS |
| O3 Checkpoint authority | Findings L215–225：step20k trainer/RNG exact，Main/Adam 不 exact | 没有因 step 相同就合并；层1 Main/optimizer 是唯一 authority | PASS |
| O4 Index 迁移读数 | Findings L224–236：2.989763→0.224693、FF KL/LM loss 保持 | 新稿保留 held-out 条件、仅移植 layer0 Index weights、Adam 不移植 | PASS |
| O5 迁移分层验收 | Findings L183–195、L224–236；Progress L99–145 | FF logits exact、30 原参数状态、两块新增参数空 state、20000→20001 smoke 被解释为不同门槛 | PASS |
| O6 per-layer KL | Findings L205–214、L53–67：KL mean、逐层监控；sum=2×mean | 避免写成算法分叉，也不将不同 support 域的 KL 直接按大小判断 Router 优劣 | PASS |
| E1 comparator | Findings L69–91：相对立即同步 vs 延迟同步对逐层成本判断相反 | 保留两类比较对象与 W(C_F−C_S)，四条 arm 中 FF continuation 是 control | PASS |
| E2 T2C estimand | Findings L89–124；C07 Task Evidence Contract | 严格分 instantaneous jump、100-step adaptation 与最终收敛时间；C07 实际未完整测后者 | PASS |
| E3 hindsight 规则演进 | Findings L125–165；task_plan L39–55 | 明确先提最优 oracle、后收缩到每顺序一条轨迹一次 continuation；晚期 threshold 不是启动前已知 | PASS |
| E4 cost scope | Findings L266–291 | 1 / .674419 / .674419 / .348837 是 Main pairs；0.9812 是 N=128 whole forward proxy，不能当 GPU 加速 | PASS |
| E5 matched schedule readout | Findings L330–366 | SF/FS 比较使用各自共同 sync horizon；−0.00043318 与 −0.00016937 不是同 horizon 横向直接排名 | PASS |
| E6 precision & evidence | Findings L344–379；Gate P2 Findings L39–49 | 训练内 FP32 与独立 BF16 评价必须分开；held-out endpoint、population 横截面不能冒充同 cadence recovery | PASS |

**去重验收**：原有 [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) 的 A/B/C 只负责一屏机制导览；新两份是深入推导和 owner/实验设计判断表；Router Reading Guide 仍是最短首选入口。没有复制 C07 长流水、没有重写 Gate、没有把 W04/W05 的诊断加入本包。

**来源未取得/待 Codex**：仍是此前 [LOCAL_CODEX_FOLLOWUP.md](LOCAL_CODEX_FOLLOWUP.md) 指向的 prepared dual-FF、optimizer migration 运行记录、schedule JSON、hindsight criteria、精度重放等；此次没有新增独立的实验缺口，**不另开重复 Codex 任务**。W08 仍负责缺失 GPT 原始 learner 对话。记录文件不在 Git 中不等于运行未完成。

**小阶段结果**：`material_quality=PASS_FOR_TWO_ADDED_MECHANISMS`；`source_coverage=PARTIAL`（仅技术历史原文核对，非 runs 重算/会话全量）；`user_acceptance=PENDING`。本包继续停在 W06 分支，不自动合并。

## Final Review 迭代验收（按 W06 dispatch）

本轮 [FINAL_REVIEW.md](FINAL_REVIEW.md) 是最后一次供用户检查的**复习层**；原五章深读、QUICK_RECALL 和证据账本仍保留。没有重新执行 C07。

| 检查 | 冻结原文依据 | 复习材料的准确限定 | 自审 |
|---|---|---|---|
| 四态≠四模型 | C07 findings L53–68 | 同一双 MSA、四种 Main execution，训练策略另计 | PASS |
| 三类实验分离 | C07 findings L166–205、L389–402 | 同权重 replay、真实 mode intervention、冻结 population 不能互替 | PASS |
| 非加性与 support | C07 findings L253–275、L389–402 | I 非零非自动放大；support 稳定≠连续输出不变；BF16 population 范围保留 | PASS |
| 策略公平性 | C07 findings L69–165、L344–366 | 不同 horizon、精度不可混排；tiny Reference 成本 proxy 非 GPU speed | PASS |
| 恢复证据不足 | C07 findings L378–388 | 每 5-step train + endpoint held-out ≠ held-out 同 cadence recovery | PASS |
| Gate 限域 | Gate P2 HANDOFF L1–92 | 77 tests、7×4 的历史通过不证明深层/生产 kernel | PASS |
| 去重 | W06 dispatch §只处理 | 既有五章机制稿保持主教材，最终 Review 为短提取工具 | PASS |

`material_quality=PASS_WITH_SCOPE`、`source_coverage=PARTIAL`（runs/Codex 会话未实读）、`user_acceptance=PENDING`。沿用 W09 的统一补提，不生成重复任务。
