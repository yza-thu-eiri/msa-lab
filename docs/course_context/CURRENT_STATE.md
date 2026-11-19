# Current MSA Course State

```yaml
project: MSA-based AI Systems learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase3
hardware_target: RTX A4000 16GB / SM86
additional_hardware: shared dual RTX A6000 backend verified; per-run availability/topology preflight required
active_phase: P3
active_chapter: null
active_task: null
active_planning: null
current_checkpoint: 2026-11-18 P3-C04 Chapter Gate PASS，learner 已明确确认完整复盘与收口。S01–S05 技术证据、个人学习能力与行为复盘、后续知识消费者和研究候选均已归档；C04 baseline/planning 冻结。2026-11-19 C05-S00 备课经 learner 确认，P3-C05（Kernel Design & Physical Optimization，含 GQA 复用）已准备、尚未激活。启动入口 courses/phase3/C05/S01_START_CARD.md；C04 历史恢复见 courses/phase3/C04/HANDOFF.md。不重跑历史 GPU 实验、不自动开展优化。
status: p3_c05_prepared_not_active
prepared_next_chapter: P3-C05
p1_gate: complete_and_frozen
p2_c01: complete
p2_c02: complete
p2_c03: complete
p2_c04: complete
p2_c05: complete
p2_c06_a: complete_and_frozen
p2_c06_b1: complete_and_frozen
p2_c06_b2: characterization_complete_b2_5_evidence_frozen
p2_c06_b2_5: complete_and_frozen
p2_c06_c: analysis_closed_evidence_preserved
p2_c06_d: complete_and_reviewed
p2_c06_e1: optional_stress_probe_not_gate
p2_c06: complete_evidence_preserved
p2_c07: complete_and_evidence_preserved
p2_gate: complete_and_reviewed
p3_c01: complete_and_reviewed
p3_c02: complete_and_reviewed
p3_c03: complete_and_reviewed
p3_c04: complete_and_reviewed
forward_half: closed
flashattention_algorithm_bridge: complete_initial
```

本文件是动态学习状态的唯一真源，不承担逐次实验历史。课程批准不等于 chapter 完成。

2026-11-18 C04 Gate PASS：learner 在完成全部七阶段复盘后明确确认收口。详见 [C04 HANDOFF](courses/phase3/C04/HANDOFF.md)、[Learner Notes](../learning/phase3/C04_LEARNER_NOTES.md)、[Learner Curriculum Profile](LEARNER_CURRICULUM_PROFILE.md)。该日处于章间，C05 尚未准备或激活；下方旧进度均为历史记录。

2026-11-19 C05-S00 备课经 learner 确认完成：[TASK](courses/phase3/C05/TASK.md)、[task_plan](courses/phase3/C05/task_plan.md)、[S01 Start Card](courses/phase3/C05/S01_START_CARD.md)。当前 C05 已准备、仍未激活。只有 learner 在新对话明确启动 S01 后设置 active_chapter/task/planning；不自动启动代码或实验。

2026-11-11：learner 在网页会话中正式启动 P3-C04 S01。该单元聚焦 C03→C04 系统链路与 CTA ownership；未写 Kernel、未运行 GPU。
2026-11-11 S01 Review 收口并启动 S02。Intra-CTA Parallelism 嵌入 S02 机制设计、S03 实现、S05 IR/资源调查，不新增章节/Gate。
2026-11-12：C04 S02 D1–D5 Design Review 完成。learner 同意单 CTA (b,q,hkv)、按 valid_count 遍历 Selected Block、QK/PV tl.dot、Online m/l/acc、N34 固定支持集 Fixture；BLOCK_M=16、BLOCK_N=16、num_warps=4 与 FP16/FP32 是待验证候选。S03 active，Codex handoff 与 S01/S02 Learner Notes 已归档；尚无 Kernel/Host/GPU compile/test/parity/benchmark/profiler 证据。
2026-11-12：learner 完成 S03 Sparse Main Forward 核心实现并亲自运行 n34/n256；两套 Case 的冻结 Oracle 交叉核对和 Kernel O/LSE mismatch 均为 0，exit code 均为 0，raw-run 已归档。S03 Correctness Checkpoint 成立；性能、编译布局/资源和真实 C03 producer 集成仍未验证，active task 不变，不自动进入 S04。
2026-11-12 当日收口：S03 错误复盘及 R1–R8 复习题已入 Git；C04 task_plan、Learner Notes、findings、progress 和 S03 历史 Handoff 已同步。下次先短闭卷复习，再讨论 S04 的 B>1 / 真实 C03 producer 最小验证；**今日不激活 S04**。旧 S03 Handoff 仅供恢复实现合同，不得重做脚手架。
2026-11-13：learner 完成间隔复习 R1/R3/R4：R1 语义正确，R3 首答看错后自我确认理解并要求放行，R4 关于非法 Token Score=0 和全 -inf Padding 行 NaN 的解释无提示正确。按用户“开始”要求正式进入 S04 设计，active task 更新为 S04_START_CARD；尚未新增 Kernel/Host 修改或 GPU 运行。
2026-11-13：S04 Case E/F correctness stdout 通过，Codex Local 已只读核验原始 raw-run 完备但尚未推送；learner 授权并完成 S05 Stage A Benchmark Host 工程准备和最小修复，静态审查 PASS。N1024 Preflight 两次 raw-run 已推送，首次 exit139/native crash 根因未知，第二次 exit0，Index/Selection/Main frozen parity 和 Dense Flash GQA 正确性通过；允许尝试一次 N4096 Stage A，若再次 native crash 停止重试。不能从 N1024 Preflight 推断 Graph/Cache/性能已通过；Stage B 和 C04 Chapter Gate pending。
2026-11-13：N4096 Stage A 原始证据 已在 Git commit `3ca58344` 归档：exit0、2160 raw samples、Correctness/Graph Smoke PASS。性能 Review 对原始样本重算发现 Main 跨轮显著漂移且首轮 GPU P5/SM960MHz，Dense/Joint 差距约3.3% 尚不足宣称稳态端到端加速；暂停 Stage B，最小修复为全局 GPU steady-state warmup 后复测 N4096 一次。详见 [S05 Stage A Performance Review](courses/phase3/C04/S05_STAGE_A_PERFORMANCE_REVIEW.md)。
2026-11-13 10s 复测 Review：新增 2.5s/10s prewarm 证据已归档；10s 使首轮脱离 P5，但 Main Normal Hot 轮间 793/877/741us，且 Joint Single Graph 第二轮内部样本有突发时延阶跃。下一步仅作固定组顺序对照一次；不再继续堆预热时长，性能 Gate、Stage B、Chapter Gate 均 pending。详见 [10s Review](courses/phase3/C04/S05_STAGE_A_10S_PREWARM_REVIEW.md)。
2026-11-13 固定顺序对照 Review：run commit `f359117` 归档，代码将 18 unit 三轮顺序固定，Main Normal Hot 的三轮中位数收敛至 758/747/789us；Joint Graph 中位数稳定在约 1.30–1.33ms，但 Dense Normal 第一轮发生组内时延阶跃。停止预热/反序诊断的重复复测，建议由 learner 确认后转入 Stage B 探索性规模扫描（Single Graph 优先对照、Normal 保留诊断），不宣布 C04 Gate；细节见 [Fixed-order Review](courses/phase3/C04/S05_STAGE_A_FIXED_ORDER_REVIEW.md)。
2026-11-13 一键实验入口与聚焦配对基准：根据 learner 要求，将原 `run_stage_a_and_push.sh` 完善为运行前后 pull、仅本次 raw evidence 自动 commit/push、失败也保留现场的入口，默认调用新 `benchmark_paired.py`。该程序以相同 N4096/Ksel8 数据、Flash GQA 与真实 Full Joint 做交替 ABBA/BAAB 的 Single-Call Graph 重复回放配对测量；不改变 learner-owned Kernel/Reference。新增工作仅完成源码/文档提交，尚无本新实验 GPU 结果；当前不授权自动关闭 S05/Chapter Gate 或启动 Stage B。详见 [一键与配对协议](../../runs/p3_c04_s05_performance/ONE_CLICK_AND_PAIRED_PROTOCOL.md)。
2026-11-13 单对象独立进程基线调整：learner 认为单进程18-unit/ABBA不适合作为第一层干净基线，明确要求 Main、Dense、Joint 每个对象独立 Python/CUDA context 并各自预热。已创建 `benchmark_isolated.py`、`benchmark_isolated_suite.py` 并把一键 Shell 默认设为 `n4096_isolated`：pull→源码校验→3子进程→本轮独立证据→pull/commit/push。未 GPU 执行，须先由 learner 运行并 Review；Stage B/C 执行顺序、N8192 风险及未完成项目详见 [Stage B/C Audit](courses/phase3/C04/S05_STAGE_B_C_EXECUTION_AUDIT.md)。本轮入口 [S05 Isolated Start Card](courses/phase3/C04/S05_ISOLATED_START_CARD.md)。
2026-11-13 参数化单配置 Harness：根据 learner 复审取消强制 B0-R 跨运行重复；`benchmark_isolated.py`、`benchmark_isolated_suite.py` 已统一支持 `--n 1024/4096/8192 --k-sel 8/32` 与 `--objects` 选择，三/五个对象分别独立 Python/CUDA 进程，仅测自身 Hot Graph。N8192 要先 `--smoke-only` 再人工审查并 `--acknowledge-large-n`；每次只做一个配置，不自动重复或跑全矩阵。默认入口仍为 `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh`，未 GPU 实跑；协议见 [Isolated Protocol](../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。
2026-11-13 B0 独立进程首次 GPU 实测 Review：learner 已运行默认一键 Shell 并自动归档 `stage_a_20261113_220228_isolated_9yzrZM`，Main/Dense/Joint 分别独立进程10秒同对象预热、3×20样本、Correctness/Graph PASS，三轮中位数分别约862/1379/1356us；轮间分别约2.5%/0.5%/1.8%。全部样本可见各对象轮首系统性偏快，依原原则作为探索性基线而非确定的1.7% Joint 加速证据。下一步建议 N1024/K8 五对象独立测量，不强制重跑 B0；[B0 Review](courses/phase3/C04/S05_B0_ISOLATED_REVIEW.md)。Stage B/Chapter Gate 尚未执行或关闭。
2026-11-13 Stage B N1024/K8 五对象实测 Review：N1024/K8 新归档 `stage_a_20261113_222720_isolated_EOSO5r` 五进程Correctness/Graph及300 raw Event PASS，Index/Selection/Main/Joint/Dense中位数24/11/189/229/109us；Index、Joint原始数据有轮间及组内阶跃，因此保留性能不确定性。已观察到N1024 Joint显著慢于Dense，而N4096接近持平；下一步仅补N4096/K8 Index和Selection，避免无意义复测；见 [Stage B N1024 Review](courses/phase3/C04/S05_B1_N1024_K8_REVIEW.md)。
2026-11-13 Stage B K8 Scaling 五对象补齐：N4096/K8 新归档 `stage_a_20261113_223740_isolated_rfcHWj` 完成独立Index+Selection，correctness/Graph以及120 raw Event PASS，中位分别326/125µs；与N1024/K8的Index24/Selection11µs对照，Index增长13.40×，Selection11.24×，明显快于Main的4.57×增长，而Dense增长12.70×。数据有时钟波动/Index组内阶跃，保留探索性限定。按learner规则不再重复K8，下一轮N1024/K32五对象；[Review](courses/phase3/C04/S05_B2_N4096_K8_INDEX_SELECTION_REVIEW.md)。
2026-11-13 Stage B N1024/Ksel32 五对象 Review：已归档 `stage_a_20261113_225207_isolated_VxSQhB`，五进程正确性/Graph和300 raw GPU Event PASS。N1024支持密度因Ksel8→32 从22.15%升至74.24%，Main中位188.55→618.04us，Joint229.07→672.31us，Dense约105.57us；Index第三轮波动保留。数据只用于探索性趋势，不声明等语义或精确加速；下一轮N4096/K32五对象。详见 [K32 N1024 Review](courses/phase3/C04/S05_B3_N1024_K32_REVIEW.md)。
2026-11-13 Stage B四配置Scaling完成：N4096/K32新增 `stage_a_20261113_230137_isolated_hTyJQb` 五独立进程正确性/Graph和300 raw GPU Event PASS，Index/Selection/Main/Joint/Dense中位约328/441/3053/3903/1435us，因果支持密度23.11%，Ksel32下Joint耗时约Dense2.72倍；Index仍有组内变化。结合已审查的N1024/4096×K8/32四配置与五段成本，下一步N8192/K8 `--smoke-only`，人工审查后方可正式计时；[Review](courses/phase3/C04/S05_B4_N4096_K32_REVIEW.md)。
2026-11-13 N8192/K8 Smoke Review：新run `stage_a_20261113_230843_isolated_EiBYHg`（执行Git32763a3）五独立进程Smoke-only、正确性/Graph与资源PASS，PyTorch peak reserved最高286MiB、Graph后剩余GPU显存至少约14.59GiB、稀疏有效支持密度2.920%；无性能样本。经Review仅放行N8192/K8正式Hot Graph计时，下一命令 `run_stage_a_and_push.sh --n 8192 --k-sel 8 --objects index,selection,main,joint,dense --acknowledge-large-n`；N8192/K32另需Smoke。详见 [Smoke Review](courses/phase3/C04/S05_B5_N8192_K8_SMOKE_REVIEW.md)。
2026-11-13 N8192/K8 正式 Hot GPU Benchmark：用户正式运行 `stage_a_20261113_231843_isolated_zsMGin`（执行sha9b53378），五进程correctness/Graph PASS、300 raw Event，Index/Selection/Main/Joint/Dense中位1344.7/550.7/1839.3/3834.9/5464.3us。Joint/Dense GPU时长比约0.702、Dense/Joint≈1.425×，N8192/K8首次显著受益；仅当前不同Support路径Hot Graph摊销成本对比，未锁频。Stage B下一项N8192/K32 Smoke-only，Stage C/Chapter Gate仍pending。详见 [N8192/K8 Benchmark Review](courses/phase3/C04/S05_B6_N8192_K8_BENCHMARK_REVIEW.md)。
2026-11-13 N8192/K32 Smoke-only Review：新run `stage_a_20261113_232714_isolated_n3REWA`（执行git bcce238）五进程Correctness/Graph/资源Smoke PASS，Index/Selection/Main/Joint/Dense PyTorch peak reserved=184/230/226/226/286MiB，支持密度11.94%，无性能样本；Git第4步SSH代理断开后learner已手动提交本轮目录。经Review放行N8192/K32正式性能测量，不加smoke-only，带acknowledge-large-n；[Smoke Review](courses/phase3/C04/S05_B7_N8192_K32_SMOKE_REVIEW.md)。
2026-11-13 六配置Stage B全部完成、准备Stage C：最后一轮N8192/K32正式Run `stage_a_20261113_233716_isolated_2PWfcN` 已归档并Review，Index/Selection/Main/Joint/Dense≈1341/1931/6610/10078/5480µs；K8相同N的Joint≈3835µs、Dense≈5464µs。6×5对象Scaling齐全；[B8 Review](courses/phase3/C04/S05_B8_N8192_K32_BENCHMARK_REVIEW.md)。下一轮不跑GPU，先学习理论Dense/Main/Joint FLOPs边界与实际差异，再设计Stage C小样本IR/资源分析；Chapter Gate pending。
2026-11-13 六Case理论运算量及Headroom建模：应learner要求已按真实Index全N² Dot、Selection逐轮Top-k规约、Main16×16×64双Dot和GQA G=8、六配置原始Metadata与GPU timing推导逻辑FLOPs和当前Tile名义Dot。N8192/K8 Main有效34.24×理论算术削减但Joint名义Dot参考8.03×、实测1.425×；N8192/K32对应8.38×/3.28×/0.544×。结果含六配置精确计算报告、6×29列CSV和stdlib模型脚本，见 [Theory & Headroom](courses/phase3/C04/S05_THEORETICAL_WORK_AND_HEADROOM.md)。Learner理论模型Review pending、Stage C ready_not_active、C04 Gate pending。
Phase 2 历史动作与证据留在 C06 progress/findings 和 Router 调查笔记；C04 的详细决策与证据边界见 C04 findings/progress。

## 已确认路线与当前位置

2026-11-18 learner 确认重构未来路线：P3-C05 → C06 → P3 Gate → P4 Inference & State Management → P5 Full Algorithm Execution & Training → P6 Execution Systems & Runtime → P7 Distributed Systems & Co-design。正式课程、章顺序、验收范围和旧编号映射以 [AI_INFRA_CURRICULUM](../learning/AI_INFRA_CURRICULUM.md) 为唯一真源；[长期路线](../learning/LONG_TERM_ROADMAP.md) 仅导航。C04 已通过；2026-11-19 C05 已备课，当前仍在章间，未授权启动或修改 core。各 Phase 不按旧编号激活。此前路线和逐次学习状态见基准 commit dbe2d49 及下列历史证据。

正式模型回访 R：P3-C06 后先测成本，可承受即做，否则 P5-C02 后于 P5-C03 执行；[P2→P3 交接](../learning/P2_TRAINING_TO_P3_PLAN.md)。独立训练工程可提前实践并以证据抵扣，不改变主线 active 状态。共享双卡 A6000 已验证登录和设备，每轮须检查环境、占用与拓扑。

- 已关闭 P3-C01：[Handoff](courses/phase3/C01/HANDOFF.md)
- 已关闭 P3-C02：[Handoff](courses/phase3/C02/HANDOFF.md)
- 已关闭 P3-C03：[Handoff](courses/phase3/C03/HANDOFF.md)
- 已关闭 P3-C04：[Handoff](courses/phase3/C04/HANDOFF.md)（已关闭章历史交接；新章启动入口见 C05 S01 Start Card）

## 已有证据：不要重新从头排查

| 范围 | 已有结果 / 边界 |
|---|---|
| P1 | support、masked/gathered Main、fixed-selection backward 已冻结；透明 Reference 非性能目标 |
| P3-C04（Gate PASS） | learner-owned group-fused Sparse Main；S03 n34/G2、n256/G8 fixed-support O/LSE parity，S04 真实 C03 producer 与 full-support 对照通过，S05 六组规模/稀疏度基准与 NCU/IR/SASS 证据已复盘；仅限测试合同，未验证结构性优化、训练集成与 GPU backward。详见 [C04 Handoff](courses/phase3/C04/HANDOFF.md) |
| C01–C05 | Index/Selection、routing KL detach/ownership、FULL/SPARSE mode、one-layer exact resume 已闭环 |
| C06-A/B1 | 固定语料与划分、Dense baseline、共同 Main anchor、可选单层替换和 optimizer ownership |
| B2/B2.5 | FULL-only 训练及 frozen-Main、LR、seed、FP32 replay、fixed batch、rotating microbatch 调查收束 |
| C06-C | layer0/1 历史 paired audit、单层逐节点传播、token/cohort、BF16 margin 和 mass-Oracle |
| support policy | block morphology、recency ranking、forced/unforced 反事实已完成；boundary 效应真实，当前离线均值偏向 unforced |
| C07 | 两层四状态、真实切换、schedule 与 population interaction 已完成；同步为当前默认，无 support 级联证据 |

重要读数与解释：

- formal fixed32 的 KL 平台约 0.205；rotating 4×8 full-pool 末窗口均值 0.2047953，
  formal 1× 为 0.2047993。未证明唯一根因是 didx=16，也不以 KL 趋零为进入下一阶段的门槛。
- layer1-50k 已审计 83,616 个 sparse-active prediction positions 与 58 个方向冲突翻转。
  扰动传至 logits，但幅度和 NLL 后果弱耦合；不能解释成“差异消失”。
- BF16 对 KL 平台的嫌疑已被固定权重 FP32 Index replay 明显削弱；但对低-margin top-1 离散
  跳变仍是强嫌疑机制。完整 FP32 logits 反事实尚未完成，不能写成唯一根因。
- Router/Oracle mean Coverage 为 0.957631 / 0.962351；non-local block 一致率 94.449%。
  58 个 odd flips 中 16 个 support mismatch 已重放；mass-Oracle 不是 NTP-loss 上界。
- C07 population audit 覆盖7 checkpoints×4 held-out batches；layer1 support changed-row rate
  0.228%–0.488%，logit interaction/FF RMS 1.068%–1.454%，同步 SS 的同权重 accuracy gap 近零。
- 核心证据主要来自两层模型末层干预，不能代表多层反馈或长上下文能力。

证据正文：[Router 调查笔记](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。
C06-C 数据：`runs/c06_c_historical_paired_audit/`。
非 checkpoint 运行日志从本次 P3-C02 收口起纳入 Git；`.pt/.pth` checkpoint 仍是明确排除的本地实验产物。任何产物都只有在对应 commit 成功推送并从远端核验后才算远程备份。
C06 真实文本训练、路由诊断、配置、分析脚本与 71-test 回归基线已保存于
commit `be81a97`；该提交本身早于 C06 closure，当前关闭结论由后续本地文档与实验产物记录，
且当时本地 runs/checkpoint 未进入 Git。本次 P3-C02 收口已开始跟踪非 checkpoint Run；`.pt/.pth` 训练权重仍明确排除。课程和旧动态状态冻结于 `4e4858e`；两个提交均已推送到
`origin/learn/phase2`。

## P3-C01 已关闭：CS149 引导式学习与 GPU 证据

Gate P2 review 已通过：完整回归 `77 passed`，C01–C07 的 semantic、gradient/state、单层功能与
两层 interaction evidence 均有 owner。稳定交接入口为
[Gate P2 handoff](courses/phase2/GATE_P2/HANDOFF.md)。

P3-C01 的 S01–S09 已覆盖 Work/Span、调度、Coalescing、Warp/SM、Reduction/Scan、Fusion 与资源取舍、CUDA Event/CPU Wall Time、Profiler 与端到端账本。学习难点和实测整理见 [C01 Learner Notes](../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)，章节关闭入口为 [C01 HANDOFF](courses/phase3/C01/HANDOFF.md)。

2026-10-31 在 RTX A4000 上完成 128 MiB FP32 连续/stride32 读取对照；2026-11-01 从 raw run `20261031_215115_6701` 独立复核 correctness、30 个 CUDA Event 样本、L1 sectors/request、L1 hit、L2 sectors 与 DRAM bytes。实测说明 stride32 的 L1 sectors/request 为连续版 8×，但本配置中的 L1 复用使 L2/DRAM 读流量基本相同，warm-run Event 中位数仅约 `1.0131×`。详细证据见 [P3-C01 coalescing evidence](../../evidence/p3_c01_coalescing_ncu.md)。

C01 Gate 已经 learner 确认关闭。跨周独立保持、完整 kernel 从零实现和 attention K/V 布局下的同类 cache 复用均未被本章证明；这些边界已保留到后续自然消费者。C02 已于 2026-11-01 获 learner 授权激活；此处保留 C01 Gate 的原有证据边界。

Phase 2 source/config/tests/scripts/docs 已由 `2371cda` 提交，P2 closure 快照由 `2f4f205` 记录；二者均已推送到 `origin/learn/phase2`（2026-10-30 远端已核实）。
`runs/`、checkpoints 的远程备份仍未验证；PDF exports 未含最新 Gate review，未纳入该次提交。

Legal non-local fault 不再阻塞 C06：paired task gap、自然 Router/Oracle mismatch 与
forced/unforced 合法反事实已回答当前敏感性问题。它只在未来需要校准更强 corruption severity
或真实切换结果与离线证据矛盾时重开。

Stage-100 endpoint audit 与重新从 step-20k 出发的 5-step trajectory 均已完成；C06 未启动
`+900` 并已关闭。逐 token loss、非切换层梯度、BF16 全反事实、fault、容量/参数化研究已在
C06 plan 中按重开条件登记，不是 C07 默认 backlog。

## 运行观察（2026-10-29 Gate review 快照）

进程检查未匹配到 `msa_lab.training`、C07 audit 或 queue 脚本；观察到三个 TensorBoard 服务：

- 6007：C06 layer0/layer1 历史训练。
- 6008：C06 paired audit、propagation、token effects。
- 6009：C07 FF/FS/SF/SS 与 sequential/control-tail trajectories。

这是进程快照，不是持续监控或 HTTP 可达性保证；使用前重新检查。
历史 0.1× decay run 无 final checkpoint，最后定期保存 step 290,000，
不要将其与正常安全停止的 run 混同。详细 run 状态见调查笔记及 C06 progress。

## 冻结、读取与交接

默认只读 correctness Oracle：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

C01–C05 已完成语义不因新路线重开。FA bridge 已完成算法初步理解；C02 已有已跟踪的
`partial_sum` correctness/TTGIR/PTX diagnostic、learner-owned Tail Mask、S03 两阶段 sum/raw run，以及由 `98f0c3e` 提交并远端核验的 S04 Dense FA2 Forward correctness raw run。S05 的完整编译产物、4/8-Warp 受控计时和 NCU 报告已由 `cab8171` 提交并远端核验；C02 Gate 已经 learner 确认通过，原始证据与范围见 [C02 HANDOFF](courses/phase3/C02/HANDOFF.md)。

正常读取：`AGENTS.md` → 本文件 → `docs/learning/COACHING_PROTOCOL.md` →
active task → 必要消费者；复杂工作再读取 active planning 三文件。
历史单层交接入口：`docs/course_context/courses/phase2/C06/HANDOFF.md`；Phase 2 总交接入口为
`docs/course_context/courses/phase2/GATE_P2/HANDOFF.md`。C06/C07 planning workspaces 已冻结。
长期偏好按需读取 learner profile，不预加载未来 task/acceptance。
只有真实 evidence 与 learner 确认后才关闭/激活章节。P3-C01/C02 已完成 Gate，见 [C02 HANDOFF](courses/phase3/C02/HANDOFF.md)；**P3-C03 已于 2026-11-10 learner Review 后 PASS**：S03 learner-owned Index、S04 Selection 正确性、S05 正式复测与 NCU 性能证据及其归因边界均有原始文件可回查，见 [C03 HANDOFF](courses/phase3/C03/HANDOFF.md)。此前 S04、S05、复测的独立工作分支由本次 PR 整合至 `learn/phase3`；**当时**仍在章间、尚未自动启动 C04。2026-11-11 C04 S01 已正式启动，2026-11-12 转入 S03；以本文件顶部 YAML 为当前状态。原 [S02→S03 交接](courses/phase3/C03/S02_S03_LOCAL_EXPERIMENT_HANDOFF.md) 只是历史脚手架记录，实际 Tile/Block 以 C03 findings 和 HANDOFF 为准。

## 已冻结 P3-C02 的历史细节（迁回原归档）

P3-C02 S01–S05 的逐实验详细执行结果和限制已保存于 [C02 TASK](courses/phase3/C02/TASK.md)、[C02 HANDOFF](courses/phase3/C02/HANDOFF.md)、[C02 Learner Notes](../learning/phase3/C02_LEARNER_NOTES.md) 以及原始 `runs/p3_c02_*/` 目录。此处不再复制大量历史运行记录，以免旧章节被误判为当前活跃任务。C02 Gate 已于 2026-11-05 learner 确认通过。
