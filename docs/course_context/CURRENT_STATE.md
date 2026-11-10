# Current MSA Course State

```yaml
project: MSA-based AI Systems learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase3
hardware_target: RTX A4000 16GB / SM86
additional_hardware: shared dual RTX A6000 backend verified; per-run availability/topology preflight required
active_phase: P3
active_chapter: P3-C03
active_task: docs/course_context/courses/phase3/C03/TASK.md
active_planning: docs/course_context/courses/phase3/C03/
current_checkpoint: P3-C03 S03 Index BlockMax correctness、S04 Selection correctness review 与 S05 performance/profiler evidence 均已完成并远端归档；C03 Gate 尚待 learner 复核与明确确认
status: p3_c03_s05_evidence_complete_gate_pending
prepared_next_chapter: P3-C04 planned_not_active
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
p3_c03: in_progress
forward_half: closed
flashattention_algorithm_bridge: complete_initial
```

本文件是动态学习状态的唯一真源，不承担逐次实验历史。课程批准不等于 chapter 完成。
历史动作与证据留在 C06 progress/findings 和 Router 调查笔记。

## 已确认路线与当前位置

2026-10-20 learner 确认渐进扩展路线，并授权课程与当前状态提交推送：

```text
P2 C01–C05 已完成
→ C06 单层诊断与真实切换已完成；深入入口按条件重开
→ C07 最小两层交互已完成
→ Gate P2 已通过（冻结交接点）
→ P3-C01 CS149 引导式并行计算与 GPU 执行（Gate 已通过，证据已复核）
→ P3-C02 Triton Program/Tile、Reduction 与 Dense FA2 Forward（S01–S05 与 Gate 已完成，交接冻结）
→ P3-C03 Index score→causal BlockMax→Selection 成本链（S03–S05 工程证据已完成，Gate 待 learner 复核）
→ P3-C04–C06 Sparse Main、GQA 复用与 hybrid autograd（尚未启动）
→ P4 sparse metadata/backward/task graph/受限 runtime
→ P5 推理系统与双卡
```

四层传播、FULL/SPARSE 续训与完整 no-warmup 从 P2 硬门槛迁到正式回访 R：
P3-C06 后测完整训练成本，可承受即做，否则 P4-C02 后做，不得无声延期。
P3-C01 理论、本地 GPU 实践和 Gate 已完成并复核；2026-11-01 learner 明确授权开始 P3-C02，S01 已完成 Program/Tile 执行模型、learner-run `partial_sum` 数值核对与 TTGIR/PTX 核心路径解释，S02 已完成 learner-owned Tail Mask Kernel 与 PyTorch exact parity，S03 已完成 learner-owned 两阶段 sum 与六个边界形状回归。S01–S03 raw run 已纳入版本管理；S03 收口提交 `d50235a` 已推送并从远端核验。2026-11-03 learner 起初接受 S04-A 隔离 LSE / S04-B 完整 Forward 的拆分，看到实际接口后明确改为从 `Q/K/V` 开始实现一个完整最小 Dense FA2 Forward；隔离 LSE 脚本保留为可选诊断，不再是前置实现关卡。2026-11-04 learner 已完成核心 Dense FA2 Forward；A4000 raw run 覆盖基线、五个边界形状和 late-max 重标定稳定性，O/LSE 均与独立 PyTorch Reference 对齐，S04 correctness 因而收口。2026-11-05 S05 已取得 4/8-Warp 编译资源、受控 correctness/timing 与定向 NCU 原始证据，并完成第一次引导式机制归因；C02 Gate 于 2026-11-05 完成复盘并由 learner 确认通过。P3-C03 S03 Index、S04 Selection 与 S05 performance/profiler 工程证据现已完成；C03 Gate 等待 learner 复核，C04–C06/P4/P5 尚未激活。共享双卡 A6000 登录与设备已验证；
每次使用仍须检查占用、P2P/NVLink 拓扑和项目环境，不改写既有 A4000 证据边界。

- 跨阶段导航：[长期路线](../learning/LONG_TERM_ROADMAP.md)
- 详细课程与取舍：[AI Infra 课程](../learning/AI_INFRA_CURRICULUM.md)
- P2 合同：[Phase 2](../learning/PHASE2_CODE_TASKS.md)
- 下一实验与回访合同：[P2→P3 交接](../learning/P2_TRAINING_TO_P3_PLAN.md)
- 已关闭的 P3-C01：[Gate 与章节交接](courses/phase3/C01/HANDOFF.md) · [联合章节总结](../learning/phase3/C01_CS149_GUIDED/06_CHAPTER_REVIEW.md)
- **已关闭的 P3-C02**：[Gate 与交接](courses/phase3/C02/HANDOFF.md) · [联合章节复习](../learning/phase3/C02_CHAPTER_REVIEW.md)
- **当前 P3-C03 任务**：[Index BlockMax GPU 与 Selection 成本](courses/phase3/C03/TASK.md)

## 已有证据：不要重新从头排查

| 范围 | 已有结果 / 边界 |
|---|---|
| P1 | support、masked/gathered Main、fixed-selection backward 已冻结；透明 Reference 非性能目标 |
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
只有真实 evidence 与 learner 确认后才关闭/激活章节；P3-C01/C02 已完成 Gate，C02 收口与复习入口见 [C02 HANDOFF](courses/phase3/C02/HANDOFF.md) 和 [C02 CHAPTER REVIEW](../learning/phase3/C02_CHAPTER_REVIEW.md)。**P3-C03 S03–S05 工程证据已完成**：learner-owned Index BlockMax 已完成 A4000 correctness；Selection 在同一 Midx 上与冻结 P2 Oracle 精确一致；Index、Selection、Joint 与 P2 Reference 已取得受控 CUDA Event、Host wall、CUDA Graph 交叉验证和定向 NCU 证据。S04 最终提交为 `66e0c15`，S05 在其后继提交 `a7f7058` 上完成。详细证据见 [C03 progress](courses/phase3/C03/progress.md) 与 [S05 Local Review](courses/phase3/C03/S05_LOCAL_CODEX_REVIEW.md)。C03 Gate 仍待 learner 阅读原始证据、完成机制复核并明确确认；不得据此提前启动 C04。原 [S02→S03 交接](courses/phase3/C03/S02_S03_LOCAL_EXPERIMENT_HANDOFF.md) 为历史脚手架记录，实际 Tile/Block 设计以 C03 findings 为准。隔离 `X -> LSE` 仍只是 C02 的历史可选诊断。

## P3-C02 现行教学检查点（2026-11-01）

用户于 C01 Gate 和联合总结完成后明确授权开始 C02。章节目标是将 CUDA 的执行/访存模型迁移到 Triton 的 Program Instance/Tile、mask、reduction、online softmax 与编译/性能观测；[C02 TASK](courses/phase3/C02/TASK.md) 是唯一任务合同。

**S01 已收口**：learner 亲自在 RTX A4000 上运行 256 个 FP32、`grid=(1,)`、`BLOCK=256`、`num_warps=4` 的 `partial_sum`，raw run `20261101_151553` 记录 exit code 0、Kernel/PyTorch 均为 `32640.0`，并保存完整 TTGIR/PTX。随后从零补足 IR/PTX 阅读基础，沿真实原文解释 pointer/type、blocked layout、`tt.reduce`、线程地址计算、warp butterfly、shared-memory 跨 warp 交接、barrier、predicate 与最终写回；学习记录见 [C02 learner notes](../learning/phase3/C02_LEARNER_NOTES.md)。该单配置 diagnostic 不是 S03/S05 Gate、性能或 SASS 证据；raw run 已纳入本次非 checkpoint Run 版本管理，远端备份以本次 push 后核验为准。

**S02 已收口**：learner 亲手实现 `N=300`、`BLOCK=256`、`grid=(2,)`、`num_warps=4` 的 `y[i] = x[i] + 1` Kernel。Program 0 拥有 `0..255`，Program 1 的 `256..299` 有效、`300..511` 为 212 个无效逻辑位置；同一逐位置 mask 分别保护 load 与 store，`other` 只提供无效 load 槽位的逻辑值。raw run `20261101_202413` 在 A4000 上 exit 0，完整 `x=0..299`、Kernel/Reference=`1..300`、逐元素全 True、无 mismatch、max error 0；launcher 有一条非阻塞 `_POSIX_C_SOURCE` 重定义 warning。正确输出与同步无报错不能单独直接观测越界地址未访问，保护结论还依赖源码中 load/store mask 的语义；未做 sanitizer/canary、S02 TTGIR/PTX、其他形状或性能。

**S03 已收口**：learner 亲手实现第一阶段 `x -> partial[pid]` 与第二阶段单 CTA `partial -> result[0]`，明确不同 CTA 不直接写同一地址、第二阶段按 `num_partials` 而非原始 `N` Mask，并区分 `BLOCK: tl.constexpr` 的固定形状与运行时有效长度。A4000 raw run `20261101_215954`、`20261101_222302`、`20261101_223353` 均 exit 0；最终回归覆盖 `N=1/256/257/300/512/513`，完整打印的 partial/result 与 PyTorch Reference 一致、`matches=True`。证据只覆盖最多 3 个 partial、FP32 sum、固定 256/4-Warp；没有证明多轮归约、max、不同布局、性能或新 IR/PTX。源码、raw run 与学习记录已由 `d50235a` 推送并远端核验。

**S04 已收口**：learner 亲自完成完整最小 Dense FA2 Forward 的二维 stride 寻址、Query/Key Mask、分块 QK、FP32 `m/l/acc`、跨 Tile 重标定、O/LSE 写回；Q/K/V 与 O 使用 FP16，在线状态与 LSE 使用 FP32。A4000 raw run `20261104_185832` 验证初始 `Q[32,64]`、`K[70,64]`、`V[70,32]`；`20261104_190559` 覆盖 `(Q rows,K/V rows)=(1,1)/(16,32)/(17,33)/(32,70)/(33,65)`；`20261104_190945` 额外构造后续 Tile 最大值从 `-1000 -> 0 -> 1000` 的 late-max case，验证旧状态重标定。三次均 exit 0，所有 O/LSE mismatch count 为 0。

**S05 已收口并远端归档**：小输入 4/8-Warp 编译 run `20261104_201547` / `20261104_230550` 保存完整 TTGIR/PTX/SASS 与资源信息；大输入 run `20261105_121924` 在固定逻辑 Tile 下验证两配置 O/LSE 均正确且彼此一致，并以 50 组原始 CUDA Event 样本测得中位数 `0.0362664 / 0.0503480 ms`（8/4=`1.3883`）。定向 NCU run `ncu_20261105_122725` 显示 8-Warp occupancy/issue opportunity 提高，但 warp-level executed instructions 增加 `77.18%`，short-scoreboard、barrier 与 MIO-throttle 等待同时增加，支持“额外物理工作与片上协同成本超过并行收益”的归因；DRAM 数据量近似不变且远未饱和。learner 已在引导下亲自查找并解释主要原始指标，但这只是第一次完整阅读，不证明以后能无提示独立复现全部 NCU 排查。S05 文档与完整 raw runs 已由 `cab8171` 推送并从远端核验；2026-11-05 C02 Gate 完成复盘并确认通过，详见 [C02 HANDOFF](courses/phase3/C02/HANDOFF.md)。
