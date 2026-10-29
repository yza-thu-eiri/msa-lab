# Current MSA Course State

```yaml
project: MSA-based AI Systems learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
additional_hardware: shared dual RTX A6000 backend verified; per-run availability/topology preflight required
active_phase: P2
active_chapter: GATE-P2
active_task: docs/course_context/courses/phase2/GATE_P2/HANDOFF.md
active_planning: none
current_checkpoint: Gate P2 passed; Phase 2 evidence and P3 handoff frozen
status: p2_complete_awaiting_p3_activation
prepared_next_chapter: P3-C01 planned_not_active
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
→ Gate P2 已通过（当前交接点）
→ P3 GPU/kernel/IR/hybrid autograd（P3-C01 待显式激活）
→ P4 sparse metadata/backward/task graph/受限 runtime
→ P5 推理系统与双卡
```

四层传播、FULL/SPARSE 续训与完整 no-warmup 从 P2 硬门槛迁到正式回访 R：
P3-C06 后测完整训练成本，可承受即做，否则 P4-C02 后做，不得无声延期。
P3/P4/P5 尚未激活，无 future chapter 空 planning。共享双卡 A6000 登录与设备已验证；
每次使用仍须检查占用、P2P/NVLink 拓扑和项目环境，不改写既有 A4000 证据边界。

- 跨阶段导航：[长期路线](../learning/LONG_TERM_ROADMAP.md)
- 详细课程与取舍：[AI Infra 课程](../learning/AI_INFRA_CURRICULUM.md)
- P2 合同：[Phase 2](../learning/PHASE2_CODE_TASKS.md)
- 下一实验与回访合同：[P2→P3 交接](../learning/P2_TRAINING_TO_P3_PLAN.md)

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
运行日志与 checkpoint 属于本地实验产物，不因源码已有本地 commit 就视为已远程备份。
C06 真实文本训练、路由诊断、配置、分析脚本与 71-test 回归基线已保存于
commit `be81a97`；该提交本身早于 C06 closure，当前关闭结论由后续本地文档与实验产物记录，
且本地 runs/checkpoint 未进入 Git。课程和旧动态状态冻结于 `4e4858e`；两个提交均已推送到
`origin/learn/phase2`。

## 下一步：显式激活 P3-C01

Gate P2 review 已通过：完整回归 `77 passed`，C01–C07 的 semantic、gradient/state、单层功能与
两层 interaction evidence 均有 owner。稳定交接入口为
[Gate P2 handoff](courses/phase2/GATE_P2/HANDOFF.md)。

P3-C01 只在 learner 确认后激活。其第一个问题是“为什么算法少算，当前 Reference 却不一定更快？”：
建立 SM/warp、register/shared/global memory、launch、带宽与 profiler 的最小硬件心智模型，测量现有
Reference 的真实执行边界。它不重开 Router 拟合，不先写完整 sparse kernel，也不把 Python wall time
当成算法性能结论。

Phase 2 source/config/tests/scripts/docs 已保存在本地 closure commit `2371cda`。该 commit 尚未 push；
runs/checkpoints 仍是本地产物，未验证远程备份。PDF exports 因尚未重渲染 Gate review 而未纳入提交。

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

C01–C05 已完成语义不因新路线重开。FA bridge 已完成算法初步理解，
尚无 Triton/CUDA implementation/performance evidence。

正常读取：`AGENTS.md` → 本文件 → `docs/learning/COACHING_PROTOCOL.md` →
active task → 必要消费者；复杂工作再读取 active planning 三文件。
历史单层交接入口：`docs/course_context/courses/phase2/C06/HANDOFF.md`；Phase 2 总交接入口为
`docs/course_context/courses/phase2/GATE_P2/HANDOFF.md`。C06/C07 planning workspaces 已冻结。
长期偏好按需读取 learner profile，不预加载未来 task/acceptance。
只有真实 evidence 与 learner 确认后才关闭/激活章节。
