# Current MSA Course State

```yaml
project: MSA-based AI Systems learning
repository: yza-thu-eiri/msa-lab
learning_branch: learn/phase2
hardware_target: RTX A4000 16GB / SM86
additional_hardware: shared dual RTX A6000 backend verified; per-run availability/topology preflight required
active_phase: P2
active_chapter: P2-C06
active_task: docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md
active_planning: docs/course_context/courses/phase2/C06/task_plan.md
current_checkpoint: single-layer attribution closed; legal fault and actual sparse switch pending
status: p2_c06_active
prepared_next_chapter: none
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
p2_c06_d: pending_design_and_execution
p2_c06_e1: pending_design_and_execution
forward_half: closed
flashattention_algorithm_bridge: complete_initial
```

本文件是动态学习状态的唯一真源，不承担逐次实验历史。课程批准不等于 chapter 完成。
历史动作与证据留在 C06 progress/findings 和 Router 调查笔记。

## 已确认路线与当前位置

2026-10-20 learner 确认渐进扩展路线，并授权课程与当前状态提交推送：

```text
P2 C01–C05 已完成
→ C06 单层诊断已收口，待合法 fault 与真实切换
→ C07 最小两层交互（规划中，未激活）
→ Gate P2
→ P3 GPU/kernel/IR/hybrid autograd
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

重要读数与解释：

- formal fixed32 的 KL 平台约 0.205；rotating 4×8 full-pool 末窗口均值 0.2047953，
  formal 1× 为 0.2047993。未证明唯一根因是 didx=16，也不以 KL 趋零为进入下一阶段的门槛。
- layer1-50k 已审计 83,616 个 sparse-active prediction positions 与 58 个方向冲突翻转。
  扰动传至 logits，但幅度和 NLL 后果弱耦合；不能解释成“差异消失”。
- Router/Oracle mean Coverage 为 0.957631 / 0.962351；non-local block 一致率 94.449%。
  58 个 odd flips 中 16 个 support mismatch 已重放；mass-Oracle 不是 NTP-loss 上界。
- 核心证据主要来自两层模型末层干预，不能代表多层反馈或长上下文能力。

证据正文：[Router 调查笔记](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。
C06-C 数据：`runs/c06_c_historical_paired_audit/`。
运行日志与 checkpoint 属于本地实验产物，不因代码上库就视为已远程备份。
C06 真实文本训练、路由诊断、配置、分析脚本与 71-test 回归基线已保存于
commit `be81a97`；这是可运行状态冻结，不表示 C06 已关闭，也不代表本地 runs/checkpoint
已进入 Git。课程和动态状态冻结于 `4e4858e`；两个提交均已推送到
`origin/learn/phase2`。

## 下一步：先设计，再采集，再共同分析

1. 合法 non-local fault：同 checkpoint、同 held-out；保持 local/causal/预算，
   记录 support 改变比例、Coverage 和 paired NTP。先冻结故障与判据。
2. C06-D：从 layer1 step-20k 保存状态设计 FULL/SPARSE 分叉；policy 改变作为显式干预，
   保留共同 Adam/RNG/data cursor，不关闭正常 exact-resume 检查。
3. 启动前确认 TensorBoard、同权重 FULL 低频诊断、独立 FULL control 与观察窗口。
   +100/+1k/+5k 是 review 节点，不是自动延长或自动关闭依据。
4. 实际切换证据与 Oracle 小型 correctness 核对后，由 learner 确认关闭 C06；
   然后才激活 C07。

本轮仅文档维护，不授权自动开训练、做 fault 或重开容量/参数化研究。

## 运行观察（2026-10-20 文档上库时快照）

进程检查未匹配到 `msa_lab.training` 或 audit 脚本进程；观察到两个 TensorBoard 服务进程：

- 6007：layer0/layer1 历史训练。
- 6008：paired audit、propagation、token effects。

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
交接入口：`docs/course_context/courses/phase2/C06/HANDOFF.md`。
长期偏好按需读取 learner profile，不预加载未来 task/acceptance。
只有真实 evidence 与 learner 确认后才关闭/激活章节。
