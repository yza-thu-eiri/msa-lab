# C06 Handoff — 单层诊断到多层课程（closed 2026-10-23）

## Current position

动态状态读取 `docs/course_context/CURRENT_STATE.md`。本文件保存交接入口；
课程修订合同见 `docs/learning/P2_TRAINING_TO_P3_PLAN.md`。

C06-C 已有层位置对照、逐节点传播、83,616 个 token、58 个异常翻转、mass-Oracle 以及
forced/unforced 审计。不要从 B2.5 或 Coverage 设计重新开始。调查笔记第 15–22 节是证据入口。
Router/Oracle 平均 Coverage 为 0.957631/0.962351，不代表 NTP 能力上界。
C06-D 的真实单层切换、endpoint paired audit 与 5-step support trajectory 已完成并由 learner
review；未观察到阻塞性病态，C06 已关闭。legal fault 已因判别问题被现有 paired、Oracle 与
forced/unforced 证据覆盖而降为可选 stress probe。新 C07 只负责最小两层交互和 SS 短续训。
四层与完整 no-warmup 在高效 backend 后正式回访，不再阻塞 Gate P2。
正式跨阶段课程见 `docs/learning/AI_INFRA_CURRICULUM.md`。

## Frozen evidence

- Tiny Shakespeare source is pinned by SHA-256; character vocabulary size is 65.
- The fixed 90/10 split yields 1,003,854 train tokens and 111,540 validation tokens. Evaluation scans
  111,488 non-overlapping held-out label tokens with token-weighted loss.
- Dense training reached step 320,716. The lowest logged validation loss was `1.630521` at step 27,200;
  the later step-320,700 point had train/validation losses `1.059066 / 1.958195`, showing overfit.
- Dense and MSA construction share an exact seeded Dense anchor for all compatible tensors. MSA only
  adds Index projections; candidate layer position does not alter their deterministic initialization.
- Before optimization, one-layer MSA in FULL mode matches Dense logits. Main/Index optimizer groups are
  disjoint and exhaustive, with separate learning-rate, gradient-norm and clipping observability.
- 历史 B2.5 focused config/training verification passed 22 tests; the full repository suite passed 69
  tests before the evidence freeze. 2026-10-20 上库前的当前完整回归为 71 passed。
- B2 joint training stopped safely at step 138,900. Frozen-Main B2.5 `1×` stopped at step 84,509;
  the `10×` repeated-batch probe stopped at step 245,550 after exposing train/held-out KL separation.

## Fair-comparison rules

Direct Dense/MSA or layer-position comparisons must share corpus/split, sampled-window provenance,
initial Dense anchor, batch/sequence shape, Main optimizer settings, compute budget and evaluation grid.
Only the named treatment may differ. If validation-based early stopping is used, predeclare one rule
and apply it to every arm; do not compare the post-hoc best point of one arm against the final point of
another. CUDA bf16 runs provide controlled data provenance, not bitwise-identical arithmetic.

Random-initialization replacement and trained Dense checkpoint -> MSA transfer are separate questions.
可选 CPT 保留为研究专题；回访 R 的 no-warmup 对照使用共同随机 anchor。

## 下一次工作的入口

历史训练与审计产物保存在：

```text
run:         runs/c06_b25_frozen_main_lr_sweep/
note:        docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md
TensorBoard: http://127.0.0.1:6007/
paired audit: runs/c06_c_historical_paired_audit/
audit TensorBoard: http://127.0.0.1:6008/
```

先读 task plan 顶部 closure 与“条件性重开入口”。FULL/SPARSE 各 100 step 和 5-step trajectory
已经完成；不得自动准备 `+900`，也不要把更细 loss/gradient 分解恢复成默认 backlog。
step-20k 的 FULL-only checkpoint 改 policy 是显式实验干预，需要保留状态并保存来源；
不要关闭正常 exact-resume 合同校验。服务地址为历史入口，使用前需检查是否仍在线。
不得将本 handoff 的历史描述当成实时进程检查。

C06 训练、诊断、配置、分析脚本与图表已冻结在 commit `be81a97`；
本地 runs/checkpoint 仍不是 Git 备份。换机器复现长跑时仍需单独转移语料缓存、
checkpoint 和需要的 TensorBoard event files。
共享双卡 A6000 登录与设备已验证，但每次使用仍需 preflight；不替换现有 A4000 证据边界。

## Required files

```text
AGENTS.md
docs/course_context/CURRENT_STATE.md
docs/learning/COACHING_PROTOCOL.md
docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md
docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md
docs/course_context/courses/phase2/C06/task_plan.md
docs/course_context/courses/phase2/C06/findings.md
docs/course_context/courses/phase2/C06/progress.md
src/msa_lab/model/initialization.py
src/msa_lab/model/tiny_lm.py
src/msa_lab/model/msa_attention.py
src/msa_lab/training/engine.py
src/msa_lab/training/parameter_groups.py
```
