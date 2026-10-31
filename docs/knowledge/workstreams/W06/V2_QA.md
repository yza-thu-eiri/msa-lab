# W06 · V2_QA：系统决策复习卡的来源与冷启动适配检查

> 只验新 [V2_QUICK_RECALL.md](V2_QUICK_RECALL.md) 和 [V2_COMPARISON.md](V2_COMPARISON.md)。第一阶段 `REVIEW_CANDIDATES`、五章 `INTEGRATED_STUDY_GUIDE`、旧 `QUICK_RECALL`、两份专题与 QA 全部保留；不改任何历史原文。冻结事实源 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，公共 W00 SHA `f533c6411a0b5c4b16f5eac7087618a733769321`。

## 八项源文一致性检查

| V2 要读出的事实 | 来源 | 保留的限定 / 反例 | 自检 |
|---|---|---|---|
| 1 四态同模型 | [C07 Findings L53](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L53)、[L166](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L166) | FF/FS/SF/SS 是两层 Main execution `main_modes`，不是四套模型；控制权属于 segment | PASS |
| 2 双源 checkpoint | [C07 Findings L215](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215)、[L224](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L224) | step20k 相同但 Main/Adam 不 exact；layer1 唯一 authority、layer0 只移植 Index weights 不带 Adam | PASS |
| 3 状态迁移证据强度 | [C07 Findings L224](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L224) | FF logits exact + 30 旧参数 optimizer state + one-step smoke 属不同证明层；复习卡不误写为长期训练 | PASS |
| 4 因果四态 | [C07 Findings L253](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L253) | FF→SF 上游传播、FF→FS 下游局部、SF→SS 扰动输入上的局部；连续扰动可无 support flip，交互 `I` 不等于必然放大 | PASS |
| 5 FS 第二跳 vs 中间代价 | [C07 Findings L330](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L330) | 单点 jump 0.002788 vs 0.008180；中间态 mean gap0.008459 vs0.001733；不能只看第二跳判成本 | PASS |
| 6 共同质量与成本口径 | [C07 Findings L69](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L69)、[L106](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L106) | 累计计算必须计入 SF/FS 阶段；Main logical pair/whole forward proxy/wall time 不等价，common Q 是更强目标 | PASS |
| 7 population vs trajectory | [C07 Findings L378](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)、[L389](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389) | 最终 28/28 BF16 frozen audits 不能替代同 cadence held-out recovery；早期 SIGILL 与最终完成为时间序列，不矛盾 | PASS |
| 8 schedule/precision/Gate | [C07 Findings L344](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)、[Gate P2](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) | FP32/BF16 不可混排；hindsight coarse 不是 online optimum；同步默认仅 tiny 两层，生产 Kernel/深层未证 | PASS |

## 冷启动型 Review 的真实优劣

- **主类型 A**：题目按“状态权威 → 受控因果 → 累计成本 → 证据强度与决策”排序，保持系统整体链条，不将四题变成逐项复述命名。辅类型 S（初始化 vs resume/干预）与 D（同锚点/horizon/精度）均有位置。
- **不重复深读主稿**：新的 V2 卡只有 4 道情境题 + 最小核对表 + 一个 FS/SF 反例；需要具体 derivation 仍回到 [五章主稿](INTEGRATED_STUDY_GUIDE.md)、[State ownership 专题](STATE_OWNERSHIP_AND_MIGRATION.md) 与 [Schedule 专题](SCHEDULE_EXPERIMENT_DESIGN.md)。
- **相对比较**：[V2_COMPARISON.md](V2_COMPARISON.md) 对应原 V2 dispatch 的 4 个具体恢复任务，逐项比较旧 Quick 和 V2。旧 Quick 更适合查概念答案，新 V2 更适合先作答；不能证明真实 retention gain。
- **证据类型不偷换**：CPU FP32 single probe / CUDA BF16 frozen population / 100-step paired train / 少量 held-out endpoints 和从未完整测出的 final SS convergence 分别说明。对深层支撑不能做外推。
- **图是否新增**：保留旧五章的三张 SVG 已足够。快速抽检不需要再复制图，让首次读题时避免答案泄露。对 W06 而言“少图且早提问”是本轮真正的形态变化。

## 自验收状态（仅材料）

| 指标 | 状态 | 实际解释 |
|---|---|---|
| `source_fidelity` | PASS | 8 项原始条件、数值/否定、时态边界与事实版本核对 |
| `type_fit` | PASS | A 型工程决策主线完整 |
| `recoverability_self_check` | PASS_AS_DOCUMENT_DESIGN | 4 题可从现有来源回查；尚未让 learner 做独立冷启动 |
| `source_coverage` | PARTIAL | 未获取本地 c07 raw checkpoint/metrics/28 batch JSON 或全部历史对话 |
| `user_acceptance` | PENDING | 是否采用旧 Quick、新 Quick 或混合版待用户决定 |

**下一检查**：新文件提交后，核对两分支各自相对 W00 的 diff 只在专属目录、相对链接全部存在。不得因文档自检 PASS 就自动合并、执行 W90 或启动本地 Codex。STOP。

## 并行 FINAL_REVIEW 版本核对（终检补记）

终检发现本分支的 [FINAL_REVIEW.md](FINAL_REVIEW.md)、原 `REVIEW_CANDIDATES.md` 导航与旧 QA 在 V2 制作期间也有其他提交。它们不是 V2 自己修改的。现在的最终对照对象应同时包括原稿和并行完整 Review，而不是只比较首次读取的旧卡。

- W06 并行最终 Review 已包含四态传播/累计成本/Gate 限定与四道题；V2 的新增点只在于**把冷启动题放在首屏**并减掉重复图示，不另造系统正文。
- 在 `V2_COMPARISON.md` 已把它列为并行参照。**阅读稿的主稿采用哪一份并未自动裁决**，需用户选择。
- 不修改并行版、原始课程/源码、其他 workstream；此 QA 只证明新增 V2 自身的来源一致性，不能认证并行 FINAL_REVIEW 经过了本 QA 的全面逐条核验。
