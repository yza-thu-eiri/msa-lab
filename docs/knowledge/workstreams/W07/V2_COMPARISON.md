# W07 · V2 复习材料的类型自适应比较

> 对照任务书：[V2_DISPATCH.md](V2_DISPATCH.md)。本轮评估的是复习材料能否使读者重建已学的 GPU 机制，**不是**证明几周后的真实记忆保持效果。冻结资料版本：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 目标与组织裁决

- **主类型 C：GPU 硬件概念与执行心智模型**；辅类型 I：能够读懂的 Reduction/Scan 最小 CUDA 代码桥梁。
- 原稿：[REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md)，六张简短概念卡。新版：[V2_MAIN_REVIEW.md](V2_MAIN_REVIEW.md)，可由数值状态与 CUDA 原语推回机制的深度稿。新版 §1–§5 是核心，§6 和 §7–§14 是选读；不要把后半部分当作日常复习必读。
- **裁决：RESTRUCTURE**。用户对第一轮卡片的明确反馈是“过于初级，忘记的不是 Warp 定义，而是实现细节”，对后来的机制深度版本反馈为“稍好，核心部分有用”；这证明新增算法状态层**符合当前体验方向**，但不能当作独立延迟复习成绩。旧版保留快查价值。

## Head-to-head：至少四种真实学习困难

| 恢复任务 | 旧六卡 | V2 恢复路径 | 相对判断 |
|---|---|---|---|
| 64 个线程归约；谁拥有跨 Warp 合并结果 | 卡 4 给出 `partial`、lane0 写者和 barrier 的结论 | 新 §1–2 给完整 `__shfl_down_sync` 的 5 轮 lane0 来源集合及 `partial[2]` 的写入/读取代码；包含删除 barrier 的反例 | **新版更好** |
| Shared Memory 原地 Hillis–Steele，为什么两次 Barrier | 卡 5 只从“读旧/写新”抽象解释 | 新 §3 给 `[2,0,3,1]` 的两轮数组表，逐个 Load/Barrier/Store 及错误执行顺序 | **新版更好** |
| Blelloch Down-sweep 保存哪个旧值、何时覆盖 | 卡 6 给树形递推概念、没有逐轮寄存器/Shared 状态 | 新 §4 全部 Up/Down 中间数组与 `t=s[left]` 旧区间和的实现顺序 | **新版更好** |
| Work/Span 已知，能否判断实际 Scan 或 sparse Kernel 哪个更快 | 卡 1–3 提醒 DAG、latency、occupancy，卡 6 引用课堂成本模型 | 新 §5 给算法操作数、屏障口径、假设时间计算和不能外推的实测边界；§7–11 可选 | **新版更好** |
| 只是想快速确认 Warp/Block/SM 等名称 | 旧卡 1–3 阅读更短 | V2 直接默认已有基础，不逐项再讲，但首次进入需定位到具体算法 | **旧版更好** |

## F/T/R/X/N 结构化审稿（0–3，静态判断）

| 维度 | 旧版 | V2 | 具体依据 |
|---|---:|---:|---|
| F 来源保真 | 3 | 3 | 均保留 S09 未完成、模型假设并非真实测量；V2 新增代码注明完整 Warp/64 Thread/2^k/单 Block 边界 |
| T 目标适配 | 1 | 3 | 真实困难是 Shuffle 数据归属、Shared Memory、Barrier、Down-sweep 的状态变换；V2 对准这些困难 |
| R 机制可恢复 | 1 | 3 | 原卡难重建算法轮次；新 §1、§3、§4 有逐轮数值状态和具体代码 |
| X 迁移能力 | 1 | 3 | 新稿提供删除 barrier 的失败顺序、变更输入的 offsets 题与 MSA compaction 场景 |
| N 密度与去重 | 2 | 2 | V2 前半信息密度较高，但后半附录未必每次需要；已明确选读，不强迫跟读 |

**结论**：将旧卡留作当场速览/历史候选，V2 作为遗忘技术细节后的主复习稿。两者都不自动写入正式 Wiki；最后由用户验收与 W90 选择唯一 owner。

## 源与状态限制

- 冻结 [S08 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) 是当时难点的摘要，并非完整逐字原始对话。
- 新 §1–5 的完整状态表、课堂代码骨架与时间算例用于技术复原，**没有 GPU 编译/性能实测**；S09、continuous/strided GPU 实验、C01 Gate 仍待做。
- 原稿与 V2 的 QA 都只是资料/计算一致性；`user_acceptance=PENDING`。
