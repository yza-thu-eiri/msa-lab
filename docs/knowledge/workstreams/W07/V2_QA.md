# W07 · V2 QA：深度 GPU 机制复习稿

**范围**：新版 [V2_MAIN_REVIEW.md](V2_MAIN_REVIEW.md)；第一轮 [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) 和 [QA.md](QA.md) 已恢复原位，保留旧稿便于独立比较；参照 [V2_DISPATCH.md](V2_DISPATCH.md)，冻结原文 SHA `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 关键事实与计算的自审（8 项）

| # | 主张/实现重点 | 原文/对照及限制 | 结果 |
|---|---|---|---|
| 1 | 完整 32 lane 的 `__shfl_down_sync` 依赖上一轮每个 lane 的更新结果；lane0 五轮合并 32 个输入 | [S08 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)，新 §1；完整 Warp 的教学合同 | PASS |
| 2 | `__shfl_down_sync` 归约与 all-reduce 不同；数学有效合并树不表示 CUDA 活跃 lane 逐轮退出 | 同上，新 §1；部分 Warp 的 mask/中性值需要新合同 | PASS |
| 3 | 64 Thread=2 Warp，只有两个 lane0 分别写 `partial[0]/partial[1]`，Block barrier 后 tid0 合并 | 同上，新 §2；该代码不是任意 CTA 大小的生产实现 | PASS |
| 4 | Hillis–Steele 四元素两轮 `[2,0,3,1]→[2,2,3,4]→[2,2,5,6]`；exclusive `[0,2,2,5]` | [S08 Teaching Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)、新 §3；同步条数限于示例 Shared Memory 实现 | PASS |
| 5 | 第一道循环 Barrier 保护旧值被读完，第二道保护新状态在下轮前完成；不能把 Barrier 挪入只有部分线程执行的分支 | 同上，新 §3；不是所有 Scan 实现固定两 Barrier | PASS |
| 6 | Blelloch Up/Down 的八元素全状态及 `t=s[left]` 保存旧左区间和 | 同上、新 §4；用独立数组模拟 Up/Down 全流程，终值 `[0,2,2,5,6,10,12,13]` | PASS |
| 7 | Hillis `n log2(n)−(n−1)=9217` 与 Blelloch `2(n−1)=2046`，时间 5.902/5.276µs 是课堂假设 | [S08 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)、新 §5；独立复算约 5.902125/5.27575µs | PASS，非 GPU 性能 |
| 8 | S01–S07 只有组级状态，S09/continuous-strided/GPU Gate 未完成 | [CURRENT_STATE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md)、新 §14；无逐单元原始独立答题 | PASS |

**本轮发现并保留的一个重要精度修正**：课堂时间模型的 Hillis 20 / Blelloch 21 次 Barrier 只统计约定阶段，未计入前面示例代码的初始化 Barrier。现已在 V2 §5 明确标示，避免把教学公式误认成对所列 Kernel 每一条同步操作的精确计数。

## 结构、重复与证据缺口

- 主 C + 辅 I：重点不是基础 Thread/Warp/Block 定义，而是能读代码追踪存储、线程归属、阶段顺序和代价。旧卡提供快读，V2 提供完整恢复机制，各有不同用途。
- 不重写 S01–S09 原始讲义，也不把扩展页数计入强制复习；§1–§5 核心、§6 与 §7–§14 选读。
- 数值、公式、教学代码样例已静态复核；**未重新编译运行 CUDA kernel、没有新 GPU Event/Profiler 实测，也没有独立长期间隔回忆测试**。不能用 QA PASS 冒充以上结果。
- 修改范围限 W07 独占目录；原 SOURCES/CLAIMS/课程状态/Task/W00 派工词/其它 Wxx 不改。

## 结论

- `source_fidelity = PASS`（这 8 项已复核，源范围及否定条件保留）
- `type_fit = PASS`（C 主目标、I 代码桥梁）
- `recoverability_self_check = PASS`（可以按复习稿逐轮重算；非实际延迟回忆成功）
- `source_coverage = PARTIAL`（原始 GPT/Codex 完整记录、S09 与 GPU 实验仍缺）
- `user_acceptance = PENDING`（用户试读反馈趋于肯定，仍待本次 V2 独立验收）
- 推荐 `RESTRUCTURE`；第一版和第二版都保留，W90 后续定正式归位。
