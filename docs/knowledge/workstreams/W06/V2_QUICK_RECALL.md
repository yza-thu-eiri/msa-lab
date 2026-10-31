# 双层 MSA：四道冷启动判断题

**这不是第五份 C07 综述。** 目标是在下次进入多层稀疏训练或 GPU kernel 时，用 **4 个判断题**快速恢复“状态权威 → 因果测量 → 策略成本 → 证据边界”。**先不翻下方核对区**；如果某题答不出来，再沿所给入口返回 [五章主学习稿](INTEGRATED_STUDY_GUIDE.md)。目前没有记录你已通过这些延迟复习题。

## A. 先作答（建议 5 分钟，不看提示）

**1｜状态 + 干预**

两份 checkpoint 都标 `step=20000`，一份训练 layer0 Index，一份训练 layer1 Index。你要建 dual-MSA anchor。**为什么不能合并两份 Main Adam？选谁当唯一 authority？另一份哪些数据允许使用？** 接着解释：FF→SF 与 FF→FS，究竟是在切不同模型还是仅切 execution mode？

**2｜层间传播**

对同一个双层模型、同一 checkpoint、同一 batch 做 FF/SF/FS/SS 回放，发现 layer1 输入/输出和 logits 都改变，却没有任何 layer1 top-k support flip。**这矛盾吗？** 写出 `I = L_SS - L_SF - L_FS + L_FF`；说明为什么 `I ≠ 0` 既不等于 support 级联，也不自动表示误差放大。

**3｜动态策略决策**

在一条两层路径里，FS→SS 的第二次 zero-update jump 小于 SF→SS。有人据此宣布“先切 layer1 总成本更低”。**指出他漏掉了哪些项**：比较对象、共同质量目标、transition 之前的训练窗口、同 horizon 与 precision、Main logical pairs / whole-model proxy / wall time 各自含义。写出同步和逐层到共同质量 `Q` 的累计成本。

**4｜证据强度与是否重开研究**

历史 Gate 有 28/28 次 frozen population audit，又有每 5 step 的短程 paired-train trajectory。**这两类证据为什么仍不足以证明 held-out 的长期恢复速度？** 现在能对两层做出什么工程默认判断？遇到什么新观测才值得研究四层/在线逐层控制？

---

## B. 作答之后的最小核对点（不是逐题完整讲义）

| 题 | 答案必须包含的判据 | 明确不能推出 | 查回原文 |
|---|---|---|---|
| **1** | 两份 step 相同但 Main/Adam state **不 exact**；layer1 checkpoint 为 Main/optimizer/RNG/data authority；layer0 仅 Index **weights initializer**、不继承另一条 Adam moments。四态是**同权重**双层 `main_modes` | “两个独立 run 可 exact merge”或“SF/FS 是四套架构” | [C07 ownership](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L215) |
| **2** | 连续 hidden/logits 扰动可以不跨 top-k 边界。FF→SF=上游，FF→FS=下游局部，SF→SS=受扰动输入上的下游；`I` 衡量损失上的**非加性交互** | “support 不变所以无传播”“I 不为零必然放大” | [C07 probe](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L253)、[population](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389) |
| **3** | 从**同一 FF anchor**和同一目标质量 Q 比 `C_sync=N_SS c_SS`、`C_FS=N_FS c_FS+N_after c_SS`；计入中间态全部开销、监控开销；`SF@20100` 与 `FS@20200` **各对同 horizon 同步组**，并使用相同 dtype/eval | “第二跳更小所以整体更省”“Main 省 65% 等于 GPU 加速 65%” | [cost question](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L69)、[schedule review](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L330) |
| **4** | 28/28 是**冻结 checkpoint 横截面**；每5步是 train 轨迹；需要**同 cadence held-out time series**和预先定义的稳定目标 Q 才能比较长期恢复。当前 tiny 两层同步为默认，非全局最优 | “深层永无 support cascade”“offline hindsight 粗估已成 online controller”“Gate PASS=生产 Kernel 通过” | [recovery](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378)、[Gate](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) |

## 把证据强度压到最短的三个提醒

- 原 CPU FP32 单例 support=unchanged，但已看到连续传播；最终 CUDA BF16 7×4 audit 的上游 layer1 support changed-row **0.228%–0.488%**，仅说明**当前 tiny 双层抽样下**未见广泛级联。
- FS 的第二跳 **0.002788** 小于 SF 的 **0.008180**，但 FS 中间态100步 mean gap **0.008459** 高于 SF 的 **0.001733**。局部 jump 与累计策略收益不是同一目标。
- 同步切换是当前默认。历史 **28/28 已完成**（早期 SIGILL 是中途状态），但**尚无同 cadence held-out 恢复曲线**；`FP32` 训练内 eval 与 `BF16` standalone eval 不可混合排名。

来源：[C07 schedule/precision](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L344)、[C07 population final](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L389)、[Gate handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1)。

**按需深读**：[状态所有权专题](STATE_OWNERSHIP_AND_MIGRATION.md) · [公平动态实验专题](SCHEDULE_EXPERIMENT_DESIGN.md) · [现有五章版](INTEGRATED_STUDY_GUIDE.md)。本卡没有重跑历史训练、检查原始 local-only JSON，亦不评价用户是否已经跨周记住。
