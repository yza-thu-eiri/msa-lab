# W03 · Round 3 逐项比较：保留主稿，增加故障探针

**工作类型**：S（梯度与训练状态工程）主、I（实现检查）辅。**本轮决策：MICRO_REVISE（通过独立补充专题实现，不修改 Main）**。目的不是把 C04/C05 讲得更长，而是在读者忘记具体实现后，能从有限状态、梯度反事实重建最小验证。

## 1. 三份材料的职责与出处

| 材料 | 定位和实际优点 | 面对本轮任务的缺口 | 本轮处理 |
|---|---|---|---|
| [旧三张 ownership 卡（历史版本）](https://github.com/yza-thu-eiri/msa-lab/blob/168a5d1e5444d085f7a03bb5644a2535adf7f437/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md) | 高密度速查；明确 teacher/student、双 detach、derived mode、checkpoint owner。历史学习线索仍保留 | 更像直接答案，缺少每条故障的 **输入→错误注入→梯度或状态结果→可判别断言** | **保留历史，不再作为当前唯一 Main** |
| [当前 REVIEW_CANDIDATES v2](REVIEW_CANDIDATES.md) | 已说明 KL 监督对象、两处 detach 的不同职责、warmup 阈值、exact resume 的状态因果；适合重新理解 | 当读者要独立预测 `grad None/zero`、恰在 step=2 切换、错误恢复顺序时，尚需自己补出可检查的具体状态和断言 | **继续做 Main，不改正文** |
| [新 V2_STATE_AND_GRADIENT_PROBES](V2_STATE_AND_GRADIENT_PROBES.md) | 四种 KL-only 梯度对照、三条恢复轨迹、source vs constructed fault、检查字段都可回到实际源码 | 不是独立教材；假定读者已通过 Main 恢复 KL、GQA、resume 的基本语义 | **按需补读 State/Gradient Deep Dive** |

三个版本的功能并不相同。**推荐路径**：Main v2 → 碰到 ownership/resume 故障再进入 probe → 查 [CLAIMS](CLAIMS.md) 和冻结代码。不得以新文件替换或删除 v2 主稿，也不要把旧三卡里独有的个人学习线索当成已验证的保持率。

## 2. 三项 head-to-head 可恢复任务

下面比较的是**材料是否给出足够推理与验证路径**，不是用户在本轮真的答题。

| 恢复任务 | 旧三卡 | Main v2 | 本轮 probe | 依据及判定 |
|---|---|---|---|---|
| **R1：梯度泄漏**。KL-only，分别移除 teacher/input detach，预测 Main Q/K、Index Q/K 和 x_attn 的 `None / zero / possible nonzero`，并设计最窄断言 | 只给“哪条 detach 阻断谁”，没有四条件矩阵 | 解释为什么、给梯度公式，但没有完整 fault 结果和严格的 None/zero 口径 | 四条件 owner 表 + 单损失 backward 骨架 + 退化 row 与 LM 污染边界 | **probe 更好**；可由症状定位哪条泄漏，且不把“可导”误说成必非零 |
| **R2：warmup 安全点**。`warmup=2, s=1` 保存后下一步何模式？在何时更新 step？`s=2` 若保存独立 mode 会怎样？ | 提供阈值条件，读者还需自行展开时间线 | 正确解释 s==2 首次 sparse、step 是已完成更新 | 给 s=0/1/2/3 的具体表、uninterrupted/split/wrong mode 三路线和 safe-point 边界 | **probe 更好**；Main 仍足够学习原则，probe 适合真正检查运行时序 |
| **R3：同权重错误恢复**。只初始化模型、RNG 太早恢复、游标复位，哪些字段首先不一致？哪些历史 fault 真跑过？ | 列 payload、恢复顺序和边界 | 解释时间语义和何以不同，但缺可观察对照字段列表 | 对比 global RNG、data-generator、Adam state、mode sequence、params；区分历史 s=1/2/3 split 与新构造故障 | **probe 更好**；能设计 exact equality / fault-injection，而不是只背 payload |

**去重约束**：Main 的 teacher/student 推导、概率平均、KL 细节已充分，probe 不做第二份数学教程。C01/C02 support 选择算法属于 W02；多层耦合状态不是 W03 已验证内容，属于 W06。避免套用 W06 的多层状态图作为历史 C05 证据。

## 3. 五轴 F/T/R/X/N（0–3，粗等级、不是实际记忆测量）

定义：**F**=来源忠实与边界；**T**=本 Work 训练状态/梯度主目标适配；**R**=间隔后按文档重建推理的支撑；**X**=对新故障/迁移场景的可操作性；**N**=有用信息密度及去重。`0` 缺失，`1` 只能提示，`2` 基本支持，`3` 足以让读者按文档构建检查。数值是**人工文档适配判断**，非用户记忆成绩。

| 材料 | F | T | R | X | N | 具体解释 |
|---|---:|---:|---:|---:|---:|---|
| 旧三卡 | 3 | 2 | 1 | 1 | 3 | 核心 ownership 和状态条件与冻结来源一致；高度精炼，但无法从卡本身复原四种故障或单次恢复状态表 |
| Main v2 | 3 | 3 | 2 | 2 | 2 | 有数学/边界解释，适合重新建立机制；为避免重讲已知概念而有一定篇幅，具体测试设计尚需读者补足 |
| Probe（单独看） | 3 | 3 | 3 | 3 | 2 | 对 R1–R3 给了可预测状态/断言，并分清源码与新反事实；不独立讲 KL 基础，作为**按需补读**才保持高效密度 |

**为什么不计算总分**：F 为硬门槛，若后续独立 reviewer 发现关键条件/原始代码不符，必须先修复或拒绝，不得以其他轴得分抵消。R/X 的高分仅表示“本稿给了推理路径”，**未实测**用户在数周后的无提示恢复。阅读中的真实效用需用户独立裁决。

**相对结论**：基础机制与事实保真 → Main v2 更合适；短速查 → 旧三卡仍有参考价值；梯度故障、step 边界、错误恢复判别 → 新 probe 优于只读 Main。最终应采用 **Main + 按需 probe**，不是把两份合成一篇更长教材。

## 4. 新材料的实际知识增量

1. 把两处 detach 变成**四种单因素控制**，补出 “teacher 被打开时 x_attn 也可能通过 Main 收梯度”这一容易误判的因果路径。
2. 用 `grad=None` 与已有零梯度 Tensor 的区别，防止将 `lambda=0` 的 LM+KL 实验误用为 KL-only 的梯度泄漏证据。
3. 用 `warmup=2, checkpoint s=1/2/3` 明确 safe point 和下一次 mode，并按真实 `checkpoint.py` 解释 RNG 在 `load_checkpoint` 内恢复、generator 在外层设置，而非笼统说“最后恢复 RNG”。
4. 明确 **历史已跑**的三个 safe-point split / 两个受控故障，与本轮**未运行**的其他 wrong-restore 情景不同。

**工作包边界**：本轮未新增任何用户即时作答、GPU 训练输出或本地 Codex 原始记录；source fidelity 与记忆保持必须分开。`user_acceptance=PENDING`、`learner_retention=UNCONFIRMED`、`merge=NO`。最终是否采用由独立 reviewer/用户决定。

完整来源核对与链接自检见 [V2_QA](V2_QA.md)。