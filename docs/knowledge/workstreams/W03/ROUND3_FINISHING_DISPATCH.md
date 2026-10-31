# W03 · 下一轮前的定点收尾任务｜梯度与状态工程（S 主、I 辅）

> **执行分支**：\`knowledge/w03-p2-training\`；只写 \`docs/knowledge/workstreams/W03/\`。  
> **任务性质**：基于已经存在的 [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) v2 做定点工程性补强和正式比较，并不是重写 C04/C05 教材。用户尚未验收，不能声称保持率已提升。  
> **阅读顺序**：仓库 \`AGENTS.md\` → [V2_DISPATCH.md](V2_DISPATCH.md) → [CLAIMS.md](CLAIMS.md)/[SOURCES.md](SOURCES.md) → [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) → [STAGE_SUMMARY_STYLE_REVIEW.md](STAGE_SUMMARY_STYLE_REVIEW.md)。历史事实锚点 \`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282\`；已有 [local extraction handoff](https://github.com/yza-thu-eiri/msa-lab/tree/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff) 可以用于辅助归属复核，但**不能未经核对就把新来源说成冻结课程原证据**。

## 1. 精确目标

现有主稿已经能解释 KL、两次 detach、warmup 由 global_step 派生、exact resume 的概念和主要合同。**现在缺的不是解释篇幅，而是读者忘记实现后能通过有限状态与反事实、自己发现错误的能力。**

这次只补充两种不同的「可重新执行的思考」：

### A. Gradient ownership probe：哪条梯度应该流向谁？

给出一幅最小图或表格，明确 \`x_attn\`、Main Q/K、Index Q/K、teacher probabilities、student logits、KL loss、LM loss 的 owner。具体比较：
1. \`P_teacher.detach()\` 与 \`x_attn.detach()\` 均保留；
2. 只去掉 teacher detach；
3. 只去掉 Index 输入 detach；
4. 使用 \`fixed_block_ids\`，但照样计算 KL。

明确每种情况下 \`Index Q/K\`、\`Main Q/K\`、共享 backbone 对 **Routing-KL 单独反传** 的预期 \`grad None/zero/nonzero\`（按实际图及是否参与计算给条件），以及为什么 **LM loss** 的梯度不能混进这个 probe 的解释。

给出**足够小的检查骨架或断言表**即可：不要求写完整 PyTorch 测试，不要求运行新 GPU 实验，也不能不经检查就宣称现有模型任意路径都会有非零梯度。可以复用冻结 C04 已存在的 grad-probe 证据和实际源码。

### B. Exact-resume counterfactual：同样权重，为什么下一步仍可能不同？

构造一个有明确数值的最小时间线，例如 \`warmup_steps=2\`：
- 从 \`global_step=1\` 保存、恢复后的下一步用哪个 mode？
- \`optimizer.step\` 与 \`global_step += 1\` 的安全边界在哪？
- \`step=2\` 恰在 FULL→SPARSE 切换时会发生什么？
- 对比正确顺序（初始化对象→加载 model/optimizer/scheduler/scaler→恢复 RNG 与数据 cursor）与错误顺序（提前恢复 RNG 然后对象初始化消耗随机数；只加载权重；将 mode 独立保存却与 step 不一致）。

用 \`uninterrupted\`、\`split/reload\`、\`wrong restore\` 三条时间线或状态表，明确可观察的验证字段：下一批数据 identity、mode sequence、optimizer moments/step、RNG、参数是否 exact；哪一条历史测试**确实**覆盖，哪一条是新构造的反例。不要把单层 safe point 证明写成任意分布式崩溃恢复。

## 2. 文档产出（不覆盖现有主稿）

**必须交付**：
- \`V2_STATE_AND_GRADIENT_PROBES.md\`：上面的两个精炼反事实/故障链；每项有最小输入/中间状态、出错机制、如何判别，以及限制。只是一份按需补读的小专题，避免扩写原有四节主稿。
- \`V2_COMPARISON.md\`：比较 **旧三张 ownership 卡的用途**、当前 \`REVIEW_CANDIDATES v2\`、新增 probe 专题；至少三种恢复任务逐项判断哪份材料更好。五轴 F/T/R/X/N 用 0–3 粗等级并给实质依据，不编造记忆测量。
- \`V2_QA.md\`：每个来源/公式/时间线/梯度断言的真实依据与证据等级；历史 Codex/Git 测试 vs 这次构造示例严格区分。源路径、链接与三条时间线一致性检查。

**当前默认阅读路径建议**：\`REVIEW_CANDIDATES.md\` 为 **Main** → \`V2_STATE_AND_GRADIENT_PROBES.md\` 为按需的 **State/Gradient Deep Dive**；不要另建一个同内容 Main。若旧三卡已经被 v2 替换而不可在当前分支直接访问，使用 Git 历史原版作为旧稿对照，标明 SHA，不凭记忆虚构原内容。

## 3. 与 W01/W02/W06 的区别

W01 解释 \`dS/dQ/dK\` 的数学与 Tensor 收缩；W02 是 Index/Selection producer；**W03 是训练梯度所有权与时间状态权威**；W06 才是多层/多轨迹迁移。不要因为已有 W06 状态图就把双层迁移例子写成 W03 当时的已验收功能。对旧课程 packet “独立 mode” 与冻结最终实现“mode derived”分版本说明。

## 4. 完成判据 / 停机

- 有**至少三个**可从正文与 probe 文件重建的具体任务：grad-leak、warmup 边界、resume RNG/cursor。
- 可通过 source 定位追到每一条生产/训练时态事实；构造数值与真实 stdout 明确分栏。
- 不新增大篇基础科普、不重复写 C04/C05 教材，不修改 \`REVIEW_CANDIDATES\`、\`CLAIMS\`、\`SOURCES\` 或历史 QA 以掩盖比较。
- 文件之间的相对链接有效；相对 \`knowledge/dispatch-base\` 的 diff 仅 W03 目录；不改 \`src/\`、\`tests/\`、课程状态、其他 WID、W90。
- commit/push 当前分支，回报 SHA、三个新文件链接和实际自检范围，然后**STOP，等待 ChatGPT 的下一轮独立比较**。结论格式 \`user_acceptance=PENDING\`，不宣称新稿已通过记忆测试。
