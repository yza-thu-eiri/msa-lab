# 真人学习验证｜第一轮闭卷题（只含题目，不含答案）

> **请按顺序执行**：第一遍不打开 W02/W03/W07 总结、不搜索、不问 Codex；使用纸笔或直接在 ChatGPT 回复。先记录真实记得的知识和思路，卡住可以写“不确定”。这是对理解恢复的基线，不是技术面试，也不是考满分。

## 2026-10-31 出题质量勘误（此版不可原样继续评分）

实际执行暴露了题目设计缺陷：W02 的 `canonical` 和 `valid_count` 未在题面定义清楚统计对象；W03 的“Index 仍选块但关闭 Routing-KL”未先交代两部分工作与正在对照的因果问题，且讨论中继续引入未经解释的“backbone”等词。

- **W02**：用户原本正确恢复了两个 token support，相关误差不能简单判“没有掌握元数据与 token 区别”；仅可保留已直接观察到的作答事实，题意澄清后的回答不能算原始闭卷结果。
- **W03**：为了讲清实验 B，解释者已直接说明部分原本要考查的训练机制；这道题已受提示污染，**不得继续计为独立闭卷迁移测试**。
- **W07**：尚未收到该题作答；若继续，必须先改成完整自包含的中文场景，写明 warp、线程、有效元素和需解释的关键量，再考机制。
- **下一次测试**：应由 reviewer 出另一组新参数、中文角色定义完整的题，并在计分之前检查语言和字段。用户无需现在强迫完成本页剩余两题。

**状态：`PROMPT_QUALITY_FAILED / W02_PARTIAL_OBSERVATION / W03_BASELINE_INVALID`。** 这是测试设计缺陷，不是用户缺乏学习能力的证据。此勘误保留原题以供审计，不暗改已经出现过的题。

## 1. 基线作答（建议每题 5–10 分钟，不必严格计时）

### W02｜Index Selection：相同 block IDs 是否意味着相同 support？

设置：`N=15, block_size=4, k=2`，共有 4 个 key blocks。两条 query 分别位于 `q=8` 和 `q=11`（从 0 开始计数）；两条 query 的 **causal BlockMax Midx** 恰好都为 `[0.4,0.9,0.2,-inf]`。仍按本项目的 `local` 必须入选、占据 `k` 预算、相同分数按 block ID 确定顺序、最后 canonical 升序的合同执行。

请给出两条 query 各自的：
1. local block ID 与强制 local 后的 top-k blocks；
2. 最终 canonical `block_ids`、`valid_count`；
3. Main 实际可见的 token IDs（effective support）；
4. 如果两条 query 的 `block_ids` 相同，为什么 Main 的实际工作量仍可能不同？哪些推论不能仅凭 `valid_count` 得出？

### W03｜Routing-KL：固定选择与可训练性是否冲突？

对同一单层 MSA 比较两次**不同、独立**的 backward（不是把两种 loss 加起来）：

- 实验 **A**：指定合法 `fixed_block_ids`、使用 SPARSE 路径，打开 Routing-KL；**只对 KL** backward。保持 teacher probabilities 的 detach 和 Index 输入 `x_attn.detach()`。
- 实验 **B**：不用 fixed IDs，采用 Index 实时 top-k 选块，Main 仍走 SPARSE；关闭 Routing-KL，**只对语言模型 LM loss** backward。选择是本项目非可微的离散 top-k 路径，且没有额外的 Index 辅助损失。

请分别判断：`Main Q/K`、`Index Q/K`、共享 backbone 从**当前这一个 loss**理论上是否有梯度路径？解释“固定选择是否使 Index 不可训练”“真实选择是否自动使 LM loss 训练 Index”两个直觉的真伪。区分 `grad is None`、已分配的零梯度与非零梯度；回答须说明非退化条件，不可从图连通直接保证数值非零。

### W07｜GPU 线程/同步：88 个有效数的 Block Max

一个 CUDA Block 启动 **96 threads（3 个完整 warp）**，要对 **88 个有效浮点数**求 maximum，并仅输出一个最终值。使用三步方案：各 warp 用 shuffle 归约；每个 warp 的指定 lane 将局部最大值写入 Shared Memory `partial[3]`；一个线程最后合并 `partial[0..2]` 并写 Global Memory。

请解释：
1. 线程 88–95 没有有效输入，应该初始化什么？为什么不能从越界地址读取随机值？
2. 3 个 warp 各由哪个线程负责写哪个 `partial` 槽位？谁负责最后 Global Memory 写入？
3. Shared Memory 的读之前需要哪一种同步？为什么仅靠 `__syncwarp()` 不足以证明正确？
4. 如果改成只启动 **88 threads**，为什么不能不加证明就继续对第三个 warp 使用完整 `0xffffffff` shuffle mask？（不用写完整 kernel，说明参与线程和 mask/width 的合同即可。）

## 2. 回复格式

无需编排漂亮排版，直接在 ChatGPT 里按下述格式答：

```text
W02:
  我算出的 block_ids/valid_count/support：
  为什么：
  不确定：

W03:
  A 梯度归属：
  B 梯度归属：
  我认为两个直觉是否正确：
  不确定：

W07:
  neutral / writer / synchronization：
  88 threads 变式：
  不确定：
```

**第一轮回答发出后，再进行后续阅读。** 不需要一次性读完整 3 篇。

## 3. 按卡点阅读（只在第一轮答案发出之后）

- **W02**：[V2_MAIN_REVIEW §§1–3](https://github.com/yza-thu-eiri/msa-lab/blob/6e9c1cb7290b9f316a8f3e708fd2b318792d802d/docs/knowledge/workstreams/W02/V2_MAIN_REVIEW.md)。重点是两个不同排序、`valid_count` 和 token support 的区别。
- **W03**：[REVIEW_CANDIDATES §1](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md)；若 gradient owner 仍不清，再读 [V2_STATE_AND_GRADIENT_PROBES §A](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/V2_STATE_AND_GRADIENT_PROBES.md)。
- **W07**：[V2_MAIN_REVIEW §§1–2](https://github.com/yza-thu-eiri/msa-lab/blob/65a4d388e8dad78402de8755159fee204fff8121/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md)。重点是 lane owner、Shared Memory writer 与 block-wide barrier。

阅读时先尝试指出自己答案**第一个出错的中间状态**，再从正文修复；不要只复制标准答案。第二次迁移题应由 ChatGPT 在看到第一次回答后**更换条件**设计，避免重复记忆同一数字。

## 4. 验证范围

这是 `initial_closed_book → targeted_reading → unseen_variant` 的一次**即时学习恢复测试**，不是长期记忆提升的因果证明。若要观察延迟保持，可在 3–7 天后再做一题真正新的、未公开题；届时仅允许闭卷作答，不提前重读。原 `EVALUATION_TASKS.md` 的 21 题已经公开，因此不拿它们当真人新题。 

**不需要读** `ANSWER_KEYS.md`、`COMPARATIVE_AUDIT.md` 或 `TEMPLATE_V3.md` 才能开始测试；这些是 reviewer 资料，会污染首轮回答。
