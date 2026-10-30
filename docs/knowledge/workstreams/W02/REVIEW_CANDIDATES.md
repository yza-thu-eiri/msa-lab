# W02 · REVIEW_CANDIDATES：只补既有总结中值得新增的恢复入口

> 候选 Review，**不是第二份 C03 Closure**，也不覆盖 [P2-C03 现有收尾](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) 或 [PyTorch API Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md)。在 W90 中决定是否纳入正式知识体系。

## A. 分清“评分空间、选块元数据、有效 Token 支持集”

**最小心智链**：Qidx/Kidx 的 scaled token score `[B,N,Hkv,N]` → causal mask → BlockMax `Midx[B,N,Hkv,Nb]` → local-aware top-k → canonical `block_ids[B,N,Hkv,k]` → block 展开 ∩ causal 可见 → effective token support → Main O/LSE。

这里至少有两个不能混的尺寸：`Nb` 是 key blocks 数，`valid_count` 统计已选合法 **block slots**；对某个 query，current local block 的因果可见前缀可能远小于 `block_size`。即使两个 query 拿到同一 raw block ID，它们可读的 key tokens 也可能不同。后续 GPU 设计不能直接拿 `k*block_size` 当实际 token 数。

**重新提取问题**：如果一个 query 处在 block 起点，它的 selected local block 有多少个 causal token？为什么 `valid_count=2` 不能推出恰有 `2*block_size` 个 key 被读取？

回查：[C01 contract](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md)、[C02 Selection](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)、[Phase1 support consumer](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py)。

## B. 从 relevance ranking 到 canonical metadata 是两个不同操作

**最小心智链**：只在临时 ranking 值把 local 写为 `+inf` → stable 降序按 relevance 取总共 `k` 个 → 选中值为 `-inf` 的位置标无效 → 对无效 ID 暂赋 `Nb` → 按 block ID 升序 → 把 `Nb` 变 `-1` 置尾。分数 ties 由 stable 排序保留低 block ID 优先。

**历史真实摩擦**：需要分清 `sort.values` 代表 score、`sort.indices` 代表 block ID；`scatter` 要整数 index 而不是布尔 mask；以及为什么不能让 `-1` 在升序排序前进入列表。原有 API Notes 已保存实际语法，未来不用为了这个再抄一篇教程。

**重新提取问题**：为什么 local 已经有普通 relevance 还要临时设为 `+inf`？为什么不能先把非法 block ID 设 `-1` 再排序？为什么 local 的 `+inf` 不应被视作非法数值？

回查：[C02 语义合同](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)、[API Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md)。

## C. 三个单元能独立工作，不代表 Module 集成已经正确

**最小心智链**：`nn.Module` 持有 Main 与 Index projection **Parameter**；每次 forward 从 `x_attn` 产生两条临时 Tensor 流；C01/C02 产出 block metadata；Main 不关心它来自真实 Router 还是 fixed fixture；在唯一公共合同 `block_ids` 汇合。

**历史真实设计转折**：C03 Closure 明确记录，困难不在 C01/C02 数学，而在 `Parameter ownership → 中间 Tensor → consumer → public input/output → fixed control`。设计固定选择注入使两种错误可隔离：fixed 也错倾向 Main/integration；fixed 对而 real 错倾向 Index/selection。不能直接从总输出定位谁错。

**重新提取问题**：如果决定把 C02 算子换成 Triton Kernel，为什么 Main 和 TransformerBlock 不应该跟着改变接口？当 real path 输出错误，你会在哪个边界设置 fixed control？

回查：[C03 Closure §3–4](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)；主张账见 [CLAIMS](CLAIMS.md)。

## D. 两种“合同严格性”和两种“历史时间”不应被误合并

**Producer/consumer 非对称**：C02 自身承诺返回 canonical ID 升序；Phase1 的 fixed support validator 允许未排序但合法的 block IDs。若总结成“Main 拒绝所有 unsorted metadata”，就是错误加强；若总结成“C02 可以不排序”，又是错误放松。

**历史代码切面**：C03 Closure 只证明 one-layer forward；现有模型源码有 Full/Sparse、KL 等后续功能。后来新增功能不意味着 C03 当时已验证 Routing-KL 梯度，更不代表已达到 production kernel。看 C03 历史要使用 C03 自己的证据范围。

**重新提取问题**：为什么 producer 可以提供比 consumer 所要求更强的 canonical 约定？如果现在要测试 C03 当年的集成成果，哪些当前 code paths 不能拿来倒填旧结论？

回查：[C02 生产者](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)、[Phase1 消费者](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py)、[C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)。

## 保持等级与归位建议

- 以上都是**可恢复的机制问题与历史学习难点**，不是本次新增的 learner 作答或跨周记忆实测；当前保持等级一律 unknown。
- 正式 Review 如果已经能由 [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) 充分覆盖，则只添加前述 A/D 的新关联链接，避免复制 C03 的 11 节内容。
- 面向后续 P3 GPU Kernel 的高价值迁移是 **A：实际 support 与 work 估算**、**B：selection metadata 和 deterministic tie**；面向 P4 planner 的高价值迁移是 **C：producer/consumer ownership**。
