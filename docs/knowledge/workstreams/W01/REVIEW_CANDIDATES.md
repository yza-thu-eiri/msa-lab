# W01 · 精炼复习候选（供 W90 挑选，非正式 Review）

> **使用原则**：P1 已经有完整的 [技术 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md) 和 [Learner Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md)。本页只建议 **5 张快速恢复/跨阶段迁移卡**，不再重复讲一遍 P1 数学、全部代码和测试流水。每张附原来源；W90 应优先引用已有正文。

## 卡 1：我拿到的是 selected block，还是可供 Main 读取的 token？

**恢复问题**：某一 query 选了一个未来 block，为什么它有时合法、有时必须报错？

**最小模型**：raw `block_ids [B,N,Hkv,Ksel]` → 选块的 token 区间 → clip 最后 partial block → causal `k<=q` → 当前 row 的 effective token support。一个未来块可以是 no-op，但**整个 row 的最终 support 不能为空**。raw IDs 无序和 selected token index 升序两件事不冲突。

**迁移消费者**：P2 Selection/canonical adapter 需要继承的是这个可见性语义，而不是当前 C03 的循环/索引方式。

回查：[CLAIMS P1-01–03](CLAIMS.md)；[C01 task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C01_SUPPORT_TASK.md)。

## 卡 2：一个 KV group 的共享轴在哪里？

**恢复问题**：组内多个 query heads 的 K/V 共享，为什么 O/LSE 仍分别计算？为什么数学 GQA 不保证显存 IO 减少？

**最小模型**：`Hq=Hkv*G`，从 Q 的连续 Hq head 排列解释成 `[Hkv,G]`；`Q_group [G,D]` 对同一 `K_selected [M,D]` 产生 `S [G,M]`，在 M 轴归一化，每个 query head 得 `O [D]`、`LSE scalar`。共享数学 operand 不等于 kernel 物理只搬一次——expanded head 还可能 materialize。

**迁移消费者**：后续 Tensor view、tile/KV staging、真实 kernel IO 预算，必须分开讨论形状语义与搬运证据。

回查：[CLAIMS P1-04–07、13](CLAIMS.md)；[C02](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C02_MASKED_DENSE_TASK.md)、[C03](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md)。

## 卡 3：dQ 为什么覆盖写回，dK/dV 为什么跨 row 累加？

**恢复问题**：两个不同 query 看中了同一个原 token，backward 写回时能不能直接赋值？

**最小模型**：本 row 的 Q 对应唯一 owner，可以把 `dQ_group [G,D]` 映回原 Hq 位置；同一个 K/V token 可能被多个 query、多个同组 query-head 消费，因此 `dK_selected/dV_selected [M,D]` 要 `scatter-add` 到原布局。全部 effective support 外的 K/V gradient 保持 exact zero。固定 discrete block selection 本身不求导。

**容易混淆**：一个 row 内 index unique ≠ 全部 queries 之间目标位置 unique；PyTorch 的 `=` 或 `+=` 是 ownership 决策，不只是语法。

**迁移消费者**：P2 routing 梯度 owner 与后续 sparse backward metadata，不应以 P1 的 fixed-selection dK/dV 去替代 selection learning 的梯度。

回查：[CLAIMS P1-09–10、12](CLAIMS.md)；[C04](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md)。

## 卡 4：LSE 是状态，还是一个需要求梯度的输出？

**恢复问题**：如果 attention 只输出 `O`，和同时把 `LSE` 返回给 loss，dS 有什么区别？

**最小模型**：LSE 可以作为 backward softmax reconstruction 使用的 saved state；**只有作为可微输出收到显式 `grad_lse` 时**，它才额外向 score 贡献梯度。单 token support 的 output-only 路径对 scores 的梯度为零；但显式 LSE upstream gradient 可以让 score gradient 非零。

**迁移消费者**：未来 fused attention/kernel 的返回值与 backward ABI，要先明确谁真的消费 LSE，不能因为 forward 算过就默认其梯度从某个 loss 进入。

回查：[CLAIMS P1-08、11](CLAIMS.md)；[C04](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md)。

## 卡 5：一次“Sparse 少算却更慢”的证据到底证明什么？

**恢复问题**：为什么在 A4000 的 tiny FP32 测试里，gathered 的 Main FLOPs 少约 2.65 倍，运行仍更慢？

**最小模型**：数学 `FLOPs/bytes/AI` 估算有效 support 的计算下界；透明 gathered Reference 包含 Python 逐 row 控制、动态 indexing、DtoH/sync、小矩阵和大量 tiny kernels，执行开销可超过节省。CUDA Event 用于端到端设备计时样本；Profiler 表定位算子/运行时成本；timeline 展示调度空隙。**三者不互相替代**。

**迁移消费者**：P3 的 kernel/tile 性能讨论应重新定义 input shape、dtype、scope 与 device evidence；不能拿 P1 tiny Reference 的慢推论“稀疏注意力不值得做”。

回查：[CLAIMS P1-13–16](CLAIMS.md)；[C05 freeze](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C05_FREEZE.md)。

---

## 与你个人学习证据的关系（不提前判定）

[Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) 记录了历史上 GQA、softmax 和 FLOPs/AI 边界比较熟悉，而 LSE 双角色、backward 全局 ownership、axis layout、Profiler 检索和部分 API 仍易混淆。上述卡 1–5 是 **未来自然使用时可以做 cold recall 的候选**；它们**不是本次已经进行了无提示抽检**。

如果只能保留一个 Review 入口：应继续使用已有的 **Phase1 Summary + Learner Retrospective**。本页只是在新知识消费者出现时补一张可定位的恢复卡，不推动修改原文。
