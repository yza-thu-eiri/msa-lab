# W01–W07｜隔月回来时，从哪里重新接上思路？

> **用途**：可供 W90 复制到**原有**主稿开头或放在唯一阅读导航中。不是第八份知识教材，也不是测验答案纸。这些入口只说清各部分在做什么，不替代原有公式、实验或实际代码。每段下面链接固定 SHA 的正文，不从别的 Work 偷换历史数字。只在审查表标记需要修补的 Work 中插入；**W05 可以原样 KEEP**。

## W01 · 为什么多个头共享 K/V 后，反向传播还要额外小心？

注意力计算时，多个查询头（Q heads）可以读取同一组 Key 和 Value。算结果时各自读取没有问题；训练时，**这些头对同一个 Key/Value 的改动贡献必须相加，不能最后一个头覆盖前面的结果**。本节先在一个小例子中追踪每一步得到什么、哪个坐标表示原 token，再把数学公式对应到 Tensor 的轴。

进入：[W01 V2 Main §2–3](https://github.com/yza-thu-eiri/msa-lab/blob/f7fedbaccc91ffac686ed8bcd54efbecb460b19c/docs/knowledge/workstreams/W01/V2_MAIN_REVIEW.md)。如只忘记 `support`，先读该文 §1。

## W02 · 先挑几个块，不代表这些块里的所有位置都能读

Index 负责决定挑哪些块；Main 只读取这些块里**当前时刻允许看到**的位置。挑块要保证当前位置所属的块被选中；但最终块编号按从小到大排列，不再按评分排序。**有效块数和有效 token 数是两个数字**：本题需要先把选中的每个块展开成位置，再删除未来位置和越界位置。

核对三件事：**实际挑中了几个合法块？展开后能看到哪几个位置？有没有把当前位置本身算进去？** 三个问题分开核对，不靠背字段名。

进入：[W02 V2 Main §2](https://github.com/yza-thu-eiri/msa-lab/blob/6e9c1cb7290b9f316a8f3e708fd2b318792d802d/docs/knowledge/workstreams/W02/V2_MAIN_REVIEW.md)。其结果字段名分别为 `block_ids`（块编号）、`valid_count`（有效块的个数）、`effective support`（实际可读 token 的集合）。

## W03 · 为什么教 Index 选位置和正常预测，是两件不同的训练任务？

Main 使用已选中的位置计算注意力；Index 负责计算选哪些位置。模型正常预测下一个 token 有自己的误差，但在本项目的离散选块实现中，这项误差不会自动沿整数块编号告诉 Index 应该怎么选。因此额外计算 Routing-KL，让 Index 在**当前已经选中的位置内**模仿 Main 分配的概率。两种损失作用不同；更不能把 “Index 参与了选择” 等同于 “Index 一定收到正常预测的训练梯度”。

训练中断后继续则是另一件事：我们必须恢复的不只是当前权重，还包括**下一次如何更新、下一批用什么数据、下一次随机计算取什么值**。计数 `s` 表示已经完成 s 次更新，因此下一次是**第 s+1 次**计算；若规定 `s<5` 使用完整注意力，那么从 `s=4` 恢复先做第5次 FULL，完成后到 `s=5`，第6次才 SPARSE。所谓“前面的网络（backbone）”，在本节仅指产生 `x_attn` 输入的那部分模型，不能不解释就拿这个词替代因果路径。

进入：[W03 Main §1–3](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/REVIEW_CANDIDATES.md)；需要排查梯度泄漏时才进 [W03 Probe](https://github.com/yza-thu-eiri/msa-lab/blob/47da436e313d08f55cb429b56ad7f2c03f92c3d0/docs/knowledge/workstreams/W03/V2_STATE_AND_GRADIENT_PROBES.md)。

## W04 · 为什么 Index 明明一直更新，训练误差却不再下降？

这一组实验的异常是：Index 的参数持续改变，但它模仿 Main 注意力概率的误差（Routing-KL）长时间停在一个近似固定的水平。先不认定“模型没学习”或“模型容量不足”，而是分别检查：参数有没有真的更新、学习目标是否在移动、训练/评价数据是否是同一批，以及改变训练方式后相同目标是否改善。

**一定分清“在哪个数据集合上测到 0.205”**：只用 8 条数据与使用 32 条、同一 32 条里每步轮转 8 条都不是天然可比的实验。不要把参数变动直接当成结果变好。

进入：[W04 Main](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/FINAL_REVIEW.md)；想先自己设计判别实验，进入 [W04 Quick](https://github.com/yza-thu-eiri/msa-lab/blob/006f158ed0ec4c9eeef8c029c842dd4e01e025a5/docs/knowledge/workstreams/W04/V2_QUICK_RECALL.md)，**但现版 Quick 第1题已有候选提示，W90 应移至答后**。R4/R5/R8 的后续原始日志数值核验见 [R3 独立审查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md)。

## W05 · 为什么选得更接近原注意力，也可能让预测变差？

稀疏计算会丢掉一部分原来能够读取的位置。**丢掉的注意力权重有多少**，只说明有多少概率质量没留下；最终输出改变多少，还取决于这些位置携带的 Value 内容。继续传到词表预测时，还要看正确答案和其他候选词的分数怎么变。所以，“保留注意力权重最多”与“预测损失最低”不等价。

这一稿的定义、方程和真实实验比较已经比较完整，**不建议再附一份重复正文**。

进入：[W05 v4.1 Main](https://github.com/yza-thu-eiri/msa-lab/blob/a69958e519a6f79f8d92a1a295299b14e8441981/docs/knowledge/workstreams/W05/REVIEW_CANDIDATES.md)。

## W06 · 为什么两层网络切换成稀疏计算，不能只比两次损失？

模型有前后两层注意力，每层都能选择“读取所有过去位置（F）”或“只读取选中块（S）”。这样就有 FF（都完整）、SF（先稀后全）、FS（先全后稀）、SS（都稀）四种**执行状态**：它们可以使用同一份模型参数，不是四套模型。若想判断上一层切换是否影响下一层，必须从同一权重、同一数据出发一次只改一个层的执行方式。

另一个问题是是否分阶段切换更划算：不能只看第二次切换造成的瞬间波动，还要比较达到**同一个目标质量**一共花了多少训练时间/计算。检查历史结果时不要混淆“相同训练步数”和“相同最终质量”。

**最新默认入口**：[W06 V2 Quick](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/V2_QUICK_RECALL.md) → [W06 五章 Main](https://github.com/yza-thu-eiri/msa-lab/blob/c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd/docs/knowledge/workstreams/W06/INTEGRATED_STUDY_GUIDE.md)。旧 `QUICK_RECALL.md` 仍在仓库，但**不是**当前唯一推荐 Quick。

## W07 · 为什么每个线程算出的数字都合理，整段 GPU 程序仍然可能错？

GPU 同时安排许多线程计算。每个线程有自己的数，也可能与邻近线程交换寄存器里的值，或把中间结果写到大家都能读取的一块临时内存。**问题在于线程不保证按纸笔演算的先后顺序运行**：如果一个线程还没读完上一轮的旧值，另一个已经覆盖它，最后数值就会错误。

所以这里不要先背 `warp`、`shuffle`、`barrier` 的英文定义。先画清楚**每个线程这一轮读谁、写哪、谁要等谁**，再把这些操作映射到 CUDA 代码和性能成本。

进入：[W07 V2 Main §1–5](https://github.com/yza-thu-eiri/msa-lab/blob/65a4d388e8dad78402de8755159fee204fff8121/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md)。本文 §3 已经提供正确的“读旧值/写新值两次同步”代码，不需要重复添加整套推导。

---

**编辑约束**：这里是正式 W90 的小幅修订提案，不是授权已经修改上述冻结 SHA。正式整合时保留每个 Work 源码与历史实验的用词、数值、条件和来源；只在首次进入时提供必要的中文解释，不通过人为增加篇幅制造新的阅读障碍。
