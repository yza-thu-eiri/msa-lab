# P3-C04 S01 · Start Card（历史启动卡）

**历史状态**：S01 已于 2026-11-11 完成架构设计 Review；S02 已于 2026-11-12 完成设计 Review。此卡仅保留当时的 S01 启动条件与手算材料，不再是当前入口。当前任务见 [S03_CODEX_HANDOFF.md](S03_CODEX_HANDOFF.md)。

> **本次任务**：从 C03 `block_ids` 到 Sparse Attention `O/LSE`，首先确定数据流、数学语义和 GPU Program 对输出的所有权。**不是直接开写 Triton**。

## 第一屏：你要记住的上下文

- C02 已实现最小 Dense FA2 Forward：一个 Query Tile 扫描连续 Key Tile，保留 FP32 `m/l/acc`，输出 O/LSE。
- C03 已实现 Index→BlockMax→Selection，输出 canonical `block_ids [B,N,Hkv,Ksel]`、`valid_count [B,N,Hkv]`。当前稳定配置 BK128 + Selection 4W。
- P2 已有两份**冻结且可读**的 PyTorch Oracle：`gathered_sparse_gqa` selected-only 与 `masked_dense_gqa` masked-dense，均使用与 C03 兼容的 block IDs。
- C04 首先要做一个**正确、可解释**的 GPU Sparse Main，之后才追求更成熟的硬件布局和性能。

```text
 Qmain [B,N,Hq,D]                       Kmain/Vmain [B,N,Hkv,D]
           \                                      /
            \ C03 block_ids [B,N,Hkv,Ksel]      /
             \ valid_count [B,N,Hkv]           /
               -> sparse token lookup + QK
               -> causal / tail / padding
               -> selected-only online softmax
               -> PV
               -> O [B,N,Hq,D], LSE [B,N,Hq]
```

## S01 现场只做三件事

**A. 语义恢复（learner 先说）**：固定一个 `(b,q,hq)`，它应该读取哪一行 block IDs？它对应哪个 KV head？从每个 block ID 怎么得到真正的 Key Token 位置？它什么时候不可见？最后 O/LSE 分别归谁写？

**B. Program ownership（双方推演）**：至少比较两个候选：按单 Query/Head 或 KV-group 组织小工作单元，以及按多个 Query 做二维 Tile。重要的不是立即选最快，而是指出“不同 Query 可能有不同 support”如何影响 Tensor Core 形状、Gather/Mask、CTA 数量和 K/V 复用。导师先展示机制与约束，最终设计由 learner 参与决定；可选择第三种合理方案。

**C. 确定 S02 最小实验合同**：只在 A/B 解决后确定一个 tiny fixture、一个 Kernel 目标、一个 Host 对照入口和顺序。不得先发散成数个 Kernel 后端或扫参数。

## 第一组用于推理的手算锚点（不是测试结果）

```text
N=12, block_size=4, Ksel=2; B=1, Hq=4, Hkv=2, G=2
Query q=8, hkv=0: block_ids=[0,2], valid_count=2
  block 0 -> token 0,1,2,3
  block 2 -> token 8,9,10,11  (causal 保留 8)
  effective tokens -> [0,1,2,3,8]

Query q=9, hkv=0: block_ids=[1,2], valid_count=2
  block 1 -> token 4,5,6,7
  block 2 -> token 8,9,10,11 (causal 保留 8,9)
  effective tokens -> [4,5,6,7,8,9]

Query heads hq=0,1 -> hkv=0; hq=2,3 -> hkv=1
```

这个 fixture 专门暴露：**同一 Query Tile 里的相邻 Query 可能不共享同一组 Key Token**。S01 无需计算真实浮点 O/LSE；只需要确认支持集合、shape、所有权和关键数据依赖。其他 Query 的合法 metadata 由 S02 再补齐，不能把这两行当完整输入。

## S01 通过标准

1. learner 能从给定 `(b,q,hq)` 正确定位 `hkv` 和 metadata row，列出有效 token；
2. 能指出 CUDA/Triton CTA 的 O/LSE 写回所有权，并识别不同 Query support 造成的实际问题；
3. 对候选实现有**可解释的第一版选择及保留假设**，明确为何不能仅凭直觉确定性能；
4. 落下一个紧凑的 S02 设计合同（尚无代码）。这是设计验收，不是要求立刻掌握全部 Sparse GPU 设计。

## 历史启动说明（S01 已完成，不要从此处重新启动）

以下启动句仅记录 S01 当时的启动方式；现在请使用 S03 handoff。原 S01 启动句：

> 开始 MSA P3-C04 S01。按仓库 `docs/course_context/courses/phase3/C04/S01_START_CARD.md`，先做 Sparse Main 的数据流与 CTA ownership 设计；让我们由我主导推理，暂时不要写 Kernel。

**本地工作区检查**（仅需要用 Codex / Git 时执行）：

```bash
git status --short --branch
git branch --show-current
git fetch origin
git rev-parse origin/learn/phase3
```

工作区已由 learner 报告 clean，但远端是否已经同步仍须现场核实。若在 `learn/phase3` 且没有未提交内容，可执行 `git merge --ff-only origin/learn/phase3`；若分支不同或无法 fast-forward，停止，先让 Codex 查明分歧，禁止 reset/force/stash 覆盖。**S01 不依赖 GPU/torch 环境或本地代码变更，可以直接在网页开始。**

## 文档入口

- [C04 TASK / S01–S05 / Gate](TASK.md)
- [C04 prepared task plan](task_plan.md)
- [C03 HANDOFF](../C03/HANDOFF.md)
- [C02 FA2 HANDOFF](../C02/HANDOFF.md)
- [固定语义 Reference](../../../../../src/msa_lab/reference/gathered_sparse.py) 与 [Mask 语义](../../../../../src/msa_lab/contracts/support.py)
- [课程教学协议](../../../../learning/COACHING_PROTOCOL.md)

**备课完成与课程激活必须分开**：只有真正开始 S01 学习时才更新 `CURRENT_STATE.md` 的 active chapter/task。
