# P3-C04 · Fixed-Support Sparse Main Forward（章节合同）

**动态状态唯一真源**：`docs/course_context/CURRENT_STATE.md`。本文件只定义章节范围、Study Units 与 Chapter Gate，不作为当前进度表。S01/S02 的实际学习记录见 C04 findings 与 Learner Notes；S03 的历史执行合同见 [S03 CODEX HANDOFF](S03_CODEX_HANDOFF.md)；下次恢复入口见 [task_plan](task_plan.md)。

前置：[C03 Gate/HANDOFF](../C03/HANDOFF.md)、[C02 Dense FA2/HANDOFF](../C02/HANDOFF.md)。固定语义 Oracle：`src/msa_lab/reference/gathered_sparse.py`（selected-only）；独立语义核查：`src/msa_lab/reference/masked_dense.py`；metadata 合同：`src/msa_lab/contracts/support.py`。历史 S01 启动卡：[S01 START CARD](S01_START_CARD.md)；S03 历史实现合同：[S03 CODEX HANDOFF](S03_CODEX_HANDOFF.md)；S04 已启动设计，见 [S04 Start Card](S04_START_CARD.md)。

## Chapter Question

**C03 已产生每个 [b,q,Hkv] row 的 canonical `block_ids`，怎样在 GPU 上只访问被选中的合法 K/V token，同时正确执行 QK、causal/padding mask、online softmax 和 PV，生成全部 Query Heads 的 O/LSE？**

这是从 C02 **连续遍历 Key Tile** 到 C04 **按不同 Query 的非规则支持集合 Gather** 的迁移；不只是给 Dense FA2 外面套一层 boolean mask。

## 完成的边界

### 输入、输出与数学语义

```text
Qmain [B,N,Hq,D]         Kmain/Vmain [B,N,Hkv,D]
block_ids [B,N,Hkv,Ksel] valid_count [B,N,Hkv]  # C03 GPU producer
block_size, Hq/Hkv=G (positive integer)

每个固定 (b,q,hq):
  hkv = hq // G
  select block_ids[b,q,hkv,:valid_count]
  expand: key_token = block_id * block_size + local_offset
  retain: valid_block && key_token < N && key_token <= q
  S = dot(Qmain[b,q,hq], Kmain[b,key_token,hkv]) / sqrt(D)
  P = softmax(S over retained tokens only)
  O[b,q,hq] = sum(P * Vmain[b,key_token,hkv])
  LSE[b,q,hq] = logsumexp(S)

Output: O [B,N,Hq,D], LSE [B,N,Hq] (natural log)
```

- **语义与性能严格分离**：有效支持集合是所选 block 的 causal token union。不可为了 Tensor Core 易用而额外计算完整 N×N score 或修改结果。固定支持集合只为隔离 Index/Selection 故障，S04 再接真实 C03 metadata。
- **Attention output 数值约定应显式核对**：P2 `gathered_sparse_gqa` 的 LSE 分配继承 q 的 dtype；C02 GPU 在线状态/LSE 使用 FP32。S02 确认 dtype、误差与容差，不把不同数值路径误认为 bitwise 等价，也不修改冻结 Oracle。
- **有效性合同**：`-1` 只作 slot padding；`valid_count` 必须与有效前缀一致；canonical block IDs 升序且无重复，local block 由上游保证。C04 必须仍执行 token 级 causal/tail mask。全有效 Query Row 应有非空合法支持，不能对空 Softmax 分母除零。
- **物理实现合同**：每个 O/LSE 位置唯一 CTA owner；选块不同的 Query 不能暗自假设同一个 Key Tile；CTA/warp 布局和是否按 Query Head 或 KV Group 组织，都应先在 S01/S02 讨论，而非在备课时锁定。
- **暂不要求**独立高性能 GQA group-reuse（C05）、Backward/autograd（C06）、生产级 Tensor Core 优化、Index/Selection Fusion、泛化式 work queue/runtime 或任意无效输入防御。

## Study Units

| Unit | 首要问题 | Learner 的核心工作 | 收口证据 |
|---|---|---|---|
| **S01 · System & Ownership** | 现有 C03 metadata、P2 Sparse Oracle、C02 FA2 如何拼接？不规则 support 对 CTA 的影响是什么？ | 自己恢复固定 Query 的 block→token→K/V→O/LSE 链；对比单 Query vs 多 Query / 分组 CTA owner，不预先定性能结论 | 画出模块边界、shape ledger、每个输出由谁写；确认一套最小可学习的候选设计，记录未决假设 |
| **S02 · GPU Dataflow & Minimal Fixture** | Gather 地址、slot/padding、tail、causal mask 怎样映射到一个程序实例？在线 m/l/acc 如何在非连续 Key 上保持正确？ | 对小型固定 support fixture 手工算 token IDs、mask、输出与共享/独立轴，之后才确认 Kernel 签名和 Tile/loop | 一份可复查的手算 fixture、地址及 mask ledger、单 Kernel / 单 Host / raw-run 的脚手架方案；无需跑 GPU |

| **S03 · Learner-Owned Fixed-Support Kernel** | 如何把 Selected K/V、QK、online softmax、PV 真正写成 Triton Forward？ | 主导核心 Gather、QK、mask、`m/l/acc` 重标定与唯一 O/LSE 写回；Codex 仅按授权准备机械脚手架 | 在 A4000 上固定支持集合与冻结独立 Oracle 对照；先基例再针对失败扩展，保存 raw run |
| **S04 · Correctness Scope & C03 Integration** | 不同 Query support、local/future/tail、GQA head 映射、动态 routing 的联合正确性是否成立？ | 解释并验证不同 row 不同选块、`-1`/`valid_count`、少量必要边界；将 C03 输出接给 C04（不改 S03 Kernel） | 固定 + 动态 Support，O/LSE parity；全支持与 Dense 语义对照；报告 FP16/FP32 numerical differences |
| **S05 · Performance & Gate** | Sparse Main 与合理 Dense GPU baseline 的真实成本如何比较？动态 Index→Selection→Main 总账如何记？ | 选择受控 Benchmark/Profiler 证据、解释 CTA/指令/访存/Launch 及有效稀疏度，不把单一算子速度冒充全链路收益 | raw samples + 条件/口径、关键对照与至少一次真实性能/故障归因；learner 复盘后才可关闭 Gate |

**S02–S05 Intra-CTA 并行性检查点（2026-11-11 learner Review 补充，属于原有单元而非新 Gate）**：S02 必须由 learner 解释逻辑 Tensor Tile 元素、Triton Program/CTA、Warp/Lane 的区别，给出 QK→mask/reduction→PV 的并行轴与跨 Key Tile 在线状态依赖；不预设真实线程映射或最优 Warp 数。S03 将此设计落实到唯一 learner-owned Kernel，能够解释协作/归约在哪里发生。S05 根据实际 TTGIR/PTX/资源/计时（视真实问题选 NCU）核对编译后的布局和并行效率，并由 learner 主导一次证据归因。C05 再针对 GQA 物理共享与布局效率优化；不要求在 C04 实现 warp specialization、异步 pipeline 或跨 CTA Split-K。

S01–S05 是课程单元，不是五套独立实现。S02/S03 只准备**一个可参数化 learner-owned Kernel 和一个 Host 测试入口**；新需求优先在此单实验延伸，避免防御性矩阵与重复后端。

## Chapter Gate（必须全部满足）

1. **Semantic correctness**：在相同有效支持集合上，O/LSE 与独立 PyTorch Oracle 对齐；causal、invalid slot、tail、至少一个 Query 间 support 不同的 Case、Hq/Hkv 映射可核验。FP16/FP32 差异按测量披露，不能假装 exact。
2. **Selected-only dataflow**：逻辑上只在选择的可见 token 上做归一化，源码能够审查未构造完整 N×N score；明确任何额外读取和物理计算（padding/coalescing）不等于真实算法 FLOPs。
3. **Ownership**：learner 能解释 Program→Q/O/LSE、slot→block→token、K/V group mapping、`m/l/acc` 和 masked store，不让多 CTA 未同步写同一 output。
4. **Integration**：fixed-support isolated path 与真实 C03 metadata 分别验证，联合链路 Index→Selection→Main 能按接口运行；不因此认为 Backward 已完成。
5. **Performance evidence**：有预热、稳定性/多样本、设备/版本/输入/有效稀疏度、Event/Graph/Host 的清晰测量口径；和**GPU 上合理的高效 Dense baseline**比较，并单列 Index/Selection/metadata 成本。不能用慢 Python P2 Reference 证明 GPU 加速。
6. **Learning evidence**：learner 参与设计和核心代码，能够审查真实证据、辨别哪些性能机制尚未证明；Gate 必须由 learner 确认。不是要求代码 100% 手敲或达到 production 性能。

## 执行纪律

- S01 **只做架构设计讨论**；不预先写最终 Kernel，不直接把方案 A/B 的胜负或固定 Tile 数写成答案。
- 有意义的初始布局、参数、支持率和误差容差由 S01/S02 确定；性能参数搜索不是 S03 correctness 前置。
- P2 Reference、C02 FA2 和 C03 Index/Selection 作为**只读源/Oracle/接口**；不修改或复制多份核心代码。
- 原始 A4000 数据由 learner 亲自运行并先观察，除非该次明确授权 Codex 代跑；命令、环境、stdout/stderr、exit code、源码快照保存在唯一实验目录。
- 动态课程进度只写 `docs/course_context/CURRENT_STATE.md`，本章 `task_plan/progress/findings` 是准备及历史记录。

## 当前入口

当前 Study Unit、active task 与动态进度只以 [CURRENT_STATE.md](../../../CURRENT_STATE.md) 为准。S01/S02 已收口，S03 learner-owned Kernel 已在 `n34`/`n256` fixed-support GPU correctness 验收并归档，原始证据见 `runs/p3_c04_sparse_main_learner/`；不要重新执行 S01 Start Card 或 S03 脚手架准备。**2026-11-13 已完成 R1/R3/R4 复习并启动 [S04 Start Card](S04_START_CARD.md)**；当前仅设计 B>1 的最小补充测试与 C03 动态集成边界，尚无新 GPU 证据，C04 Gate 未通过。学习错误与复习题见 [S03 Learner Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。
