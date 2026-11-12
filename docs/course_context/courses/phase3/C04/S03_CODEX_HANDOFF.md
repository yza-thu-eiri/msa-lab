# P3-C04 S03 · Fixed-Support Sparse Main — Codex Handoff

> **历史 Handoff（2026-11-12 当日收口）**：本文件的“未实现/未编译/待运行”均描述 S03 开工时的前置状态，不是当前结论。Learner 已完成 Kernel，并在 `n34` / `n256` 上通过两份 Oracle O/LSE 验收；真实证据与源码见 `runs/p3_c04_sparse_main_learner/`、[C04 progress](progress.md)、[学习复盘](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。`CURRENT_STATE.md` 仍以本 Handoff 作为恢复上下文入口，但**不得重新执行脚手架准备步骤**；S04 未激活，C04 Gate 未通过。


**Active task**：以 docs/course_context/CURRENT_STATE.md 中的 active_task 为准。本文件是当前 S03 的执行合同。  
**目标**：在固定、由 Host 构造的 Selection metadata 上，完成一个 learner-owned Triton Sparse Main Forward；先不接真实 C03 GPU producer。  
**重要边界**：没有 Kernel correctness、compile、GPU、benchmark 或 profiler 证据。所有 Tile/dtype 配置均为实现候选，不是实测结论。

## 固定本地 Checkout（禁止自动创建 Worktree）

- 本仓库默认采用**同一个既有本地工作目录**的 Codex **Local** 模式，连续学习与调试在该目录完成。Worktree/Cloud 不是默认选择；未经 learner 单次明确授权，不执行 `git worktree add`、不创建新的 worktree/clone/分支或迁移工作目录。
- Codex App 的 Local / Worktree 是**启动会话时的环境设置**，本文件不能代替 UI 选择。若会话已在 Codex-managed worktree 中启动，应停止新文件修改，向 learner 报告；通过 App 顶部 **Hand off → Local** 安全迁移后继续，不要直接删除 worktree。
- 修改源码前打印并核对 `pwd`、`git rev-parse --show-toplevel`、`git branch --show-current`、`git status --short --branch` 与 `git worktree list`；由 learner 核对 `--show-toplevel` 是否等于其日常使用的原始 checkout 目录。不能仅凭分支名判断工作目录正确。检测到 worktree 路径或未确认原始目录，停止并说明，不擅自改动。
- 原工作目录如有未提交改动，先报告并等待 learner 处理；不要为了规避 dirty worktree 而自行创建隔离 checkout。

## 0. Codex 开工顺序与安全检查

先读取：

1. AGENTS.md
2. docs/course_context/CURRENT_STATE.md
3. docs/learning/COACHING_PROTOCOL.md
4. 本文件
5. docs/course_context/courses/phase3/C03/HANDOFF.md
6. docs/course_context/courses/phase3/C02/HANDOFF.md
7. runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py
8. src/msa_lab/reference/gathered_sparse.py、src/msa_lab/reference/masked_dense.py、src/msa_lab/contracts/support.py
9. runs/p3_c03_selection_learner/selection_experiment.py（只核对 producer metadata dtype/shape/contract）

在任何修改前：

- 检查 git status --short --branch、git branch --show-current、本地 HEAD 与 origin/learn/phase3。
- 只允许在 learn/phase3 工作；分支不符、working tree dirty、远端分歧或无法 fast-forward 时停止并报告，不切分支、不 stash、不 reset、不覆盖用户工作。
- 工作区干净且分支正确时，才可按仓库规则 fast-forward 到远端；不要 commit/push，除非用户另行明确授权。
- 不安装/升级 Python、PyTorch、CUDA、Triton 或驱动。

## 1. 全链路位置：用户列出的六步属于两个章节

正确的 Producer → Consumer 边界：

| 阶段 | 计算 | 产物 | C04 是否实现 |
|---|---|---|---|
| C03 Index | Index Q/K Tile → Index QK → causal BlockMax | Midx [B,N,Hkv,Nb] | 否，已完成 |
| C03 Selection | Midx → Top-k / local 强制入选 / canonicalize | block_ids [B,N,Hkv,Ksel]、valid_count [B,N,Hkv] | 否，已完成 |
| C04 Sparse Main | 消费 metadata → Main K/V Gather → Main QK → token mask → Online Softmax → PV | O [B,N,Hq,D]、LSE [B,N,Hq] | **是，当前任务** |

必须区分：

- C03 的 Index QK 使用低维 Index 表示，目的是给候选 Block 打分。
- C04 的 Main QK 使用真正的 Qmain/Kmain，目的是在已选 Token 上计算 Attention。
- Midx 是 Block 分数，不是 Main Attention Score，也不是 C04 输入。
- C04 输入是最终 block_ids/valid_count；不重做 Index、BlockMax、Top-k 或 Selection。
- C04 不先生成一份全局 selected-K/V 中间 Tensor。block-id 展开、Main K/V Gather、Main QK、Mask、Online Softmax、PV 在**同一个 C04 Sparse Main Kernel launch** 中完成。
- C03 Index 与 Selection 仍保持独立 producer 阶段；**不做 C03→C04 跨阶段 Kernel Fusion**。这不是全链路融合实验。

### 三类 ID 不要混淆

- C04 Program/CTA ID：确定当前 CTA 拥有哪个 (b,q,hkv) 输出 row。
- block_ids[...,slot]：C03 选中的 Main Key Block 编号。
- slot：metadata 中的选择槽位；token_id：Block 展开后真正的序列 Token 位置。

## 2. 已由 learner 确认的架构决策

### Ownership 与 GQA

- 一个 Program/CTA 负责一个 (b,q,hkv)。
- G = Hq / Hkv 个 Query Heads 共享当前 row 的 Selected K/V 与 support。
- 组内每个真实 Query Head 独立计算 Score、Softmax、m/l/acc、O 与 LSE。
- CTA 数量为 B*N*Hkv；每个 O/LSE 位置只有一个 CTA owner，不做跨 CTA partial-O reduction。
- 当前不把多个 Query 合并到一个 CTA；相邻 Query 的 support 可能不同。
- KV-outer / reverse worklist 是后续架构假设，不是当前 C04 实现目标。C05 的 GQA 物理复用再基于已验证路径讨论。

### Block 遍历与 Mask

- slot 只遍历 0 ... valid_count-1 的有效前缀。
- 每轮处理一个完整的数学 Selected Block；第一版候选 block_size=16、BLOCK_N=16。两者当前数值相同只是首版选择，不是永久等价关系。
- valid_count 与 block_ids 的有效前缀一致；有效 ID 升序、无重复，-1 只出现在尾部 padding。
- token_id = block_id * block_size + offset。
- 同一个 Token-valid 条件同时用于 K/V masked load 与 Score masking：Load 的无效填充值是 0；Score 的无效填充值是 -inf。填充值不同，不代表两套语义 Mask。
- Token-valid 至少要覆盖序列尾部 token_id < N 与 causal token_id <= q；有效前缀中的 block ID 必须非负。
- C03 canonical Selection 只选择当前 Query 至少有一个可见 Token 的 Block，且 local block 强制入选。因此按完整 Selected Block 遍历时，每轮至少有一个有效 Token，不需要额外的 all-masked-block 分支。
- 若未来将一个数学 Block 再拆成更小物理 Tile，子 Tile 可能全无效；届时应跳过该子 Tile，不能对全 -inf Score 执行普通 Online Softmax 更新。

### Attention 与在线状态

- QK：逻辑形状 [G,D] @ [D,BLOCK_N] -> [G,BLOCK_N]，沿 D 收缩。
- Softmax：每个 Query Head 独立沿 Key 轴 BLOCK_N 做 max/sum。
- PV：逻辑形状 [G,BLOCK_N] @ [BLOCK_N,D] -> [G,D]，沿 Key 轴收缩。
- 语义状态：m/l [G]，acc [G,D]。acc 是沿 Key 轴累计的、尚未归一化的 Value 加权向量；不是每个 Key 位置的权重/缓存。D 是 Value 特征维度。
- 每轮跨 Selected Block 顺序更新 Online State；Tile 内 QK、Softmax reduction、PV 的并行由 Triton layout/compiler 决定。
- 最终 O=acc/l，LSE=m+log(l)，LSE 使用自然对数。
- QK/PV 优先用 tl.dot；Softmax 的 max/sum 仍是独立 reduction。当前不手写显式 D 维乘法归约。
- 逻辑 [G,D] 与物理 Dot Tile 不能混为一谈；不凭 num_warps 或逻辑元素数推断具体 Lane 分工。

## 3. C02 代码复用边界

C02 learner-owned Dense FA2 源码：

runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py

其中 dense_fa2_forward_kernel 已完成 learner-owned Dense Forward，并在 C02 有 correctness、TTGIR/PTX/资源与 timing 证据。

**复用的是算法与计算模式，不是调用旧 Kernel：**

- 参考 QK tl.dot、FP32 m/l/acc、alpha 重标定、概率转 FP16 后 PV tl.dot、O/LSE 写回的已学习模式。
- C02 连续遍历 K/V Tile；C04 必须把这部分改为根据 block_ids 的 Selected Block traversal 和 Main K/V Gather。
- C04 还需加入 GQA group mapping 与 causal/tail Token mask。
- C02 的示例 VO_COLS=32 是它自己的 Dv 配置；**不能照抄为 C04 的 V/O 维度**。本次 C04 Fixture 中 Q/K/V/O 的 Head Dimension 均为 64。
- 不要在 C04 Kernel 中嵌套调用 C02 的 dense_fa2_forward_kernel。它是拥有自己 Program ID/输出所有权的独立 Kernel entry，不是可直接调用的子 Kernel。
- 当前不抽取复杂公共 helper；先由 learner 在一个新 Sparse Kernel 中迁移必要计算结构，等正确性与真实重复需求出现后再考虑 @triton.jit helper。
- C02 源码与历史 raw run 只读，不改写、不覆盖。

## 4. P2 Reference 与 C03 metadata 的复用边界

冻结只读：

- src/msa_lab/reference/gathered_sparse.py：gathered_sparse_gqa，selected-only Oracle；根据 block_ids 生成 support，不接收 valid_count。
- src/msa_lab/reference/masked_dense.py：masked_dense_gqa，独立 masked-dense 语义核查。
- src/msa_lab/contracts/support.py：固定 Selection 的 support/metadata contract。

C03 Selection 真实 producer：

- runs/p3_c03_selection_learner/selection_experiment.py
- triton_select_blocks 分配 block_ids 与 valid_count 的 dtype 均为 torch.int64。
- C03 canonical contract：有效前缀、升序、无重复、尾部 -1 padding、local block 强制入选；每行非空。
- C04 S03 的 Host fixture 也使用 torch.int64，以匹配 C03 producer；不要在没有明确理由时私自把接口改成 int32。

## 5. S03 固定接口合同

### Host entry（实验脚本内）

建议接口名：sparse_main_forward

输入：

| 参数 | Shape / dtype | 合同 |
|---|---|---|
| q | [B,N,Hq,D], FP16 | Main Query |
| k | [B,N,Hkv,D], FP16 | Main Key |
| v | [B,N,Hkv,D], FP16 | Main Value |
| block_ids | [B,N,Hkv,Ksel], int64 | 固定 support metadata；有效前缀后为 -1 |
| valid_count | [B,N,Hkv], int64 | 每个 (b,q,hkv) 的有效 block 数 |
| block_size | Python int | 数学 Key Block 宽度 |

输出：使用现有 msa_lab.backends.base.AttentionOutput：

| 字段 | Shape / dtype | 合同 |
|---|---|---|
| output | [B,N,Hq,D], FP16 | Sparse Main Attention output |
| lse | [B,N,Hq], FP32 | scaled Score 的 natural-log LSE |

首版约束：Q/K/V 同设备、同 dtype、CUDA FP16、contiguous；metadata 同设备、int64、contiguous；Hq % Hkv == 0；每行 1 <= valid_count <= Ksel。不做任意 stride / dtype 的泛化，不接入 backend registry 或 TinyLM model。

### Triton Kernel entry

- 一个新的 learner-owned @triton.jit Sparse Main Kernel。
- 设备指针输入：Q/K/V、block_ids、valid_count；设备指针输出：O、LSE。
- 传入必要的 shape/stride/scalar；Host 负责分配输出和启动。
- Program ID 到 (b,q,hkv) 的具体展开方式是 S03 第一个 learner-owned 代码检查点；Codex 不得替 learner 预先决定或写好。
- Kernel 内部按 valid_count 遍历 selected slots；不把 Midx、预先 gather 的 K/V、dense support mask 作为输入。
- 不在 S03 实现 C03 producer、Index、BlockMax、Selection 或 C03→C04 fusion。

## 6. 第一版 GPU Fixture（Host 构造，不启动 C03）

固定参数：

| 参数 | 值 |
|---|---:|
| B | 1 |
| N | 34 |
| Hq | 4 |
| Hkv | 2 |
| G | 2 |
| D | 64 |
| block_size | 16 |
| n_blocks | 3 |
| Ksel | 2 |
| Candidate BLOCK_M | 16 |
| Candidate BLOCK_N | 16 |
| Candidate num_warps | 4 |

每个 hkv group 使用同一套 canonical support pattern，但 Q/K/V 数据按 head/group 有独立随机值，以检查 head/KV-group 地址映射：

| Query q | block_ids | valid_count | 因果可见的选中 Token |
|---|---|---:|---|
| 0–15 | [0,-1] | 1 | Block 0 中 token <= q |
| 16–31 | [0,1] | 2 | Block 0 全部 + Block 1 中 token <= q |
| 32 | [0,2] | 2 | Block 0 全部 + Token 32 |
| 33 | [1,2] | 2 | Block 1 全部 + Token 32、33 |

这个 Fixture 满足 local block 入选、升序、无重复、-1 尾部、每行非空；q=32 与 q=33 的 support 不同；覆盖 causal、tail、padding、两个 KV groups 与四个 Query Heads。

输入用固定 CPU seed 生成非退化随机 FP32，再转 CUDA FP16；不得用零/常数数据作为唯一 correctness case。

**纸面语义锚点**仍保留在 findings.md：N=11, q=9, block_size=4, block_ids=[0,2,-1], valid_count=2，展开 [0,1,2,3] 与 [8,9,10,11]，有效 Mask 1111/1100。它用于恢复地址/Mask 语义，不另建 tiny dot kernel。

### Oracle 与比较口径

- 同一固定 block_ids 分别送入冻结 gathered_sparse_gqa 与 masked_dense_gqa，先核对两份 Oracle 的 O/LSE 语义一致。
- 为得到 FP32 Reference LSE，Oracle 输入使用与 GPU 输入数值相同的 FP16 Tensor 转 FP32（不是重新采样）；P2 Reference 输出 dtype 随 Q dtype，因此 FP32 输入使 Oracle O/LSE 为 FP32。
- GPU O 为 FP16，比较时转 FP32；GPU LSE 为 FP32。报告 O/LSE max absolute error、relative error 与 mismatch 数。
- 初始容差可沿用 C02 correctness 的 rtol=atol=2e-2 作为首轮诊断门槛；它不是已经证明足够或最优的 C04 最终容差。失败时先定位误差，不得擅自放宽容差或修改 Oracle 来迁就 Kernel。
- valid_count 与 block_ids 有效前缀一致性由 Fixture/Host 检查；Oracle 本身不消费 valid_count。

## 7. 物理 Tile 与数值配置：候选，不是事实

- 真实 G=2；初始计算 Tile 候选 BLOCK_M=16，因此需要 14 行安全 padding；只有真实 G 行拥有输出，padding 行绝不写回。
- BLOCK_N=16、D=64、num_warps=4 是当前首轮候选。
- Q/K/V FP16；QK 与 PV dot 的累加、在线 m/l/acc 使用 FP32；PV 前概率按 C02 路径转 FP16；O FP16，LSE FP32。
- Padding Query 行不能因全 -inf Score 产生 NaN；必须采用数值安全的 dummy row/计算处理，且不写回这些行。
- tl.dot 的实际合法性、Layout、是否生成 MMA/Tensor Core 指令、寄存器/Shared Memory/occupancy 都未验证。不得从 BLOCK_M=16 或 num_warps=4 推断硬件映射/性能。
- 若当前 Triton/SM86 编译约束与候选冲突，先给 learner 看精确约束/错误，再共同调整；不得静默改变 CTA ownership 或引入 KV-outer。

## 8. Codex 权限与本轮交付

### Codex 可以做

1. 检查 branch/worktree 和相关源码，确认 C02/C03/P2 合同。
2. 在 runs/p3_c04_sparse_main_learner/ 建立**一个**实验脚本与一个 run_experiment.sh。
3. 准备机械部分：固定 Fixture 构造、Host shape/dtype/device/contiguous 校验、冻结 Oracle 调用、输出缓冲区分配、误差报告、raw-run 日志记录。
4. 建立一个单一 Triton Kernel entry 的签名/参数/TODO 骨架，但核心计算位置必须留给 learner。
5. 提供实际运行命令、预期观察点和文件说明；等待 learner 自己实现核心逻辑。

### Codex 不可以做

- 不得实现/补全/重写 learner-owned 的 Program ID mapping、Q/K/V 地址、Selected Block Gather、causal/tail mask、QK、Online Softmax 更新、PV、O/LSE stores。
- 不得生成完整 Kernel、替 learner 决定未完成的局部 Tensor decomposition，或把本 handoff 直接翻译成整段实现代码。
- 不得修改 C02/C03 实验源、P2 frozen Reference、support contract、src/msa_lab/kernels/、model/backend integration。
- 不得接入真实 C03 producer，不得实现 C03/C04 跨阶段融合、KV-outer、union gather、跨 CTA split-K、backward 或性能优化。
- 未获本轮明确授权，不运行 GPU、Triton compile/warmup、测试、benchmark、Profiler、训练或下载；不安装/升级依赖。
- 不 commit/push；不覆盖 learner 的本地改动。

### 预期文件

- runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
- runs/p3_c04_sparse_main_learner/run_experiment.sh
- 实际运行后产生唯一时间戳 raw-run 目录；本轮只准备，不产生伪造的 run/evidence。

### S03 第一轮只做一件事

完成机械脚手架后停止。把以下内容交给 learner 审阅：

- 新增文件与函数输入输出；
- Host fixture 的逐行 metadata；
- Oracle 对照方式；
- Kernel entry 的参数和 TODO 边界；
- learner 下一步要亲自完成的 Program ID → (b,q,hkv) 映射。

**不要继续替 learner 写 Kernel。**

## 9. S03 完成条件（不是 C04 Gate）

- learner 完成单个 Sparse Main Kernel 的核心实现；
- 固定支持集下 O/LSE 与两份独立 Oracle 对齐，原始输出和退出码可回查；
- causal/tail/invalid slot、GQA mapping、query-specific support 得到覆盖；
- learner 能解释 Program ownership、Gather 地址、QK/Softmax/PV 轴、在线状态与 padding 行处理；
- 未运行的编译、correctness、性能项目保持明确未验证。

之后 S04 才接入真实 C03 block_ids/valid_count；S05 才分析编译布局与性能。

## 可直接发给本地 Codex 的启动指令

> 我们在 yza-thu-eiri/msa-lab 的 learn/phase3 分支继续 P3-C04 S03。先严格读取 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md 和 docs/course_context/courses/phase3/C04/S03_CODEX_HANDOFF.md，再按 handoff 指定路径核对 C03/C02/P2 源码。先检查 branch/worktree；不安全就停止。
>
> 本轮只准备 runs/p3_c04_sparse_main_learner/sparse_main_experiment.py 和 run_experiment.sh 的机械脚手架：固定 N=34 Fixture、Oracle、Host 输入检查/输出分配/误差报告、raw-run wrapper，以及一个保留核心 TODO 的 Triton Kernel entry。**不要实现 Program ID mapping、Gather、Mask、QK、Online Softmax、PV 或 stores；这些由我亲自写。**
>
> C02 Dense FA2 只作为计算模式参考，不嵌套调用旧 Kernel；C03 Index/Selection 不重做；S03 不接真实 C03 producer、不做跨阶段 fusion。不要运行 GPU、compile、tests、benchmark、profiler，不安装依赖，不 commit/push。完成脚手架后停下，向我报告文件、接口、Fixture、TODO 边界和我下一步需要亲自实现的第一个问题。
