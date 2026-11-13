# P3-C04 S04 · 本地 Codex Handoff：真实路由集成与 Full-Support 正确性准备

> **状态：READY FOR LOCAL CODEX PREPARATION；未运行 GPU；S04 尚未 PASS。**
>
> 2026-11-13 依据 C04 [TASK](TASK.md)、[S04 Start Card](S04_START_CARD.md) 与 [Course Case Audit](S04_CORNER_CASE_AUDIT.md) 制定。**网页 GPT 负责技术方案和结果审查，本地 Codex 只负责 Host/Fixture/Runner 的机械集成，learner 负责实际运行、观察原始证据与关键归因。** 不再向 learner 出 Host API 或人工 Fixture 构造题。

## 0. 预检与安全边界（任何源码修改前必须执行）

1. 在**原有本地 checkout 的 Codex Local 模式**开始，不新建 worktree / clone / branch。打印 `pwd`、`git rev-parse --show-toplevel`、`git branch --show-current`、`git status --short --branch`、`git worktree list`。向 learner 确认这是其日常使用的目录；有未提交改动必须先报告并停止覆盖，禁止重置或清理。目标课程分支 `learn/phase3`，不要擅自切分支。
2. 安全核对与 Git 同步：从 remote 读取最近的 `CURRENT_STATE.md`、此 Handoff 与章内计划；若本地与远端有差异，先报告并提出安全 fast-forward，不自动覆盖本地变更。保留并核对历史 S03 正确性源码/Raw Run；不重复执行 S01–S03。
3. 环境必须使用项目 `.venv/bin/python`（存在性检查，不安装/升级）；不允许擅自运行 GPU、Benchmark、Profiler、NCU、训练或改变 `CUDA_VISIBLE_DEVICES`。
4. **允许改动范围**：在 `runs/p3_c04_sparse_main_learner/` 下新增一个 S04 Host/Fixture/Oracle 集成入口和一个对应 raw-run shell wrapper；如确有必要，可对**现有 Host** `validate_sparse_main_inputs` 补最小参数拒绝检查，但**不可改写** `sparse_main_forward_kernel` Triton 核心（原 `@triton.jit` 至 `def _raise_unless` 之间）、C03 Index/Selection Kernels、P2 冻结 Oracle/support、C02 Dense Kernel。不要修改 `src/msa_lab/kernels/` 或模型后端。
5. 不准未经 learner 明确单次授权自行 commit/push 其本地代码，不得自动把 S04 标为 PASS 或启动 S05。完成准备和可选的纯语法检查后**停止并汇报 diff、命令与预期证据**，交 learner 审阅后运行。

## 1. 已有证据（不要重做或覆盖）

- S03 同一 learner-owned C04 Sparse Main Kernel：`n34` 为 B1/N34/Hq4/Hkv2/G2/D64/block16/Ksel2；`n256` 为 B1/N256/Hq32/Hkv4/G8/D64/block16/Ksel2。两份冻结 Oracle 与 Kernel 的 O/LSE mismatch 均为 0，exit=0。Raw evidence 位于 `runs/p3_c04_sparse_main_learner/` 时间戳子目录。
- 已覆盖 Query/KV-group 的不同 support、local、`valid_count`、`-1` 尾部、causal/tail、GQA G2/G8。**S04 不为“看起来更多覆盖”而新建 G1/G16、任意 D、任意非连续输入等防御矩阵。**
- C03 的 Producer 已有独立章节 Gate。S04 复用现成 `triton_index_blockmax`、`triton_select_blocks` 和冻结 `select_topk_blocks`；不重写 Producer。

## 2. 只准备两个新 Case

### Case E · REAL_C03_TO_C04（包含 B>1 变形）

建议最小配置：`B=2,N=34,Hq=4,Hkv=2,G=2,Dmain=64,Didx=32,block_size=16,Ksel=2,Index BLOCK_K=32`。选其原因是 C03 与 C04 共享数学 Block Size，`N=34` 兼顾 tail，B2 补 Batch 访问；**不使用** C03 历史主案例 block_size=64 直接喂给 C04 当前 `BLOCK_N=16` Kernel。

通过现有 Host API 连接三个真实实现：
```text
Qidx[B,N,Hkv,Didx], Kidx[B,N,1,Didx]
  → C03 triton_index_blockmax(qidx,kidx,block_size=16,block_k=32)
  → Midx[B,N,Hkv,Nb=ceil(N/16)]
  → C03 triton_select_blocks(midx,block_size=16,k_sel=2)
  → block_ids[B,N,Hkv,2], valid_count[B,N,Hkv]
Qmain[B,N,Hq,64], Kmain/Vmain[B,N,Hkv,64] + 上述同一份 block_ids/count
  → C04 sparse_main_forward(...) → O[B,N,Hq,64], LSE[B,N,Hq]
```

Host 负责生成独立且非退化的 FP16 路由输入与主 Attention Q/K/V（固定种子、可重现）；这些 Tensor 在模型层面可能由同一 X 派生，但此 S04 是**明确独立输入的模块级联合验收**，不得谎称已经实现上游投影。不得用固定 Host 构造的 metadata 伪装成真实 C03 输出。

比较与合同：
1. C03 实际产出的 `Midx` 无 NaN、shape/dtype 合法；`block_ids/valid_count` 为真正 GPU Selection 输出，必须与**相同 `Midx` 输入**下冻结 `select_topk_blocks` 的结果逐项精确相等。不得因 FP16/FP32 Index 计算差异而强行要求与另一条不同输入/数值的 P2 Index Top-k bitwise 一致。
2. C04 Host `validate_sparse_main_inputs` 检查 canonical 前缀、sorted/no duplicates、local、B/N/Hkv alignment。**C03 数学 `block_size` 必须等于 C04 当前 `BLOCK_N=16`**。这一点不能仅靠 Tensor Shape 检查。
3. **以真实同一份 `block_ids`** 同时喂入 C04 Main、冻结 `gathered_sparse_gqa` 和 `masked_dense_gqa`。使用相同 FP16 主 Q/K/V 转 FP32 的值构造两份 Reference；分别报告两份 Oracle 的 O/LSE 一致性和 GPU 对 Oracle 的 O/LSE mismatch、max abs/rel、NaN/Inf、全 Batch 误差。复用 S03 既有预设容差 `O_RTOL=O_ATOL=LSE_RTOL=LSE_ATOL=2e-2`，不能为通过而放宽。
4. 明确：O/LSE parity 只能说明 Main 在当前 metadata 下消费正确；C03 的 Selection 还需上面的同 Midx 离散选择独立核对；C03 Index 的既有独立 correctness 证据引用其本章 HANDOFF，不在 S04 重新发明路由指标。
5. 优先记录至少一组 `b=0` 与 `b=1` 的真实 metadata/输出样例；汇总 mismatch 必须覆盖**完整** Batch 维度，而非仅打印一个 Batch。

### Case F · FULL_SUPPORT_TO_DENSE

建议 `B=1,N=34,Hq=4,Hkv=2,G=2,Dmain=64,block_size=16,Nb=3,Ksel=3`，使用**合法 canonical 全因果可见 Block**：

- 对每个 Query `q`，`valid_count=floor(q/16)+1`，有效的 `block_ids` 前缀严格为 `[0,1,...,floor(q/16)]`，余下 Slot 填 `-1`；**不能**给所有 Query 都填 `[0,1,2]` 再靠 Causal Mask 静默过滤未来 Block，因为那不符合 C03 Selection 的只选可见 Block 合同。
- 明确断言由这份 metadata 构造的最终 token support 等于全部 `key<=q` 的严格因果下三角（含对角），按 B/Hkv 检查；合法 Selection 与数学 Attention Mask 是**两个不同**的不变量。
- 同一 FP16 Qmain/Kmain/Vmain → FP32 冻结 `gathered_sparse_gqa` / `masked_dense_gqa` O/LSE 对照 C04；Full Support token support 已等于 Dense Causal，因此 masked-dense Reference 是本次**正确性**的 Dense 语义对照（不是 S05 高效 GPU Dense 性能 Baseline）。
- 现有 `make_canonical_metadata(config)` 对 `k_sel!=2` 有限制，仅是现有 Fixture Builder 的限制。请在**新增 S04 Host** 中独立构造合法 Full Support，不为了扩展 Fixture 重写 Triton Kernel。
- `valid_count` 驱动 Kernel 遍历，不能把 Ksel=3 错当作全部 Query 必须循环三次。
- 输出一致性、容差、异常值的记录口径与 Case E 一致。

## 3. 极小 Host Safety Guard（仅在必要且不触碰核心 Kernel 时）

当前 `sparse_main_forward_kernel` 用 `ktoken_ids=blk_id*BLOCK_N+n_slots`，并未把数学 `block_size` 用于 Token 展开。直接 Host 调用 `sparse_main_forward` 时可能传入 `block_size=64`，导致静默选错 Token。

在已存在的 **`validate_sparse_main_inputs` Host** 中增加一条明确拒绝 `block_size != BLOCK_N` 的检查（当前 BLOCK_N=16），以避免此类输入进入不适用的 Kernel。对于 `G>BLOCK_M`、`D!=BLOCK_D` 等也有明显未支持的情况，只增加与当前物理 Tile 合同直接相关的最小参数检查，不扩大成“任意参数泛化”任务。**不要修改核心 `@triton.jit` 段以适配 64。**

## 4. Runner 和原始证据（只准备，不执行 GPU）

- 优先复用现有 `runs/p3_c04_sparse_main_learner/run_experiment.sh` 的 raw-run 习惯，但不破坏旧 S03 `--case n34/n256` 入口。新增 S04 wrapper 或明确独立参数选择两个 Case，集中运行时保留每个 Case 的独立可识别 Raw Dir。
- Runner 必须保留实际命令、环境和 Git HEAD/工作树状态、CUDA GPU 信息、源码快照（含新增 S04 Host、wrapper 以及引用的 C03/C04 源码；必要时附 sha256）、完整 stdout/stderr、exit_code；失败的 raw-run 也不得删除或覆盖。
- Codex 首轮**只准备文件与命令**；允许的检查仅为不启动 GPU 的静态阅读/语法 `py_compile`（若依赖或环境不满足则停），不能运行 S04 correctness、GPU compile、benchmark、profile。
- 最终给 learner 两条确切、可直接复制的执行命令（每个新 Case 一条），并指出结果应回贴的 run_dir、汇总指标。

## 5. Codex 交付 / 停止条件

执行准备完成后**停止**，交付：
1. 本地 repo/branch/dirty-worktree/worktree 状态与安全检查结果；
2. 变更文件列表和 diff 摘要，说明 learner-owned Triton 核心及 C03/P2 冻结文件未修改；
3. Case E、F 的输入 Shape/数学支持集合/相同 metadata 路径与测试 Assertions；
4. 纯静态或语法检查的真实结果（如有），**不得填写 GPU PASS**；
5. 用户下一步运行的两条确切命令、预期 Raw Dir 和上报内容；
6. 尚未确认或真实阻塞点，一次报告，不自行扩张 Case 或执行 GPU。

完成后由网页 GPT 审阅，learner 再亲自运行并分析真实 Raw Evidence；S04 Gate/进入 S05 必须另行确认。
