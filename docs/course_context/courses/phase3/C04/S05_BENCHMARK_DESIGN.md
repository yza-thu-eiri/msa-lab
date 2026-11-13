# P3-C04 S05 · Performance Measurement Design v1（2026-11-13）

> 状态：**设计合同已获 learner 同意；未准备 Host、未运行 GPU、无 S05 性能结论。** S04 的两个新增 Case 已在 A4000 stdout 中报告 correctness PASS，但两次本地 raw-run 的 exit_code/source_snapshot 仍需独立归档核验；不把 S05 准备当成 C04 Gate PASS。
>
> 来源：本章 [TASK](TASK.md)、[S04 evidence/progress](progress.md)、[C03 Timing Round 2](../C03/S05_TIMING_ROUND2.md) 和真实已有代码。这里的硬件及 API 可用性是**预检项目**，不是已经验证的能力。

## 1. 唯一主问题与可比较对象

问三个问题：(A) 给定 Metadata 后 Sparse Main vs **高效 GPU Dense Causal GQA** 的前向代价；(B) Index→Selection→Sparse Main 的完整动态链路代价是否覆盖掉节省的 Main；(C) 观察到的差距来自 Launch、L2/DRAM、CTA/Tile 或大量重复评分中的哪部分。

对照对象，均以同一 main Q/K/V、同一 B/N/Hq/Hkv/D、FP16、causal 前向为输入：
- **Main-only**：合法且提前生成的 selected metadata + learner-owned C04 Sparse Main；metadata 生产不计时；单独记录实际有效 token support density。
- **Full dynamic**：C03 Index(Qidx,Kidx) → Midx → C03 Selection → ids/count → C04 Sparse Main；单独计 Index、Selection、Main 和 **完整连续 Joint**，Joint 是主结果，不把单独测得的三个 latency 直接相加当真实端到端值。
- **Dense GPU baseline**：PyTorch torch.nn.functional.scaled_dot_product_attention，在 A4000 上明确请求并验证高效 CUDA backend，is_causal=True、dropout_p=0、enable_gqa=True（或经审查的实际高效 GQA 路径）；绝不拿 P2 masked_dense_gqa 透明 Oracle 充当性能 baseline。

公平性边界：
1. Sparse 与 Dense 在 selected support 不满时**语义不同**：这是稀疏近似的代价比较，不声称 Output 相等；另保留 tiny/spot/full-support correctness proof。
2. Dense public SDPA API 只提供 O，本版 C04 Sparse Kernel 还写 LSE；此工作范围差异必须标注，不能暗称完全等工作量。
3. C04 layout 是 [B,N,H,D]，SDPA 是 [B,H,N,D]。尽量使用 permute view，验证 strides/Flash 后端；若必须 materialize contiguous 则明确区分**算子内核计时**和**包含 layout conversion 的使用者口径**，不得悄悄丢掉转置成本。
4. Dense 不能未经披露自动 fallback 到 SDPA MATH，也不能预先 repeat_interleave K/V 为 Hq 导致改变工作量；若 GQA 高效 backend 不支持 A4000，**停并报告候选替代基线**，不得伪造公平对照。
5. Kernel-only microbenchmark 采用预分配 Midx/metadata/O/LSE 和直接 launch 既有 C03/C04 Kernel（只写新的 Host Adapter，不复制/改写 Kernel），并把无额外分配的路径与正常 Public API/Host Wall **分开标注**。Dense API 可能在 callable 内分配输出，需记录真实边界、Graph capture 的池复用及后端情况；不声称严格相同的 allocator 成本。

## 2. 三种时间边界，不混为一谈

- **Normal Loop**：warmup/JIT 后正常 Python 提交单次/批量 Kernel；CUDA Event 包住定义的 GPU stream 提交区间（普通路径可能包含 host 供给导致的 idle），Host Wall 用 perf_counter + synchronize。单次与连续 K 次平均都报告，不把摊销当单请求 latency。
- **Single-Joint Graph**：捕获一个逻辑对象（Main、Dense 或 Index→Selection→Main），每次 replay；CUDA Event、Host Wall 分开。
- **Batched Graph**：捕获若干逻辑调用，在一次 Replay 中执行（重复数根据内存与 Graph 节点数预检，不机械固定 200）；报告 total 与摊销时间，并标注 capture 时占用和是否复用/轮换数据。初始仅 Hot；在图外对一次 replay 做 cache eviction 不等于图内每次都 Cold。
- **Triton cross-check**：triton.testing.do_bench 和 do_bench_cudagraph 仅作交叉核对；Codex 要检查**本机 Triton 3.6.0 源码**中 flush/cache 的真实行为、单位与同步口径，不能因为名字相似就视为与自写 Normal/Graph 完全等价。保留工具版本。

统计：先检查 GPU steady-state；每对象/配置交错测量，原始样本留存，至少 P10/Median/P90、轮次与样本顺序；对比“单次”和“摊销”时写明每个样本包含多少个调用。JIT、Graph capture、正确性检查和 Fixture 构造不得混入 kernel-only 时段。额外记录 nvidia-smi 时钟/功耗/温度/P-state、设备干扰及 OOM/编译失败。

## 3. L2 Cache 是**受控实验变量**，不是图表装饰

- **Hot**：同地址、同内容反复执行；可能重用 L2，不构成冷请求性能。
- **Eviction / Cold-L2 candidate**：预先分配明显大于**实际设备** L2 容量的 eviction buffer；使用真正执行全缓冲读取并具有可观察 side effect 的 GPU 操作，确保不会被优化删除。调用顺序：warmup → eviction（**在计时外**，但与目标计算在同 stream 严格有序）→ Start Event → target → End Event。不得在 Index/Selection/Main **内部**清缓存。Eviction 后仍可能存在 cache 残留、其他 L2 行/脏行回写；在得到针对性 NCU L2 hit/DRAM 或等价佐证之前，只能标记为 **eviction attempt**，不宣称完全 Cold L2。
- **Rotating**：同设备上有一池不同地址的 Qidx/Kidx/Qmain/Kmain/Vmain；总实际参与访存的工作集应足以对 L2 造成压力，pool 大小受 A4000 16GB 上限约束。Normal 路径可轮换 pointer；Graph 若固定捕获指针不能靠 Python 换变量实现“轮换”，需捕获多槽位或显式 D2D copy，后者必须另计 Copy 成本；不具可行性时明示该模式不支持 Graph。
- **Updated/copy-inclusive**：可选的单独测量：Copy→计算整体计时；Copy 不得偷偷混入其他所谓 kernel-only 口径。只读驱逐优于用大缓冲 zero_ 来假设 flush，尤其避免 Dirty Writeback 可能污染测量。
- 不把 Hot vs Eviction 的差值断言为**纯 L2**效应：设备频率、地址、Graph、输入分布也会影响它。尽量采用同一 workload、交错顺序及控制实验检查结果是否稳定；需要时只对少数代表性对象补一次 NCU。

## 4. 测试几何、预算和两阶段执行

初始硬件：RTX A4000 / SM86 / 16GB；环境沿当前 .venv，不安装/更新。Main B=1, N=1024/4096/8192, Hq=32, Hkv=4, G=8, Dmain=64, Didx=32, FP16, C04 BLOCK_M=16/BLOCK_N=16/BLOCK_D=64/num_warps=4，数学 block_size=16；C03 Index 的 BLOCK_K=64 为 Stage A 初始候选（必须满足 BLOCK_K % block_size=0），不是从旧 C03 block_size=64 数据推断的最优。

- **Stage A · 测量方法验证**：预检 N=1024 基本 Kernel 编译和正确性、Flash/GQA backend；目标 N=4096,Ksel=8。Sparse Main 和 GPU Dense 用 Hot × Normal/SingleGraph/BatchedGraph，对 Normal 与 SingleGraph 补 Eviction attempt；用 Normal Rotating pool 检查地址复用，Triton do_bench 交叉核对。Index/Selection/Full Joint 作为真实成本对象至少做最窄 Hot Normal/SingleGraph 观测；不做整张笛卡尔积。只有 Stage A 证据/代码审查通过，才解锁大规模扫描。
- **Stage B · Scaling**：N=1024/4096/8192 × Ksel=8/32，测分段 Index/Selection/Main、Joint 和 Dense，保留 Hot/有限 Eviction 与有效 support density；必要时增设随 N 增长而调整 Ksel 的**近似固定 density**对照，避免只凭固定 Ksel 曲线把更稀疏误认成 Kernel 更优秀。无权先默认运行 N8192：Selection 的 BLOCK_NB=ceil(N/16)=512、Index Midx[1,N,4,Nb] 的分配/编译/运行资源必须预检；若超限，保留明确失败及调整建议。
- **Stage C · 目标归因**：只取 Stage B 的代表性/异常点，收集 TTGIR/PTX、register/shared memory、CTA/Warp、必要的 NCU Cache/Memory/Instruction/Stall；至少一次 learner-led 证据归因。C05 才研究 GQA reuse/性能重写，不把 S05 变成穷举优化。

动态链路特有 caveat：当前 Index 仍处理 O(N²) 量级的 Q–K 对并输出 [B,N,Hkv,ceil(N/16)] 的 Midx，不能凭 Main 是 O(N·Ksel·16) 就宣称完整链路线性增长。复杂度是估算，最终看真实 Wall/Event 和有效 token support 数。

## 5. Stage A 的可信 PASS/停止条件

A0. Repo、原始本地 checkout、Git HEAD/dirty worktree、GPU/版本、剩余 VRAM 预检；当前 S04 两份新增 raw-run 的 exit_code/source_snapshot 归档状态单独登记，不伪造。
A1. Dense fused CUDA backend 确认、GQA 数学/shape/causal 合同检查；输出与独立正确性基准做足够的 spot parity，不能只看到 API 能调就当正确。
A2. C03 block_size16 + C04 block_size16 + Ksel8 的联合正确性 spot-check（至少 metadata vs frozen reference、少量 Q-head 的 O/causal），在安全预检范围内完成；不为大 N 对每个 query 调 Python P2 透明 Reference，造成不可承受的 RAM/时间。
A3. Capture/Replay 输出有 sentinel overwrite 和数值 spot-check，不能误计空图、旧输出或未执行的 Copy；在缓存控制中没有把 eviction 的执行时长计入目标 GPU Event。
A4. 每个 timing 对象保留真实 warmup、Input pool、数据/地址是否更新、Cache state、调用数、计时范围、Backend、Raw samples、P10/median/P90、GPU 状态和 source SHA/exit code；失败也保留现场。
A5. 任何 GPU 性能结论、阶段 Gate 和 S05/Chapter PASS 都由 learner 读过实际报告后决定。Stage A 的脚手架准备不是 Gate PASS。

## 6. 固定知识与运行入口

- C03 既有稳定计时参考：runs/p3_c03_s05_performance/benchmark.py、benchmark_timing_round2.py、run_timing_round2.sh；历史 C03 S05_TIMING_ROUND2.md（过去使用 block_size=64，不可直接当 C04=16 性能）。
- C03 Kernel：runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py、runs/p3_c03_selection_learner/selection_experiment.py。
- C04 Kernel/Host：runs/p3_c04_sparse_main_learner/sparse_main_experiment.py、s04_integration_experiment.py、run_s04_experiment.sh。
- P2 frozen：src/msa_lab/reference/selection.py、index_blockmax.py、gathered_sparse.py、masked_dense.py；src/msa_lab/contracts/support.py。
- PyTorch SDPA 参考： https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention 与 https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html 。Triton 参考： https://triton-lang.org/main/python-api/triton.testing.html 。**最终以本地安装版本与实际运行证明为准。**
