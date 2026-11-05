# P3-C02 Findings

## 已确认约束

- learner 明确要求以本地最新 Kernel 与 raw run 为准，不因远端旧 checkpoint 重学或重跑。
- 原始实验完整性优先于仓库体积；不预先引入 Git LFS、DVC 或新的实验管理框架。
- 本次允许更新文档、Git 跟踪策略、commit 与 push；禁止运行 GPU 或实现 S03。

## 初始状态

- 分支为 `learn/phase3`，与 `origin/learn/phase3` ahead/behind 均为 0。
- tracked 工作区初始干净；S02 脚本与 raw run 位于被 `runs/` 规则忽略的目录，因此普通 status 不展示。
- `CURRENT_STATE.md` 仍记载 S02 开始前状态；本地证据显示 learner 已完成实现和运行，需审计后再更新。
- 根目录 planning 三文件属于已关闭的 P3-C01，不作为本次动态状态或工作记忆。

## 待审计

- 无；初始资产审计已完成，提交前仍需复核 staged 清单与远端结果。

## 资产审计结果

- `runs/` 共 1528 个普通文件、约 3.5 GiB；当前 Git 索引中没有任何 `runs/` 文件，全部因目录规则而 ignored。
- 其中 1245 个 `.pt` checkpoint 合计 3,424,026,682 bytes（约 3.19 GiB），是明确的大型训练权重集合；继续由现有 `*.pt` / `*.pth` 规则排除。
- 其余 283 个文件合计 314,355,681 bytes（约 299.79 MiB），没有单文件超过 50 MiB，更没有超过 GitHub 100 MiB 单文件限制；主要是 TensorBoard event、CSV、JSONL、JSON、日志、图片、脚本和 P3 IR。
- 对非 checkpoint 文件检查私钥头、常见 live-token 前缀、凭据赋值形式和敏感文件名，均未发现候选；提交前继续检查 staged 内容。
- S01 diagnostic、S01 learner run、S02 learner run 共 16 个文件，包含脚本、stdout/stderr、exit code、环境信息以及 S01 的 TTGIR/PTX；SHA-256 已审计，原始内容不修改。
- S02 raw run `20261101_202413`：命令与预期一致，RTX A4000/SM86、torch 2.11.0+cu128、Triton 3.6.0，exit code 0；`x=0..299`，Kernel/Reference 均为 `1..300`，逐元素全 True、无 mismatch、最大误差 0。唯一 stderr 是 launcher C 编译的 `_POSIX_C_SOURCE` 重定义 warning，未阻塞编译/运行。
- 主收口提交 `2b6d421a4400d425b88642a6c1fb41c4d33a9dfa` 已非强制推送；GitHub branch ref、fetch 后 remote-tracking ref 与本地 HEAD 一致。远端树可读取 284 个 Run 条目、S01/S02 16 个完整文件，且没有 `.pt/.pth`。

## 技术决策

| 决策 | 理由 |
|---|---|
| 删除 `.gitignore` 的整目录 `runs/` 规则，保留全局 `*.pt` / `*.pth` | 默认完整跟踪约 300 MiB 的非权重原始 Run；以最简单规则排除约 3.19 GiB checkpoint，不引入 LFS/DVC。 |
| 所有历史非 checkpoint Run 与 S01/S02 一并提交 | 没有平台单文件限制或敏感扫描 blocker，符合用户“能合理直接同步就一起同步”的偏好。 |
| 远端核验读取 branch tree 与关键原文 | 不只依赖 push 成功提示；实际读取 CURRENT_STATE、Learner Notes、S02 Kernel/raw log/exit code 与 `.gitignore`。 |

## 问题与处理

| 问题 | 处理 |
|---|---|
| 第一次敏感扫描正则引号错误 | 未产生文件改动；简化正则后完整重跑，结果无候选。 |
| 全量 `git diff --cached --check` 报历史 raw 文件行尾空格 | 这是待完整保存的原始 CSV/命令日志内容，不清洗；文档与 `.gitignore` 单独检查通过。 |

## 2026-11-01 · S03 两阶段 Reduction

### 已确认机制

- CTA 内 `tl.sum` 只合并当前 Program 拥有的 Tile；多个普通 Program 不能靠写同一地址完成跨 CTA 求和。
- 第一阶段以 `grid_stage1=(ceil(N/BLOCK),)` 启动，每个 Program 写唯一的 `partial[pid]`；第二阶段以 `grid_stage2=(1,)` 读取 `partial` 并写 `result[0]`。
- 第一阶段 Mask 的边界是原始 `N`；第二阶段 Mask 的边界是 `num_partials`。边界由当前指针所指 Tensor 的真实所有权决定。
- `BLOCK: tl.constexpr` 决定编译期逻辑向量形状，`num_partials` 只决定运行时有效位置；不能用普通运行时参数作为 `tl.arange` 的形状端点。
- Mask 阻止无效地址访问，`other=0.0` 为 sum 提供加法单位元；两者职责不可互换。
- Host 传 CUDA Tensor，Launcher 取得设备基础地址；`num_warps` 是 Launch/编译配置，不是 Kernel 普通形参。

### 原始证据

- `20261101_215954`：N=300 第一阶段，`partial=[32640,12210]`，exit 0。
- `20261101_222302`：N=300 两阶段，`result=reference=44850`、`matches=True`，exit 0。
- `20261101_223353`：N=1/256/257/300/512/513 六形状回归，所有打印 result/reference 一致、`matches=True`，exit 0；完整输入无省略。
- 所有 Run 来自 RTX A4000 / SM86、torch 2.11.0+cu128、Triton 3.6.0；没有失败 stderr。

### 边界

- 当前单 CTA Stage 2 的固定宽度为 256，只验证最多 3 个 partial；`num_partials > 256` 需要多轮或其他方案，本轮未实现。
- 未验证 max、困难浮点输入、不同 BLOCK/num_warps、性能、S03 新 IR/PTX、Profiler、Online Softmax 或 C02 Gate。
- `torch.allclose` 使用默认容差；raw 打印值一致，但没有零容差 assert。

## 2026-11-03 · S04 路线调整与 S04-A 接口

### 路线决策

- S04-A 保留原 C02 Gate 必修：最小分段 Online Softmax，先做 `X[M,N] -> LSE[M]`，隔离 FP32 `m/l`、跨 Tile 重标定、二维寻址与尾部 Mask。
- S04-B 新增为非 Gate 强制扩展：S04-A 后可将同一状态机制扩为 Dense FA2 Forward 的 `m/l/acc`，但不包含 backward、causal、multi-head/GQA、dropout、sparse index 或生产级优化。
- S05 的真实 TTGIR/PTX、资源和 A4000 时间证据合同保持不变；不因新增 S04-B 提前启动。

### 已有设计理解与证据边界

- learner 已在网页端推导 FA2 `m/l/acc` 重标定、最终 `O=acc/l`、Query 行独立性、状态 shape/生命周期、二维 stride 地址和 Key Mask 的访存/Score 双重语义。
- 上述内容是设计理解，不是 S04 GPU correctness/编译/性能 evidence；S04-A/S04-B 仍未实现或运行。
- S03 已由提交 `d50235a` 推送并远端核验；旧 CURRENT_STATE 的“尚未 commit/push”是文档滞后，本轮按 Git 事实修正，不重复练习。

### S04-A 初始合同

```text
input:  X[32,70] FP32, explicit row/column strides
output: LSE[32] FP32 contiguous
layout: BLOCK_M=16, BLOCK_N=32, grid=(2,), num_warps=4
oracle: torch.logsumexp(X, dim=1)
owner:  learner implements addressing, masks, FP32 m/l update and store
```

初始 Host fixture 应让列 4/36/68 分别提供逐 Tile 增大的最大值，并包含极大正/负 logits；这只构造测试数据，不泄露 Kernel 更新公式。首轮完整打印输入、Kernel LSE、Reference、逐行误差和接近判断，raw wrapper 保存实际命令、stdout/stderr 与 exit code。

## 2026-11-03 · learner 改为完整 Dense FA2 Forward

- learner 在阅读隔离 `online_lse_kernel(X -> LSE)` 的真实接口后指出：若 production forward 本身是一个融合 Kernel，希望直接从 `Q/K/V` 开始写完整计算，以保持整个 Attention 数据流可见，并由 Codex 根据真实 compile/test evidence 抓错。
- 当前实践因此调整为 `Q[32,64]`、`K[70,64]`、`V[70,32]` 到 `O[32,32]`，同时输出 production backward 常需保存的 `LSE[32]`；Score、`m/l/acc` 和 PyTorch Reference 累加使用 FP32，输入/输出 O 为 FP16。
- 隔离 LSE 脚本不是已完成证据，也不再是前置关卡；因其中已有 learner-owned 编辑，原样保留，仅在完整 Kernel 的错误无法局部定位时按需使用。
- 直接完整实现提高了首次排错的耦合度，但这是 learner 明确选择的学习取舍。Codex 的职责是先运行最窄静态/编译/行为诊断、报告第一处真实 blocker，而不是为降低风险预填核心实现。

## 2026-11-04 · S04 Dense FA2 Forward correctness 收口

### 已确认实现与证据

- learner 已完成完整 `Q/K/V -> O,LSE` Kernel：二维 stride 地址、Query/Key Mask、K 的逻辑转置、分块 QK、FP32 `m/l/acc`、跨 Tile 重标定、PV 与最终 masked store 均在同一 Program 的 forward 中完成。
- 当前精度链为 FP16 Q/K/V、FP32 QK/online state、P 转 FP16 后参与 PV dot、FP32 acc、FP16 O、FP32 LSE；这是当前 correctness 实现，不是性能最优性结论。
- `20261104_185832`：baseline `Q[32,64] K[70,64] V[70,32]`，O/LSE mismatch 均为 0，exit 0。
- `20261104_190559`：`(Q rows,K/V rows)=(1,1)/(16,32)/(17,33)/(32,70)/(33,65)` 五形状，所有 O/LSE mismatch 均为 0，exit 0。
- `20261104_190945`：五形状继续通过；额外 late-max fixture 的 score maxima 为 `-1000/0/1000`，概率质量落在最后 Tile，O=3、LSE=1001.791748046875，Kernel/Reference mismatch 为 0，exit 0。

### 编码问题归因

- 机制/Tensor：一度把逐 Query 行的 `m/l` 当标量；online 更新曾混淆 `m_old/m_cur/m_new`；`acc` 的二维 shape 与 `alpha[:,None]` 广播需要通过显式维度标注恢复。
- 地址/Mask：Q stride 初稿混入多余 Block 因子；K loop 的 `k_start` 曾被当 Tile 编号并重置；masked dot 输入必须先用 0 保证算术安全，再用 score `-inf` Mask 排除无效 Key。
- 接口命名：`n_q/n_k/d_qk/d_v` 与过长逐矩阵轴名都降低可读性；改成共享轴 `QO_ROWS/QK_COLS/KV_ROWS/VO_COLS` 后，QK/PV 的收缩轴与 V shape 更容易核对。这部分属于教学接口摩擦，不等于矩阵乘理解失败。
- 精度/API：FP32 P 与 FP16 V 不能直接满足当前 `tl.dot` 输入 dtype 合同；转为 `tl.float16` 后参与 PV，同时保留 FP32 P 更新 l。`tl.float16`、reduction axis、广播、`tl.range` 等属于必要 API 支撑。
- Host/教学：完整 Tensor 打印冲刷终端，后续压缩为样本与误差统计；Codex 写 late-max fixture 时出现一次 f-string 语法错误，由 `py_compile` 在 GPU 前捕获。两者不是 learner 的 online-softmax 机制错误。

### 未验证边界

- 尚无本 S04 Kernel 的 TTGIR/PTX、资源使用、warm GPU timing、tile/num_warps 受控对比或 Profiler 证据。
- 尚未覆盖 backward、causal、multi-head/GQA、dropout、sparse、非连续输出、任意 DK/DV 或 production FlashAttention。
- 因此只收口 S04 correctness；S05 与 C02 Gate 保持未完成。

## 2026-11-04 · S05 Triton 3.6.0 编译/资源接口审计

### 本地版本事实

- 仓库 `.venv` 中安装的是 Triton `3.6.0`；本轮直接读取本地 package source，没有运行 GPU、JIT 或 Kernel。
- `JITFunction.warmup(...)` 调用 `run(..., warmup=True)`，返回 `CompiledKernel`；warmup 跳过 Launch，但仍会取得当前 CUDA device/stream 并完成目标相关编译。
- `CompiledKernel.asm` 从 cache group 读取完整阶段产物；NVIDIA pipeline 可提供 `source/ttir/ttgir/llir/ptx/cubin`。`asm["sass"]` 是惰性入口，Triton 3.6.0 的 `get_sass` 实际调用 bundled `cuobjdump -sass` 从真实 cubin 生成 SASS；成功与否必须由 learner-run 原始文件确认。
- `CompiledKernel.metadata` 是当前编译 JSON 的 namedtuple 视图；NVIDIA backend 在 LLIR 阶段写入 `shared`、`num_warps`、scratch 等字段。
- `CompiledKernel.run` property 会触发 `_init_handles()`：加载 cubin 并读取 `n_regs`、`n_spills`、`n_max_threads`，但仅取得 property 不会 Launch Grid。

### 资源字段的准确边界

- `n_regs` 来自 `CU_FUNC_ATTRIBUTE_NUM_REGS`，记录 CUDA driver 报告的每线程寄存器数量。
- Triton 3.6.0 的 `n_spills` 命名容易误导：driver 先读 `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`，再除以 4。因此它更准确地表示每线程 local-memory 的 32-bit word 数；local memory 可以由 spill 导致，但该字段本身不是 spill load/store 指令计数。
- `metadata.shared` 是 Triton 编译 metadata 中的 Shared Memory 字节数；它与 `n_regs/n_spills` 的来源不同，脚手架必须同时保存 provenance。
- Triton 内部调用 `ptxas -v`；设置 `TRITON_ALWAYS_COMPILE=1` 与 `TRITON_DUMP_PTXAS_LOG=1` 可让本轮强制重新编译并把对应 ptxas 原始日志留在 stdout/stderr。该日志比仅凭 `n_spills` 更适合判断 spill store/load。
- PTX 是虚拟 ISA，不是最终 SM86 指令。只有 `asm["sass"]` 成功反汇编实际 cubin 时，才能把相应 `.sass` 文件作为最终机器指令证据；否则必须明确停在 PTX 层。

### 第一轮设计决策

- 使用 `torch.float16` / `torch.float32` dtype 作为 `warmup` 的 MockTensor pointer 类型，不分配 Q/K/V/O/LSE 设备 Tensor，也不执行 correctness 或 timing。
- 编译参数固定为 S04 baseline 的实际 shape、stride、scale、Tile 和 `num_warps=4`；避免编译到不同 specialization。
- 独立 S05 目录只 import learner-owned S04 JITFunction，不复制或修改其 Kernel body。
- 保存完整 IR、cubin、可选 SASS、metadata、resource JSON、environment、nvidia-smi、命令和完整 stdout/stderr；摘要字段不替代原始产物。

## 2026-11-05 · S05 4/8-Warp 大输入 correctness 与计时证据

- learner 明确授权 Codex 运行本轮测试；learner-owned Dense FA2 Kernel 未修改。独立脚手架固定 `Q[1024,64]`、`K[1024,64]`、`V[1024,32]`、原 Tile/精度，只改变 `num_warps=4/8`。
- 两种配置均通过完整 O/LSE 与 FP32 PyTorch Reference 对照：O mismatch=0、O max abs error=`2.18600035e-05`；LSE mismatch=0、LSE max abs error=`9.53674316e-07`。4/8-Warp 之间 O/LSE max abs diff 均为 0。
- CUDA Event 边界为同一配置连续 20 次 Kernel Launch；每个样本除以 20。输入/输出分配、Reference 和 Host 汇总在计时外；correctness 已触发 JIT，另做 25 轮交替预热，随后以交替顺序收集每配置 50 个原始样本。
- 4-Warp median=`0.0362663999 ms`、MAD=`0.0005303994 ms`；8-Warp median=`0.0503480017 ms`、MAD=`0.0003271997 ms`。中位数比值 `8/4=1.38828232`，即本合同下 8-Warp 慢约 38.8%。
- 该结果与既有编译证据方向一致：8-Warp 保持相同逻辑 Tile/Shared Memory，却增加 CTA 线程和粗粒度 CTA 寄存器需求，并出现额外物理 MMA 覆盖。但没有 Profiler/硬件计数器，不能把慢 38.8% 唯一归因于某一个 barrier、occupancy 或指令吞吐瓶颈。
- 原始证据位于 `runs/p3_c02_s05_warp_comparison/20261105_121924/`，`exit_code.txt=0`、`all_checks_passed=True`；完整样本在 `stdout_stderr.log`，没有用摘要替代。

## 2026-11-05 · S05 定向 Nsight Compute 归因证据

- learner 明确授权 Codex 继续运行 Profiler；新增的独立 profile target 对每种配置发出一次跳过采集的 warmup 和一次目标 Launch。NCU 2025.1.1 对目标 Launch 做 15-pass kernel replay，4/8-Warp 两份 `.ncu-rep`、raw CSV、完整 details、命令、环境和退出码均保留在 `runs/p3_c02_s05_warp_comparison/ncu_20261105_122725/`，全部 exit 0。
- NCU 单次 replay duration 为 4-Warp `73.12 us`、8-Warp `102.752 us`，比值 `1.405`；绝对值受 Profiler replay/采集影响，不替代此前批量 CUDA Event 延迟，但相对方向与 CUDA Event 的 `1.388` 一致。
- 相同 Grid=64 和逻辑 Tile 下，Block Size 从 128 增至 256；总 warp-level SASS executed instructions 从 `1,730,688` 增至 `3,066,496`，增加 `77.18%`。这是当前最直接的“更多物理执行工作”证据。
- 大输入实际 specialization 的 driver 资源为：4-Warp `56 regs/thread`、8-Warp `48 regs/thread`，Dynamic Shared Memory 均 `15.36 KB`，加 driver shared 后均为 `16.384 KB/block`。粗略 CTA 寄存器量仍从 `7,168` 增至 `12,288`。这与小输入编译 run 的 8-Warp `53 regs/thread` 不冲突：输入整数/对齐 specialization 不同，性能归因应优先使用本次大输入的实际 Launch 数据。
- 8-Warp 的 achieved occupancy 从 `11.35%` 增至 `23.04%`，active warps/SM 从 `5.45` 增至 `11.06`；因此本次变慢不能归因为 occupancy 降低。Grid 只有 64 CTA、GPU 有 48 SM，NCU 同时报告 waves/SM `0.22/0.27`，两者都未填满理论驻留容量。
- 等待指标同步恶化：short scoreboard `2.11 -> 3.69` cycles/issued instruction，barrier `1.14 -> 2.09`，MIO throttle `0.022 -> 0.601`；warp cycles/issued instruction `7.04 -> 10.31`。这些现象与更多 shared-memory/MIO 压力和跨 Warp 协作代价一致，但 metric 只能显示相关执行现象，不能单独指定某一源码行为为唯一根因。
- DRAM throughput 仅 `1.29%/0.91%` 峰值，且 8-Warp 的实际 Memory Throughput 从 `4.64` 降至 `3.28 GB/s`；当前差异不是 HBM 带宽饱和导致。Tensor pipe active 百分比虽从 `7.66%` 升至 `10.85%`，Kernel 总时间却更长，说明更高管线忙碌比例不等于完成更多有用逻辑输出。
- 归因结论：8-Warp 成功提高并行驻留与 issue 机会，但固定小逻辑 Tile 没有新增有用工作；额外 Warp 带来的约 `77%` 指令增长和更重的 shared/synchronization 等待超过了并行性收益。当前不进入参数优化，也不把 NCU 自动 `Est. Speedup` 建议视为已验证方案。
