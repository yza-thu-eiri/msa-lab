# P3-C04 · Design Findings / Decision Ledger

## 2026-11-14 · B2 batch integration pre-check

- 已实际 Fast-forward 到 `5dc8eda0c764e42d9623d93e480e274fbb2cbd1f`；正常 fetch 回读后本地 HEAD 与 `origin/learn/phase3` 一致。同步只带来 batch Runner 和说明，和用户 `.vscode`、S04 staged evidence、backup 路径无交集。
- 可执行工作集为 6 Compile、18 directed NCU、13 NSYS、30 独立 Timing，共 67 项；四项 Optional NCU 都是 `NOT_READY`，不进入 `plans()`。
- 单任务 Validator 已覆盖 fail-closed exit/报告合同；批量层仍须在临时 Git remote 验证 alternative index、resume 未归档 evidence、timeout 进程组和用户 index 不变量，不能只依赖随附说明的宣称。

## 2026-11-14 · Stage B2 G2 Main N8192/K8 NCU 首项证据

- 第一项固定 G2 task 在执行 commit `e16d959c1e47948dfb22ce9971ab9fc3ea31d767` 上完成：唯一 NCU data row 为 `sparse_main_forward_kernel`，N8192/K8 Main，producer 在范围外，exit 0、validator PASS、14 个现场文件与 6 份 source identity 的 size/SHA 均一致。
- 八个定向 Section 全部存在，实际 replay pass=17，raw CSV 1 row / 663 columns。原生 `.ncu-rep` 210,282 bytes、完整 run 约 2.6 MiB，满足报告大小合同。
- 人工回读可把目标身份和本次定向 Profile 的关键指标层签为 PASS；机器 `validation.json` 仍保守标 `NOT_VERIFIED`，不改写 raw。指标索引包括 64 registers/thread、10.752 KiB dynamic shared/block、32768×128 launch、66.67% theoretical / 65.95% achieved occupancy。
- NCU 规则提示可选 `smsp__pcsamp_sample_count` 未采集；它没有造成八个请求 Section 或已有指标缺失，但必须保留 caveat。NCU 3.519136 ms 是 kernel replay/cache-control/base-clock 条件下的 duration，不与 Hot Graph Main 约 1.839 ms 直接比较。
- 本轮只证明首项报告可进入 learner-led 分析，不完成瓶颈归因、不放行后续 task、不改变 Stage C/S05/C04 Gate。

## 2026-11-14 · Stage B2 Profiling Capture Preflight 边界

- learner 本轮只授权 G0 Static / Mock Preflight；不得创建 CUDA Context、触发 Triton JIT、运行 GPU Benchmark/NCU/NSYS workload/Graph Replay。CLI `--help`、版本与元数据查询可以执行，但 GPU 能力只能标 `NOT_VERIFIED`，不能因帮助文本存在就写成实测支持。
- `CURRENT_STATE.md` 的课程位置仍是六配置 Stage B 已归档、理论模型 learner review pending、Stage C ready_not_active。此次 B2 capture preparation 是独立工程准备，不修改动态状态，也不以 G0 完成替代 learner-led Stage C 调查。
- 本地 checkout 已在保留用户 dirty state 的前提下由 `e4c5f62` fast-forward 到远端 `0ea1610479b7e9b6e97247b9683361ce06cb50fc`。远端实际改动 9 个 C04 文档/理论文件，与 `.vscode`、两组 staged S04 evidence、两个 untracked backup 无路径交集；同步前后本地文件 SHA-256、路径集合和 index entries 相同。
- 采集系统必须把“正常 eager launch / hot CUDA Graph replay / NCU kernel replay / NCU graph profiling / NSYS timeline”作为不同执行语义，不能用同一 `--launch-count 1` 假定选择到了 Graph 内目标节点。
- Stage B 已有 timing 是六配置×五对象、每对象独立 Python/CUDA 进程、10 秒同对象预热、3×20 samples、每 sample 10 次 hot Graph replay；新 timing 计划优先复用既有 Harness，不能把 Index/Selection/Main 分段中位数相加冒充 Joint。
- C03 已有 NCU 2025.1.1 / A4000 原始证据表明 replay duration 不等于正常 Event latency；本轮 metrics contract 必须保留该边界，并让 raw `.ncu-rep/.nsys-rep`、CSV/SQLite、命令、退出码与源码/输入身份可独立回查。
- 现有 Host 调用链：`selection` 的 Index producer、`main` 的 Index+Selection producer都在目标范围外；`joint` 范围内按 Index→Selection→Main 顺序包含3个Kernel；Dense 在 `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 强制上下文中执行，fallback 应报错而不是静默切换。现有 Graph node 合同为 Index/Selection/Main/Joint/Dense=`1/1/1/3/1`。
- `benchmark_stage_a.py` 顶层会 import torch、triton、CUDA runtime 和 learner Kernel，因此 G0 不可 import；新工具必须把 stdlib-only plan/validation 与 GPU-only target 分文件隔离。Timing 直接复用 `benchmark_isolated_suite.py`，新 capture runner 禁止调用含 fetch/merge/commit/push 的 `run_stage_a_and_push.sh`。
- 本地 NCU 2025.1.1 静态列出 `basic/detailed/full/...`，`full` 估计 5895 metrics；支持 `--graph-profiling node|graph`、kernel/application/range/app-range replay、regex kernel filter、只对匹配 launch 递增的 `--launch-count`、Profiler API start/stop、cache/clock control 与 source import。真实 counter 权限、pass 数、Dense kernel filter 和 Graph 选择仍为 `NOT_VERIFIED`。
- 本地 NSYS 2026.6.1.251 静态支持 `cudaProfilerApi` capture range、`cuda-graph-trace=node|graph`、NVTX 与 SQLite等导出；node trace帮助明确提示可能有显著开销。WSL process-tree CPU profiling自检OK，system-wide/LBR/高精度IP sampling不可用；GPU metrics权限与node trace完整性仍待G1。
- 当前 `/` 约有851GiB可用，G1静态容量无阻塞；完整NCU full set的高pass数、报告体积与replay成本仍须G1/G2实测后决定是否缩成定向Section，不能在G0估算为已安全。

### 2026-11-14 · Stage B2 G0 独立审查定向修复

- 旧 validator 把“必需现场文件齐全”直接等同采集 PASS，导致非零子进程退出仍可 PASS；正确合同是 `capture PASS = exit 0 + mode artifact contract PASS`，而 `evidence_preserved` 只回答失败现场是否完整。
- 失败必须沿 `target subprocess → validate_run → probe_driver exit → run_capture.sh set -e` 完整传播。Driver 不能只返回 target code：target exit 0 但报告缺失/损坏/空产物时，也必须返回非零并阻止下一个 G1 mode。
- 报告验收分四层：原始文件非空、工具/结构化导出可读、实际 Kernel/Graph 身份匹配、关键 sections/metrics/diagnostics 完整。G0 Mock 可证明前两层 fail-closed 逻辑，不能把后两层伪装成已验证；真实回读留给 G1。
- compile 的 `artifact_index.json` 自身存在不构成编译证据；索引必须指向实际存在、非空且 SHA/size 匹配的 IR 或二进制产物。metadata-only 或空 artifacts 必须 FAIL。
- G1 是固定 Smoke 协议，不是通用参数入口：N1024/K8 Main、compile→NCU basic→NSYS、固定 capture range/filter/launch-count/replay。Shell 拒绝附加参数，Driver 对对象与 NCU set 二次校验；compile 路径不加载 `cuda.bindings`。
- Joint Graph、`cache_none`、`source_sass` 需要各自不同的命令和回读合同，当前通用 builder 并未实现这些语义，因此四个 Optional NCU plan 全部 `NOT_READY`。它们不阻塞 G1，但在 G3 前必须实现或明确移出范围。

### 2026-11-14 · Stage B2 G2 CPU-only Preparation

- 历史 `benchmark_isolated_suite.py` Summary 的真实合同是顶层 `objects.<name>.sample_count`，不是顶层单一 `sample_count`。validator 现兼容单对象和 suite 两种格式，并以 N8192/K8 历史 Summary（五对象共 300 samples）做只读回归；对象身份不匹配仍 fail-closed。
- 本机 NCU 2025.1.1 的 `--list-sections` 实际给出 24 个 identifier。G2 固定选择 `LaunchStats/Occupancy/SchedulerStats/WarpStateStats/InstructionStats/ComputeWorkloadAnalysis/MemoryWorkloadAnalysis/SpeedOfLight`，逐项使用 `--section`，不默认 `--set full`。
- 高开销合同锁定为一次一个固定 task、checkout 级排他锁、失败停止且不重试、完整日志与 raw/derived report 保留、执行前至少 8 GiB 可用空间、NCU/NSYS 报告大小上限分别 2 GiB/1 GiB。实际 replay pass 从 NCU raw CSV 的 `profiler__replayer_passes` 读取；section 缺失或 profiler 警告指标被跳过都使 validation FAIL。
- NSYS 派生摘要通过 SQLite `mode=ro` 与 `quick_check` 生成 Kernel、Graph/Node、时间、Stream、NVTX 和 diagnostics CSV/JSON；原生 `.nsys-rep`/SQLite 不替换、不修改。G1 真实 SQLite 的只读回归确认 `sparse_main_forward_kernel`、Graph 2、Node 8589934592、Stream 7 与 NVTX `b2/main/n1024/k8` 可恢复。
- G2 代表矩阵固定为 Main N8192/K8、Main N8192/K32、Selection N8192/K32、Index N8192/K8、Dense N8192、Joint NSYS N8192/K32。六条命令只生成未执行；Joint Graph NCU、Cache Control 对照与 Source/SASS correlation 仍为 Optional `NOT_READY`。

**记录范围**：保留 2026-11-10 备课快照、S01/S02 的实际设计过程与最终决定，以及 S03 learner-owned Kernel 的 correctness 证据。早期“未决定/未运行”段落是当时的历史状态；后续带日期的 Review 与 Checkpoint 段落优先。S03 的实现前合同保留在 S03_CODEX_HANDOFF.md（历史入口）；已有固定支持集 GPU parity，但没有性能、Profiler、编译布局/资源或真实 C03 动态集成证据。下一步仍是准备 S04，当前没有激活 S04。

## 已确定的外部合同

- [C03 HANDOFF](../C03/HANDOFF.md)：canonical `block_ids [B,N,Hkv,Ksel]`、`valid_count [B,N,Hkv]`，effective causal support；Index BK128 + Selection 4W 是当前课程 baseline。
- `src/msa_lab/reference/gathered_sparse.py` 的 `gathered_sparse_gqa` 使用 `block_ids`，通过 `block_ids_to_group_mask` 找到 selected tokens；本身没有 `valid_count` 参数。GPU consumer 可把 `valid_count` 用作遍历长度，但与 P2 support 语义须一致。
- `src/msa_lab/reference/masked_dense.py` 是独立语义 Oracle：计算可以 dense，但 support mask 要一致；不能拿它的高成本作为 GPU Sparse 速度基线。
- Hq→Hkv mapping：`G=Hq/Hkv`，每组 G 个 Query Heads 使用同一个 KV head 和当前 `[b,q,hkv]` 的 block support。
- C02 FA2 已有 FP32 `m/l/acc` 的 online attention 演示；它按连续 Key Tile 迭代，不保证直接适配不同 Query 的 selected support。

## S01 等 learner 共同裁决（不得预填最终答案）

| 未决设计项 | 已知需要比较的维度 | 当天记录 |
|---|---|---|
| CTA ownership：单 q/head、单 q/KV group 或多个 q | 唯一输出所有权、Tensor Core tile 形状、SM 并行度、K/V reuse | 未决定 |
| Gather 的 block/slot/tokens 轴与 traversal 顺序 | 连续块内访问、非连续块跳跃、masked token | 未决定 |
| online softmax 如何跳过完全无效 Key Tile | m/l/acc 数值安全、无效 Score/NaN | 未决定 |
| initial dtype、head D、block_size、Ksel/shape | C02 复用边界、P2 Oracle 数值、第一版编译可行性 | 未决定 |
| fixed support→dynamic metadata 接口 | 语义不变、避免整条链出错难以定位 | 未决定 |

## 最小例子（用于讨论，不是运行）

`N=12, block_size=4, Ksel=2`；`q=8: [0,2] → [0,1,2,3,8]`，`q=9: [1,2] → [4,5,6,7,8,9]`。两行属于相同 KV-group 时也不保证 K/V support 相同。

**边界提醒**：初始方案不等于最优方案。任何瓶颈归因、耗时或正确性结论必须等实测后才更新。

## 2026-11-11 · S01 实际学习中的设计结论（Review 草稿，未收口）

**决策状态**：learner 在网页对话中参与推演，暂定「每个 (b,q,hkv) 一个 CTA」为**第一版可学习的候选**，不是最优 CTA/warp/tile 的实测结论。S01 收口与 S02 开始仍须 learner 确认。

### 1. Producer/Consumer 和 shape ledger

```text
C03: block_ids[B,N,Hkv,Ksel], valid_count[B,N,Hkv]
C04: Qmain[B,N,Hq,D], Kmain/Vmain[B,N,Hkv,D]; G=Hq/Hkv
for (b,q,hkv): Q_group[G,D], selected K/V [M,D] (M 每行可变)
  -> QK score [G,M] -> per-head selected-only softmax -> PV [G,D]
  -> O[b,q,hkv*G:(hkv+1)*G,:], LSE[b,q,hkv*G:(hkv+1)*G]
```

- C03 Selection 与 C04 Main 分离。使用 `valid_count` 限制有效前缀；canonical block_ids 升序无重复、-1 在尾部、local 已由上游保证；Main 仍须对 block→token 做 tail/causal/padding 过滤。
- P2 `gathered_sparse_gqa` 为冻结 selected-only 数学 Oracle（它不接 `valid_count`）；与 GPU consumer 比较时要求有效支持集合一致。C02 FA2 贡献在线 m/l/acc 机制，不直接套用共享连续 K Tile 的假设。
- 同一 (q,hkv) 的 G 个 query heads 共享 K/V/support，但 Q、score、m/l/acc、O/LSE 各自独立；不同 q 即便同一 hkv，support 也可能不同。

### 2. Ownership 与并行粒度

- 候选：一个 Triton program/CTA 负责完整 (b,q,hkv) 的 G 个 heads 的 O/LSE；每个输出位置唯一写入，不需要跨 CTA partial-O 归约。CTA 内部的 warp/thread 协作不等于没有同步。
- CTA 数量 B*N*Hkv；增加 G（保持 B,N,Hkv）只增大单 CTA 的 Q[G,D]、Score[G,BK]、m/l[G]、acc/O[G,D]，不改变 CTA 数量。
- CTA 工作总量不等于同时驻留的 Tile 资源占用；采用 CTA 内循环依次遍历 selected K Tiles，保留在线状态，可处理多个 Tile 而不同时 materialize 全部 score。
- 每轮 Tile 内 QK/PV/reduction 可以按 Triton layout 并行；最小方案暂采用跨 Tile 顺序在线更新，而非同一 Query 的 Split-K 跨 CTA 计算。跨 CTA 拆 Key 后需要 partial 状态和受控 combine，额外全局数据交互及同步机制；暂不实现。
- Block 内 token 地址连续，Block 间按 selection 跳跃；不规则性不等于已证实的 DRAM 瓶颈。相邻 Query support 不同，不能复用普通 Dense FA2 的共同 Key Tile 而忽略 Query-specific mask。

### 3. Tile 与数学

- 逻辑 `block_size`、Triton Key Tile 宽度 `BLOCK_N`、Online Softmax 更新粒度是三个不同概念；可以相同但无强制相等。learner 识别「按一个 selected block 一轮」只是简明 baseline，最佳物理 Tile 仍待实验。
- Online Softmax 不依赖 Key token 原始位置连续：m/l/acc 在每个 Query Head 跨轮延续；无效 token 不能入分母，全部无效 tile 的数值安全留待 S02 设计。分块的局部 softmax 结果不可直接平均；如要并行 combine，需统一最大值基准并重标定。
- S01 数值讲解（教学手算而非 GPU 运行）：支持 token [0,1,2,3,8]，score [0,0,0,0,ln2]、V 第一维 [10,20,30,40,100]，得到 O 第一维 50、LSE ln6；展示跨块 m/l/acc 的正确递推。

### 4. 仍未决定 / S02 唯一切入点

- **未定**：实际 BLOCK_N/循环打包方式、warp 数和布局、dtype/容差、一个完整合法 tiny fixture、host/kernel 签名、完全无效 tile 的安全更新、最终性能优劣。
- **延后**：多 Query 合并/union、KV-outer/reverse worklist、跨 CTA Split-K、优化式 GQA 数据复用/流水线。P3-C05 深入物理 group reuse，原 P4-C01（新版 P5-C01）学 reverse metadata/worklist；不将这些变成 C04-S01 前置。
- S02 下一步：同一个 tiny fixture 上手算 metadata slot→block→token→K/V 地址、causal/tail/padding masks、G 个 head 的状态与输出 ownership；确认后才制定单 Kernel/单 Host。没有运行 GPU、写 Kernel、测性能或确认 S01 Gate。

## 2026-11-11 · S01 Review 确认与 S02 教学关注点

Learner 在此前归档的 S01 Review 基础上明确要求“检查后续 Intra-CTA Parallelism 的安排，然后继续”，据此 S01 作为**架构设计单元**收口并进入 S02；并非 Kernel、性能或编译证据的 PASS。第一版 (b,q,hkv) 单 CTA / GQA-group ownership 是 S02 的 baseline 候选，性能未定。

核对课程表发现：原 C04 S02/S03 已有 Tile/loop、Warp 布局和实现，但没有明确要求 learner 能将逻辑 Tensor Tile 的并行轴与 CTA 内 Warp/Lane 的执行区别对应；S05 的 resource/IR 归因亦未被作为该机制的明确消费者。现将该检查点嵌入 C04 TASK 与 task_plan；不新建单元，不提前要求 production 优化。

S02 的第一项任务从 hand fixture 的 slot/block/token 地址与 mask ledger 开始，再连接 Q[G,D]、K/V Tile 和 Score[G,BLOCK_N] 并行计算轴。尚未开始 GPU 实验。

## 2026-11-12 · S02 Design Review / S03 实现合同（learner 同意候选）

**结论的性质**：S02 的 Tensor/Dataflow 设计与首版测试配置得到 learner 同意；以下均为**未编译、未运行的候选**，不是正确性、Tensor Core 利用率或性能证明。S03 核心计算仍由 learner 亲自实现。

### D1–D4：执行/数值合同

- Program/CTA owner 为 `(b,q,hkv)`；组内 `G=Hq/Hkv` 个 Q Heads 共享该 query+KV-head 的 Selected K/V，独立维护真实 head 的在线状态 `m[G]`、`l[G]`、`acc[G,D]`（acc 是跨 key 归约后的 Value 加权**向量**，不是每个 key 的存储）。
- `slot = 0..valid_count-1` **动态循环**，每轮一个完整 selected 数学 Block；因此初版 `BLOCK_N=block_size` 只是物理/数学粒度的暂时巧合。合法的 canonical block 每轮至少含一个当前 query 可见 token；不额外实现全无效 tile 的 branch。未来改成更小 Tile 时须检查并可跳过全无效 tile，不能让全 `-inf` 更新生成 NaN。
- 对每轮 `token_id=block_id*block_size+offset`，`valid=(slot<valid_count)&(block_id>=0)&(0<=token_id<N)&(token_id<=q)`；相同 token-valid 条件用于 masked K/V load（other=0）和 score masking（-inf），不能将 0 填充值错误计入 Softmax。
- QK/PV 首选 `tl.dot`；Score 维度 `[G,BLOCK_N]`，在 Key 轴做 max/sum，PV 收缩 Key 轴，跨轮递推 rescaled m/l/acc，最终 O=acc/l、LSE=m+log(l)。**Q padding 行必须数值安全且不写回**。

### D5-A/B：初版物理计算/精度候选

```text
GPU: A4000 / SM86（在本地当次运行前确认）
actual G=2, D=64, block_size=16, Ksel=2
Q real [2,64]；Q compute tile [16,64]（BLOCK_M=16，额外 head 行 padding）
K/V tile [16,64]；QK score [16,16]；acc compute [16,64]
num_warps=4 为初始候选；仅 real G=2 rows 对应输出 owner/store
Q/K/V FP16；score 与 m/l/acc FP32 累加；PV 的概率输入转换 FP16
O FP16，LSE FP32（P2 frozen Oracle LSE 继承 Q dtype，比较时明确转换与舍入差异）
```

`tl.dot` 的实际合法 shape、layout、Tensor Core 指令/资源须在 S03 编译观察，不得当作已验证。用零 Q 或其他安全方式初始化 padded query 行，避免其 score/m/l/acc 更新发生全 -inf 导致 NaN；仅前 G 行写回 O/LSE。此处只是候选数值方案，S03 前固定比较口径并在真实运行中披露精度差，不能修改冻结 Oracle 来迁就输出。

### D5-C：唯一正式 GPU Fixture + 纸面恢复样例

- **纸面锚点**：`N=11,q=9,block_size=4,Ksel=3,block_ids=[0,2,-1],valid_count=2`，候选 token `[0,1,2,3],[8,9,10,11],padding`，Mask `1111/1100/0000`；learner 在对话中独立给出 token IDs 和 mask。此例只做语义检查，不要求单独编译 tiny `tl.dot` kernel。
- **真实候选主例**：`B=1,N=34,Hq=4,Hkv=2,G=2,D=64,block_size=16,Ksel=2`；`Q/B,N,Hq,D`、`K/V[B,N,Hkv,D]`；O `[1,34,4,64]`、LSE `[1,34,4]`。
- 所有 `(q,hkv)` 都有合法 canonical metadata 的**确定性生成方案**（两组 hkv 默认采用相同规则，专门检验 head-mapping）：`q=0..15→[0,-1],count=1`；`q=16..31→[0,1],count=2`；`q=32→[0,2],count=2`；`q=33→[1,2],count=2`。这样 local block 始终强制入选，选块唯一/升序，包含 q32/q33 support 不同；末块 Block 2 对 q32 仅 token32 有效，对 q33 为 token32/33，有 causal+tail。输入 Q/K/V 固定 seed，使用可复现的非退化 FP16 数值。
- **唯一 Host/Kernel**：S03 由 Codex 仅按授权准备机械 fixture/Host 和保留 learner 核心 TODO 的单个 Kernel 入口；输入 Q/K/V、block_ids、valid_count、必要 stride/shape/scalar，输出 O/LSE；冻结 P2 `gathered_sparse_gqa` 作为 selected-only Oracle，独立 `masked_dense_gqa` 用于同 support 语义 cross-check。比较时输出/Oracle dtype 和两条 FP16/FP32 数值路径差异显式标注；不能未经运行宣称 parity/容差已满足。首轮只验证主例，再按实际 blocker 扩展。
- **Intra-CTA 学习边界**：learner 能解释 logical axes QK `[G,D]@[D,BK]→[G,BK]`、PV `[G,BK]@[BK,D]→[G,D]`、Score 的 key reduction、跨轮状态和 padded rows；实际 warp/lane 映射和最优配置由 S03/S05 编译资源与实测核对，不以理论 Tile 元素数推出线程的精确分工。
- **尚未完成的事**：没有 Kernel 源码、Host fixture、GPU compile/run、真实 parity、benchmark 或 profiler；这些是 S03–S05 的正式任务。


## 2026-11-12 · S03 Handoff 补充核对

### 1. 六步 Pipeline 的章节边界

learner 整理的六步工作流需要明确分成两个阶段：

- C03：Index Tile/Index QK → causal BlockMax → Midx → Selection → block_ids/valid_count。
- C04：消费 block_ids/valid_count → Main K/V Gather → Main QK → causal/tail mask → Online Softmax → PV/acc → O/LSE。

C04 不接 Midx，不重新执行 Index QK、BlockMax 或 Selection。C04 内部把 Selected Block 地址生成、Main K/V Gather 与 FA2 Main Forward 融合在一个 Kernel launch 中；不 materialize 全局 selected-K/V 中间 Tensor，也不将 C03 producer 与 C04 跨阶段融合。

三类索引分开记录：Program/CTA ID 标识输出 owner；block_ids 值是选中的数学 Block ID；slot 是 metadata 槽位；token_id 才是原始序列位置。

### 2. 代码复用事实

- C02 learner-owned Dense FA2 源码的实际位置是 runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py，核心 entry 为 dense_fa2_forward_kernel。
- C04 复用 C02 的 QK/PV tl.dot、FP32 m/l/acc、alpha rescale、概率转 FP16 与 O/LSE 写回模式；把连续 K/V traversal 替换成 block_ids 驱动的 Selected Block Gather，并增加 GQA ownership 和 causal/tail mask。
- C02 Kernel 是独立 Program/CTA entry，不能在 C04 Kernel 中作为普通 nested kernel 调用；目前不先抽取公共 helper。
- C02 的 VO_COLS=32 是其独立 Dv 配置，不能机械复制到 C04；本次 C04 fixture 的 Q/K/V/O head dimension 都是 64。
- P2 gathered_sparse_gqa 与 masked_dense_gqa 是只读 Oracle；support.py 也是只读合同。

### 3. Metadata dtype 核对

直接检查 runs/p3_c03_selection_learner/selection_experiment.py 的 triton_select_blocks：block_ids 与 valid_count 的 Host 输出缓冲区均以 torch.int64 分配。因此 C04 Host fixture 和输入接口采用 int64，以匹配实际 C03 producer；未获明确理由不自行改为 int32。

### 4. S03 固定接口与 Fixture

- Host 输入：Q [B,N,Hq,D]、K/V [B,N,Hkv,D]、block_ids [B,N,Hkv,Ksel] int64、valid_count [B,N,Hkv] int64、block_size。
- Host 输出：现有 AttentionOutput(output=O,lse=LSE)；O [B,N,Hq,D] FP16，LSE [B,N,Hq] FP32。
- 第一版只支持 CUDA FP16 contiguous Q/K/V；不扩任意 stride/dtype，不接 backend/model。
- 正式主 fixture：B=1,N=34,Hq=4,Hkv=2,G=2,D=64,block_size=16,Ksel=2；每个 KV group 使用 q0–15→[0,-1]/1，q16–31→[0,1]/2，q32→[0,2]/2，q33→[1,2]/2。
- 用同一组 FP16 数值转 FP32 作为两份 P2 Oracle 的输入，使 Reference O/LSE 以 FP32 计算；GPU O 转 FP32 比较，GPU LSE 原为 FP32。首轮诊断容差继承 C02 的 2e-2，不代表最终 C04 tolerance 已通过。

### 5. 状态与证据边界

S02 已完成设计 Review；S03 仅激活实现任务。Codex 只准备一个实验脚本、一个 run wrapper、机械 Host/Fixture/Oracle 和一个留有核心 TODO 的 Kernel entry。Program ID mapping、Q/K/V 地址、Gather、Mask、QK、Online Softmax、PV 与 stores 仍由 learner 亲自完成。未授权前 Codex 不运行 compile、GPU、tests、benchmark 或 profiler。实际 raw run 只能由 learner 运行后记录；当前没有新实验结果。

## 2026-11-12 · S03 Correctness Checkpoint

### 实现与数据流结论

- learner 在单 `(b,q,hkv)` CTA ownership 下完成 Program ID mapping、GQA group mapping、Q/K/V 地址、按 `valid_count` 的 Selected Block traversal、causal/tail mask、QK、Online Softmax、PV 以及 O/LSE 写回；归档时保留 Kernel 原样。
- Host 从实际 Tensor 推导 B/N/Hq/Hkv/D，按元素 stride 启动 `B*N*Hkv` 个 Program；当前候选仍是 `BLOCK_M=16`、`BLOCK_N=16`、`BLOCK_D=64`、`num_warps=4`。这些配置已能正确编译运行，但其布局、Tensor Core 指令、资源占用和性能仍未分析。
- `n256` Fixture 的 remote block 随 query、KV head（及可扩展 batch）变化；例如 q=36 的不同 hkv 会得到 `[0,2]` 或 `[1,2]`，q=255 的四个 hkv 分别得到 `[0,15]`、`[1,15]`、`[2,15]`、`[3,15]`。因此 PASS 不依赖不同 Query/KV group 共享 support。

### 原始验收证据

| Case / raw-run | 配置 | Oracle O/LSE mismatch | Kernel O/LSE mismatch | Kernel max abs error O/LSE | Exit / status |
|---|---|---:|---:|---:|---|
| `n34` / `20261112_223457_IImccs` | B1 N34 Hq4 Hkv2 G2 D64 | 0 / 0 | 0 / 0 | `3.25202942e-04` / `4.76837158e-07` | 0 / PASS |
| `n256` / `20261112_223640_nPTz5c` | B1 N256 Hq32 Hkv4 G8 D64 | 0 / 0 | 0 / 0 | `3.31938267e-04` / `4.76837158e-07` | 0 / PASS |

- 两次运行均来自 RTX A4000 / SM86，使用 PyTorch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8；raw-run 保存了实际命令、环境、GPU 快照、源码快照、stdout/stderr 与退出码。
- 较大的 max relative error 来自接近零的参考值；两套 Case 的 max absolute error 均小于 `3.4e-4`，且按预先固定的 `rtol=atol=2e-2` 逐元素 mismatch 为 0。这里记录原始统计，不据此宣称容差最优。
- Triton launcher 编译时出现 `_POSIX_C_SOURCE` 重定义 warning，但没有 CompilationError、CUDA error、Traceback 或 AssertionError；两次退出码均为 0。

### 尚未证明

- 未将真实 C03 `block_ids/valid_count` producer 接到 C04 consumer；当前 metadata 仍由 Host Fixture 构造。
- 未做 benchmark、Profiler、TTGIR/PTX/SASS、寄存器/Shared Memory/occupancy 或 4/8-Warp 对照，不能声称当前 Tile/warp 配置性能良好。
- 未覆盖 backward、backend/model 集成、跨阶段 fusion 或 production 泛化。S03 Correctness Checkpoint 不等于 C04 Gate PASS，也不自动激活 S04。


## 2026-11-12 · 当日学习反馈收口与下一次复习锚点

- Learner-owned S03 Kernel 的正确性结论以 `56a3fad` 的源码与两套 raw-run 为唯一 GPU 证据；`n34`/`n256` O/LSE mismatch 均为 0。没有新增 GPU 测试，不把“文档收口”当成 S04 验收或性能结论。
- **学习中的高优先级缺口**：CTA 固定 Query Token 后 M 轴代表组内 Query Heads；`slot → block → token` 的逻辑索引与实际地址；K/V Load 的填 0 和 Score Mask 的 `-inf`；Padding Head 全 `-inf` 行的安全基准 `m_safe`、最终 `l_safe`；Online State 的 `alpha[:,None]` 广播。API 遗忘（如 `.to(tl.float16)`）单列，不等同机制不懂。
- **教学侧需要修正**：导师应始终基于 learner 当前真实代码讲解，不提前假定下一步已实现；一次只定位最关键的错误，命名稳定，区分语义误区与 API 笔误。不把所有疏漏归因 learner。
- 完整真实错误、根因、8 道闭卷复习题与建议复习间隔，统一链接到 [S03 Learner Error Review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)，不在这里重复写第二套答案。
- **下一次唯一学习入口**：[task_plan.md](task_plan.md) 的 S04 准备项。先短闭卷 R1/R3/R4，再确认固定边界 `B>1` 与真实 C03 Producer → C04 Consumer 的最窄集成合同；不重开 S03 Kernel 设计，不开始 S05 性能实验。

## 2026-11-14 · Stage B2 G1 Smoke 原始报告回读

- learner 运行的固定 `N1024/K8/Main` Compile→NCU basic→NSYS 三组证据均 exit0，validator 只读重放均 PASS；三组 correctness、metadata snapshot、input tensor 身份和六个 source SHA 一致。
- Compile 目标链包含 Main 的 TTIR/TTGIR/LLIR/PTX/cubin；PTX 为 `sm_86`/128 threads，Triton metadata 记录 4 warps 和 10752 B dynamic shared memory；NCU 另行回读到 64 registers/thread。
- NCU CSV 只有一个 `sparse_main_forward_kernel` data row，8 passes；grid 4096、block 128、64 regs/thread、10.752 KB shared。Basic 指标和 occupancy 字段可读，足以完成 G1 四层验收，但 profiler duration 不能替代正式 Benchmark latency。
- NSYS SQLite `quick_check=ok`；3 条 Kernel activity 是同一 Graph node 的三次 replay，NVTX `b2/main/n1024/k8` 覆盖目标。Graph node creation event 的 3 行不是 3-node graph；runtime manifest 仍为单 node。
- NSYS 使用 software-instrumented Node trace；Unified Memory tracing warning 与本目标无关。Optional NCU 四类计划仍 `NOT_READY`，本轮不放行 G2/G3 或课程状态变更。完整审查见 [S05_B2_G1_SMOKE_REVIEW.md](S05_B2_G1_SMOKE_REVIEW.md)。
