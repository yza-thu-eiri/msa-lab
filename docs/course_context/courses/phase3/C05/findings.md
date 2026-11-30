# P3-C05 · Findings

## S00 备课依据与已确认决定（2026-11-19）

- 原 C05 的 group-fused Main 核心设计已经在 C04 完成；未完成的是 matched lower-reuse 对照。C05 增加自主结构性优化闭环，不重复学 C04。
- C04 现有观察（见 [Handoff](../C04/HANDOFF.md)）：N8192/K8 Main 1.839 ms；64 regs/thread、10752 B dynamic shared、No Eligible 42.32%；循环中存在 Q LDSM 重复、跨 warp Max/Sum、布局转换以及 buffer/scratch 同步。不同证据统计口径不可混为时间，H1/H2 未因果区分；这些是候选入口，不是指定优化答案。
- 保留同一数学输入、support、head 语义与输出，先普通 Triton。复用对照可与结构优化共用证据；单纯配置扫描不足。具体 ownership、设计、假设、实现路径及测量细节尚未确定，由 learner 在 S01 以后主导。
- Gate 只先固定覆盖范围，在真实学习后细化任务与通过条件；C06 可选择原 C04 baseline，性能提升不是通过的必要条件。

后续仅写实际设计选择、发现、反证与未决问题；S00 无新实测。

## 2026-11-19 · 教学入口复核

Learner 确认原 S01 提示未有效引导学习，认可区分教学推进与工程设计。修订后受控模拟显示可以直接进入机制讲授，但首轮仍有旧知识重复、冷启动与续学停点混用的风险；本轮以同一二维 reduction 串联控制权和 layout，增加实际 C04 TTGIR 定位与具体可用表达，分开从头和续学入口。项目旧 ZIP/README/manifest 属 2026-07-26 历史版本，与当前路线/代跑合同冲突；按 [Workspace Bootstrap](../../../WORKSPACE_BOOTSTRAP.md) 明确 Git 真源，项目附件是否人工替换须单独确认。记录的是导师教学设计审查，不是 learner 学习进度或 Gate 证据；未新增 GPU/编译实验，不改学习状态。


## 2026-11-22 · 控制抽象选择：Triton 与 Gluon

- **教学纠偏**：此前多轮把“普通 Triton 源码如何间接影响 lowering”讲成主线，导致围绕不能保证的行为反复讨论，未回答工程上如何直接表达执行约束。后续不再用间接源码技巧替代显式 DSL 能力。
- **版本事实**：仓库 `uv.lock` 锁定 `triton==3.6.0`（Torch `2.11.0+cu128` 依赖）；本章目标设备为 A4000/SM86。Triton v3.6.0 源码导出 `triton.experimental.gluon`，其 `BlockedLayout` 显式描述 per-thread/per-warp/per-CTA 分布；Ampere 模块提供 `mma_v2`，要求 `NVMMADistributedLayout(version=[2,0])` 与左右 `DotOperandLayout`；同版本 Gluon 有 Ampere `async_copy`。
- **证据来源**：[v3.6.0 Gluon intro](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/01-intro.py)、[layouts tutorial](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/02-layouts.py)、[`mma_v2` implementation](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/experimental/gluon/language/nvidia/ampere/__init__.py)、[`mma_v2` Ampere-gated test](https://github.com/triton-lang/triton/blob/v3.6.0/python/test/gluon/test_core.py#L1423-L1455)、[async-copy tutorial](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/03-async-copy.py)。
- **可表达/不可保证边界**：Gluon 可显式表达 Thread/Warp/CTA 元素映射、MMA Operand layout、Shared Memory descriptor/layout 与 Ampere async copy；它仍不提供固定物理寄存器编号或无 spill/固定 SASS/固定性能保证。`DotOperandLayout` 是 operand 的分布/类型约束，不是寄存器分配承诺。实际 lowering 和资源仍需编译证据核验。
- **本轮未验证**：未在 learner 本机环境 import Gluon、编译 Gluon kernel 或运行 GPU；API 可用性来自 v3.6.0 锁定依赖及该 tag 源码，不写成本机运行证据。未提出 GQA owner/Tile/Kernel 方案。


## 2026-11-22 · Gluon Shared Memory Descriptor 与 Async Buffer 机制

### Shared Memory Descriptor：对象、存储与布局

- smem_layout 是布局描述，不负责分配内存，也不承载数据；它规定逻辑 Tensor 坐标如何映射到 Shared Memory 地址。
- gl.allocate_shared_memory(dtype, shape, layout) 分配指定形状/类型/布局的 Shared Memory 区域，并返回 shared_memory_descriptor。a_smem 应理解为 pointer-like descriptor/handle，而不是裸指针或数据 Tensor；它携带 dtype、shape、layout 等信息。
- a_smem.store(src) 将 Distributed Tensor 的值写入 descriptor 所引用的 Shared Memory 区域。源 Tensor 的 Thread Ownership 与目标 Shared Layout 的地址组织属于不同层面。
- a_smem.load(target_layout) 读取该 Shared Memory 区域，并在 Gluon 语义层返回采用 target_layout 的 Distributed Tensor。它不仅是普通指针解引用；目标 Layout 明确了读取结果的 Thread Ownership。物理 lowering（例如是否出现特定 shared-load 指令）仍须检查 IR/PTX/SASS，不能从 API 名称直接断言。
- a_smem.index(...) 用于取得 descriptor 所引用区域的子区域视图；它本身不是把矩阵元素读入寄存器的 .load()。
- 因此需要严格区分：
  1. 源 Distributed Tensor Layout：元素原先由哪些 Thread 持有；
  2. Shared Memory Layout：元素在 Shared Memory 中如何组织地址；
  3. 目标 Distributed Layout（例如 DotOperandLayout）：读出后元素如何分布给 Thread，以满足 MMA Operand 的布局合同。
- 可用概念路径表示为 BlockedLayout Tensor -> Shared Memory descriptor -> load(DotOperandLayout) -> MMA Operand。这是逻辑数据/Ownership 路径，不是对固定物理指令序列的保证。

### Async Copy：buffer 正确性与重叠

- 对 ring buffer，producer 写入的逻辑 tile 与 consumer 读取的 tile 必须映射到同一个物理 buffer slot（通常比较各自的 modulo slot）；不能只看两个计数器的名字或原始整数是否相等。
- commit_group 表示把已发起的异步复制归入提交组；提交顺序本身不等于设备端复制已经完成。consumer 读取前需要满足相应的 wait/readiness 依赖。
- Producer→Consumer 的“数据已准备好”与 Consumer→Producer 的“buffer 已可覆盖/复用”是两条不同依赖。只等待 copy 完成不自动证明 consumer 已经结束使用该 buffer。
- 同步 Shared→Register 读取完成后，若后续计算只消费寄存器副本，Shared buffer 可在读取完成后复用；若异步消费者仍直接使用 Shared Memory，则必须等消费者结束对原 buffer 的使用后才能覆盖。
- 每次 copy 后立即等待可以保留数据正确性，但会消除本可重叠的异步执行窗口。Pipeline 的 Fill/Prologue 建立初始 buffer 状态，Steady State 重复执行生产/消费与重叠，Drain/Epilogue 收尾尚未完成的工作。
- 以上为本轮教学中已讨论并由 learner 表示理解的机制模型；具体 wait_group 参数语义、barrier/transaction 细节和编译器 lowering 仍以 Triton 3.6.0 对应源码、PTX ISA 与真实编译证据为准，不在本条记录中扩张成已验证结论。

### 参考入口与未验证边界

- Triton v3.6.0 Gluon descriptor API：python/triton/experimental/gluon/language/_core.py。
- Triton v3.6.0 Ampere async-copy 教学代码：python/tutorials/gluon/03-async-copy.py。
- C04 已有 TTGIR 是后续对照材料；本轮没有重新采集或验证新的编译产物。
- 未进行本机 Gluon import/compile、GPU/Profiler 实验；没有新的 PTX/SASS、寄存器/Shared Memory 资源或性能证据。


## 2026-11-23 · GQA 低复用对照的待验物理假设

Learner 自主建议：每 CTA 从 (b,qtoken,hkv)（C04 高组内复用）改为 (b,qtoken,hq)（较低复用），原来 G 个 Query Heads 共用 K/V 的 CTA 变为 G 个独立 CTA；K/V 和选块地址仍由 hkv=floor(hq/G) 映射。初步预期 CTA 数增 G 倍、同组 K/V 重复 Global Load、可能提高并行机会，并提出 Shared 使用减少与编译器可能抵消差异的假设。

证据/待检验：Cache 命中率与 DRAM 流量不能由 Load 请求倍数推算；每 CTA 与累计 Shared 的单位不同；单 Query Head 按原 M16 MMA Tile 运行时可能增加 Padding 和物理 MMA 次数；CTA 是否不足需要结合真实 Grid、SM 数/驻留 CTA、Eligible Warps、工作波次数判断。此处是 learner 的“第一版设计假设”，不是已批准对照实现或实测结论。


## 2026-11-23 · S01 审查结果与遗留

- 独立编程与实测缺口：S01 讲过 Gluon 布局/Descriptor/MMA/async-copy，但未在 learner 本机导入、编译、运行和验证 Q Operand 是否真的常驻寄存器；仅有 C04 旧 TTGIR 证明重复 Q local_load 源点。
- 工作假设：同一 Gluon 完整 Main 下，Q Fragment 循环内/外两变体可尽量隔离 SSA Live Range 影响；最终 SASS、Spill、寄存器分配与性能需要新的真证据，不能将源代码位置当成结果。
- GQA lower-reuse 候选的 CTA=(b,qtoken,hq) 来自 learner；当前只冻结“数学任务/输入和输出不变、需审查名义 MMA/CTA/Cache/Shared 等混杂”的对照合同，不冻结具体代码组织；S02/S03 继续。
- Stall/同步曾有 C04 IR/NCU 信号，但尚无单一因果归因；作为后续候选，不抢占 Q 实现路径。S01 形式化学习负担问题见 C05 Learner Notes。

## 2026-11-23 · S02 Gluon 三变体复核：物理变化与限制

真实证据均已在 branch `learn/phase3` 归档，原始回读/数值详见 [S02 Review](S02_REVIEW.md)，不是性能测量。

- **Q Hoisting 确实改变 lowering 位置**：相同 Gluon Group-Fused 计算路径中，Q Shared→DotOperand 的 `ttg.local_load` / PTX 4 条 Q `ldmatrix` 由 selected-block 循环内移到循环外；PTX 静态条数不变。基于固定 valid_count 的路径计数，n34 416→272、n256 7936→4096；需要 SASS/动态计数/计时进一步判断实际收益。
- **寄存器实际结果与直觉不同**：Baseline n34/n256 都是 124 regs/thread，Hoisted 分别为 121/118，Low-Reuse 分别为 125/127；三个变体两 Fixture 均 0 spills、4096 B shared。Live Range 变长不保证寄存器数上升；寄存器下降也不直接证明 occupancy 或延迟改善。
- **GQA 低复用对照已落地，但混杂不能抹平**：learner 独立提出 CTA=(b,qtoken,hq)，配 `hkv=hq//G`，每 CTA 有效 M=1，保留 M16/N16/D64、4 warps。High→Low 的 CTA 数 n34 68→136、n256 1024→8192；TTGIR 的 QK/PV `tt.dot` 与 PTX 的每 loop-body QK/PV 各 8 条 `mma.sync` 均保留。因此全体 CTA 的名义 MMA 路径量随 G 增加；高低版本不是“只改变 K/V Load”的纯净消融。
- **数值语义**：三变体 n34/n256 均 O/LSE mismatch=0，O 最大绝对误差分别 3.2520e-4/3.3194e-4（固定测试的允许容差为 atol/rtol=0.02）；不代表所有输入或精度模式都已验证。
- **Mask 的正确概念模型**：按无效原因区分 Ownership、Bounds/Tile Padding、Algorithm/Causal；不是执行阶段的三种互斥 Mask。高复用 `qm<G` 同时体现每 CTA 有效行与 M16 Padding；低复用为 `qm<1`。全局 Head 数 `Hq` 不是当前 CTA 有效 M 行数。Global Load 对无效数据填 0 不取代 Softmax 前 Score=-inf。
- **未决**：SASS、真实 Cache/L2/DRAM 与 Eligible Warps、Occupancy、性能和 Joint 端到端影响，均保留 S03 或本章后续消费者；Stall/同步专项仍后置。

## 2026-11-23 · S03 性能归因的初始可证伪分歧（尚无新实测）

- 起点是 [S02 Review](S02_REVIEW.md) 中**已经观察**的 Gluon Q `local_load`/PTX `ldmatrix` 循环外移、n34 416→272 与 n256 7936→4096 的理论 PTX 路径执行计数，以及 regs/thread n34 124→121、n256 124→118，无 Spill，Shared 4096 B。计数不是 SASS 动态执行数，不是延迟节省的直接测量。
- **机制假设（未验证）**：减少重复 Q Operand 读取可能减轻 Shared→Register 指令/发射压力或缩短选块循环的关键依赖链；**竞争解释（未验证）**：若关键成本被 MMA、K/V、Score/Softmax、其他同步、CTA/SM 调度或 Graph/Launch 固定开销主导，该减少可能对总时间不显著，编译调度与资源变化也可能改变结果。无需在没有计时前判断谁成立。
- High/Low 的物理工作量不匹配是**已确认混杂**：Low CTA 数增长 G 倍，仍为 M16 MMA 单有效行；缓存层级流量、可用并行度与实际时延仍未知。“K/V 请求重复”不等于“DRAM 读取重复”。
- 调查要求保持 evidence hierarchy 与公平计量：TTGIR/PTX、SASS/NCU、热 CUDA Graph Event、原始失败/环境状态分别记账；C04 单对象 hot same-address graph replay 不能直接类比单次冷请求或 Joint/训练。learner 设计与初判优先，导师提供必要新机制及审查，不在此处预写实验结论。


## 2026-11-25 · S03 K8 Q Hoisting：等待成本、源码热点与后续候选

- 证据来自 learner 采集并推送的 `runs/p3_c05_s03_reuse_performance/ncu_c05_standard_20261124T133146Z/`，读取版本 `42847c63d80cd0edbf9faed4784e91cddcc1605b`，K8 baseline/q_hoisted 的 raw.csv、sass.txt 与 ncu-rep 内 CUBIN .debug_line。NCU replay 时间 1544.864→1411.744 us（−8.62%），与独立热计时分开；动态 warp instructions 197125120→198045696（+0.467%），SM active cycles avg 1848742.917→1688550.542，executed IPC active 2.221387→2.443487。Active warps/SMSP 3.941882→3.936492，eligible 1.138937→1.180024，issue active 55.58%→61.13%。未依靠平均驻留量增加。
- 动态 SASS 按 opcode 汇总 LDSM 2068480→262144（削减1806336，与理论一致）；HMMA 8273920、LDS 12574720、STS 3823616、SHFL 4136960 均不变；BAR 2330624→2396160（+65536）。右图 pipeline instruction utilization 乘回 active cycles 后，LSU/ALU/FMA 工作量约 −7.03/−5.26/−4.86%，Tensor/XU/CBU 基本不变，ADU +38.29%、Uniform +1650.69%（低基数）。不是访存字节量；左图 cycles 指标不是指令 latency。
- Warp State（warp-cycles / issued instruction）：MIO throttle .972576→.496423，Barrier 1.057146→.692146，Math throttle .830695→.704096；Long SB .558041→.848825、Wait .997186→1.182603、Short SB .325628→.366430。前两项为最大下降项，不是独立 wall-time 贡献；Long/Short SB 增长不等于对应 load 次数增长。Selected=1 是分母参照而非硬件阈值，多个 warp 可同时等待且被其他 warp 发射覆盖。
- learner 先在 NCU Source 中定位两版最大的源码级 MIO 热点为 V Layout Conversion（baseline line123 / hoisted line125），最大 Barrier 热点为 QK score 行（109/111）对应 LDS。导师按原始 SASS 与 CUBIN .debug_line 汇总核对：V MIO NI 2399→1876，K conversion 1525→634，Q load 1369→126，QK 1153→438；全部 MIO NI 9035→4399。V 占比 26.6%→42.6%，并非变慢，而是其他热点下降更多。最大单 PC MIO NI 分别为 Q LDSM 610 与 V LDS 191；与源码聚合排名不是同一问题。QK Barrier NI LDS 2523→1651；全部 Barrier NI 6335→3845。All sample count 86645→79020；原始采样次数与聚合周期指标、wall time 不直接等价，源码映射不等于严格执行阶段边界。
- **后续候选（未激活）**：V Layout Conversion 是两版最大源码级剩余 MIO 热点，可在 learner 选择结构优化方向时回访；目前不证明改布局必然加速。其他同步改善的竞争解释：重复 Q LDSM 减少可能减轻跨 warp/CTA 的 MIO 资源竞争，改变各 warp 同步前进度差；同时编译器指令组织及同步位置也改变（BAR 数量增加），未独立测得实际到达时间差或单因素因果。不能说 Q hoisting 直接删除 K/V 同步、或所有同步都改善。
- learner 明确认可“数学/软件组织→编译指令→硬件执行与资源→Profiler 观测层级→工程判断”的体系化教学，希望后续持续使用。当前已完成 Source 定向诊断教学；下一自然步骤为 Memory Workload Analysis（尤其 Long SB 与真实请求/Cache/DRAM），随后 High/Low matched timing 与物理成本。未代跑、未改 kernel、未验收 Milestone A、未激活 S04/S05/Gate。


## 2026-11-25 · S03 K8 Memory / Wavefront 工作量闭合

- 同一 standard NCU run，learner 首读 Memory Chart/Shared Table，发现 GUI baseline 表格 +inf/未显示；远端 baseline/hoisted raw.csv 均为 1188 列且采集 exit=0，无需因 GUI 问题重采。NCU --clock-control none 警告非损坏证据；SM 平均时钟 1199.77/1198.54 MHz，不能保证每个 replay pass 完全一致。GUI cache hit/比较百分比与 raw 同名 counter 略有差异，暂以明确 raw counter 比较。
- Global load requests 2618368 不变，load sectors 16671504→16671584，L1 global load miss sectors 14666704→14700721；L2 TEX device read miss sectors 691968 不变；DRAM read 22193024→22193792 B，write 16991872→16998400 B，总量基本不变。Long Scoreboard 增长难以由 miss 数增加解释；请求排队、依赖暴露、编译调度等仍为竞争解释。Mem Busy 63.384643→51.796097%，不等于 DRAM 流量。
- Shared Memory Table：LDS 12574720、STS 3823616 动态次数不变，LDSM 2068480→262144；全部 shared wavefront 硬件计数 45659266→31291471、load wavefront 33688380→19217711；bank conflict 计数 8536064→1310720。Memory Table 的 load wavefront/conflict 包含 LDSM 对应工作，不能读成普通 LDS 变慢/变快。硬件 aggregate 与 Source Counters 口径分开，不强行闭合。
- 对两版实际 sass.txt 按 opcode 汇总 Source Counters (actual/ideal/excessive)：LDS 17104896/17104896/0 不变；STS 6889472/6627328/262144 不变；LDSM baseline 16547840/8273920/8273920，hoisted 2097152/1048576/1048576。四条 LDSM.16.M88.4 每次均为 8 actual = 4 ideal + 4 excessive，两版单次访问成本不变；.4 名义 4×8×8×2=512 B，理想 4 个 128 B 批次。减少 1806336 次 LDSM，Source actual wavefront 减少 14450688，ideal 与 excessive 分别减少 7225344，完全解释该口径全 kernel wavefront 差值（40542208→26091520）。不是独立 wall-time 归因。
- learner 初判 LDS 次数不变、LDSM 大幅减少、wavefront/conflict 随之下降；纠正：次数相同不能保证编译调度或地址相同；减少冲突总量不等于改善单次冲突。区分 reuse（减少 I）与 layout（减少单次 excessive）。反事实：仅消除 baseline LDSM excessive、其余不变，LDSM actual 8273920，削减量是本次 hoisting 削减量的 57.26%；仍为实际 hoisted LDSM actual 2097152 的 3.945 倍。若对现有 hoisted 再消除全部 LDSM excessive，最多减少 1048576 个 Source wavefront（本次 hoisting 削减量的 7.26%），不能换算成同等时间收益。learner 正确指出单次布局优化减半，比例分母需澄清。
- 后续候选（未激活）：Q shared layout `SwizzledSharedLayout(vec=8, per_phase=1, max_phase=4, order=[1,0])` 与 `q_smem.load(dot_a_layout)` 的 bank mapping/Swizzle 改善；现有实测 LDSM excessive 明确，但未逐 lane 重建 LDSM 地址与冲突根因，不宣称修改具体参数必然消除冲突。V Layout Conversion 仍是之前定位的最大源码级剩余 MIO 热点。未修改 kernel、未代跑、未激活 S04/S05/Gate。


### 追加：Q Shared Bank Conflict 的实际地址推导（2026-11-25）

- 从同一 K8 hoisted ncu-rep 的 CUBIN .nv_debug_ptx_txt 读取真实 PTX；%r3=tid.x、%r83=global_smem；首条 Q ldmatrix.x4 的地址 offset=(tid.x & 15)*128 + (((tid.x & 3)*16) XOR (tid.x & 16)) B，其余三个地址为 offset+64、offset XOR 32、(offset XOR 32)+64。对应 Q FP16 M16/D64、SwizzledSharedLayout(vec=8,per_phase=1,max_phase=4,order=[1,0])，相对基址每行128B；逻辑第0列块的行0..7偏移 0,144,288,432,512,656,800,944 B，映射四组4-bank区域 0..3,4..7,8..11,12..15 重复两遍（基址只旋转 bank 号）。每8 lane 地址组的八个16B行请求发生2-way冲突，四矩阵理想4、实际8 wavefront，与每条 LDSM 实测完全一致；不是单纯依据源代码猜测。对同一静态地址规则，max_phase=8 是可预测的读侧候选，不代表新 lowering/写侧/性能已经验证。
- Q 写侧亦存在额外成本：真实 PTX 首个 st.shared.v2.b32 地址相对 base 为 (((tid.x & 120)<<4) | ((tid.x & 7)<<3)) XOR ((tid.x &24)<<1)，第二条 +64 B。每 lane 8B，理想2 wavefront；每16 lane 处理组跨两行，两行访问同一组16 banks 的不同地址，2-way。Hoisted SASS 0x1100c6ef00/ef10 STS.64 各执行65536次、actual262144、ideal131072、excessive131072；合计262144 excessive，正是全部 STS excessive。源码对应 Q allocate_shared_memory(value=q_tile) 的初始写入；Layout 定义本身不执行访存。以上是实际 PTX 地址映射与 SASS Source 计数闭合，并非逐周期硬件追踪；未修改 kernel 或重新采集。


### 2026-11-25 · Q Swizzle 教学收口与可迁移设计模型

- Learner 经逐步图示理解：Q FP16 [16,64] 行跨度128B；每个 m8n8 子矩阵有8个16B行请求，而不是每行读取128B；4个连续4B bank 的分析分组 G0..G7 与逻辑 vector V0..V7 是不同概念。无 swizzle / phase2 / 实际phase4 / 假设phase8 对单个 m8n8 的静态服务模型分别为8/4/2/1 wavefront；仅 phase4 有当前实际 PTX/NCU 证据。此前 learner 混淆整个子矩阵与单行请求的大小、phase 周期与冲突倍数，图示后表示理解。
- 核对 Triton v3.6.0 [swizzledSharedToLinearLayout](https://github.com/triton-lang/triton/blob/v3.6.0/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L55-L96)：对本例 p=(r//per_phase)%max_phase，物理 vector=v XOR p，地址=128r+16*(v XOR p)+2e（e 为 vector 内 FP16 元素偏移）。XOR 置换整行所有 vector，不只是 V0；不是加法或循环移位。STS 每个16-lane服务组写相邻两行各64B，phase8 虽使 R4..7 前后半区交换，却令每对相邻行仍用同一半组 bank；在原访问组织下写冲突仍为2-way。反事实第二条 STS 地址相对第一条应 XOR 64 而非始终 +64。Learner 正确预测 phase8 不能解决 STS，追问是否侵占第二条 STS 的位置；说明全局双射使两条写的地址一起改变而非覆盖。
- **可迁移设计候选（未实现/未实测）**：将行低3位重新排列为 phase=((r&1)<<2)|((r&6)>>1)，周期 [0,4,1,5,2,6,3,7]。对现有 LDSM 8行×16B、STS 相邻2行×64B 服务组织，前者八组 bank 互异、后者每对行的半组 bank 互补；静态模型可同时消除读写冲突。是否可由锁定版本 Gluon 表达、是否保留指令组织及最终性能均未验证；不是指定 S04 方案。Learner 表示理解并要求记录。
- Q Hoisting 调查的证据收口：K8 热时延 1564.045→1432.906 us（−8.385%），K2 仅小幅趋势；动态 LDSM/Source wavefront 削减闭合，MIO/Barrier 等等待改善与发射效率提升支持机制解释，DRAM流量和平均驻留近似不变；不能定量拆分各机制的 wall-time 贡献。保留 Q Hoisted 作为 High-Reuse 对照符合既有 S03 合同，不等于已决定 C06 最终后端。若在现有 Hoisted 上消除全部 Q LDSM+STS excessive，静态最多减少1,310,720个 Source wavefront（已实现 Hoisting 削减14,450,688的9.07%，也是现有全 kernel Source actual 26,091,520的5.02%），不是时延预测。此处停止 Q Swizzle 专项，V conversion 仍是后续候选，转 High/Low 的 CTA/名义 MMA/Cache 教学；未代跑、未改 kernel、未宣布 Milestone A 或 S03/Gate 通过。

### S03 High/Low 物理工作量教学反馈（2026-11-25）

- Learner 无提示正确预测：Low-Reuse 仅一个有效 Head 并不使 M16 MMA 工作量下降，部分非 MMA 操作可能减少。随后明确自评能理解/审查导师的计算，但独立建立 CTA/Tile/MMA/动态执行总账困难；尚未实际独立推导，不能计为掌握或 Gate 通过。
- 教学补位：暂停 Cache 新机制，先通过独立小例建立数学 shape → 名义 Tile/MMA coverage → 实际 Warp 执行/复制 → CTA 循环次数与 Grid 求和的分层账本。特别区分几何上所需的 MMA 数与每 Warp 的静态 PTX 条数，不默认乘 num_warps；当前 High K8 的 129280×16×4=8273920 与归档 NCU HMMA 闭合；Low 的 8 倍已由同一 NCU run 的 Low SASS Source Counters 实测确认，见下方 2026-11-27 更正。完成一个短迁移题后再按实际表现推进，不重启旧章节。

### 2026-11-27 · S03 题 5 教学重构与 K8 工作量账本

- Learner 指出题 5 的原题表述过度压缩、数字来源和计算层级混在一段，难以看出应从何处开始。导师重新按 Grid ownership → valid_count histogram → CTA-loop 总量 → per-loop geometric/static MMA → dynamic Warp-level HMMA → Grid 总量 → 对照混杂因素展开；此反馈归因于题面/教学组织，不记为 learner 能力缺口。
- 当前 K8 synthetic fixed-support workload：B=1,N=4096,Hq=32,Hkv=4,G=8,D=64,block_size=16,Ksel=8。High owner=(b,qtoken,hkv)，Grid=1*4096*4=16,384。Low owner=(b,qtoken,hq)，Grid=1*4096*32=131,072；每个 High CTA 对应 G=8 个 Low CTA，hkv=hq//G，因此同组 Low CTA 继承同一 support/valid_count。
- README 的 synthetic metadata 合同 count=min(Ksel,local_block+1)，local_block=floor(qtoken/16)。每个 valid_count=1..7 对应16个 query token ×4 KV heads=64 High CTA；剩余 4096-7*16=3984 token ×4=15,936 CTA 的 valid_count=8。High histogram 总 CTA=7*64+15,936=16,384。Low histogram 每项乘8：1..7各512，8对应127,488，总CTA=131,072。
- CTA-loop 总量：High=64*(1+...+7)+15,936*8=129,280；Low=8*129,280=1,034,240。Ksel=8 是容量上限，不能用 Grid CTA*8 代替实际 valid_count 求和。
- 每轮 QK 几何覆盖8、PV覆盖8，共16；S02 PTX 每 loop body 静态 QK/PV 各8条 mma.sync。归档 `n4096k8_q_hoisted_sass.txt` 与 `n4096k8_low_reuse_sass.txt` 均有16个 HMMA SASS PC。NCU Source Counters 的 `Instructions` 列：High 每 PC 517,120、合计8,273,920；Low 每 PC 4,136,960、合计66,191,360。分别除以 CTA-loop 总量129,280/1,034,240，均为64个 Warp-level HMMA/CTA-loop，即16个静态 PC ×4 Warp。故 High 与 Low 的 Grid HMMA 都有归档 NCU SASS 计数支持，Low 不再标记为预测。Source Counters 的 `Thread Instr Executed` 是每条 Warp 指令的32个 lane 执行数，不应再把它当 Warp 指令数乘回去。
- 对照混杂：High→Low 同时使 CTA 数、累计循环数、名义 MMA 总量按G增长；有效 M 行仍是同一组8行，但名义行从16增至128，有效行占比50%→6.25%；同时 K/V 地址请求从组内共享变为跨CTA重复，Cache命中与DRAM字节不能由请求数推断。因此不能把时间差解释为纯K/V reuse 效应。该K8支持为synthetic fixed-support，不等同于真实routing分布。
- 本轮是导师带领下完成计算与机制解释；不据此记录为 learner 已独立完成全账本。本轮未新运行 GPU/Profiler；已回读既有 NCU run 中 High/Low K8 的 SASS Source Counters。未修改 Kernel、未验收 Milestone A/S03/Gate。


### 2026-11-27 · High/Low K8 HMMA NCU 证据更正

- 更正本文件同日题 5 账本条目：此前将 Low K8 HMMA 标为预测、称 Low K8 NCU 未采集，是导师漏读已归档文件造成的记录错误。`ncu_c05_standard_20261124T133146Z/` 实际同时包含 `n4096k8_q_hoisted_sass.txt` 与 `n4096k8_low_reuse_sass.txt`；采集 run HEAD 为 `698bb4d2636d3058d370bb3bf3eb962b8036a1ea`。两份 kernel 源文件在当前 `learn/phase3` HEAD 与 run HEAD 的 Git blob SHA 相同，故源码身份一致。
- 按 SASS Source Counters 的 `Instructions` 列逐 HMMA PC 汇总：High 有16个 HMMA PC，每 PC 517,120，合计8,273,920；Low 有16个 HMMA PC，每 PC 4,136,960，合计66,191,360。与 CTA-loop 总量分别相除，均为64条 Warp-level HMMA/CTA-loop。`Thread Instr Executed` 列分别是对应 Warp 指令数的32倍（32 lane），不是另一种应乘入 Grid 指令数的系数。
- 因而 High/Low 的 Grid HMMA 都是既有 NCU/SASS 实测，不是“Low 预测”。Low/High=8，与 Grid loop 总量之比一致；该计数闭合不代表 Low 时延必然是 High 的8倍。
- 这是归档证据回读与文档纠错，没有新跑 GPU/Profiler、没有修改 Kernel；learner 尚未独立完成整张账本，Milestone A/S03/Gate 仍未验收。

### 2026-11-28 · High/Low 归因闭合

- K8 总 warp 指令约198.05M/1415.95M（7.15×），NCU时延1.411744/10.213568 ms（7.235×），聚合速率0.988×；CTA-loop、HMMA均8倍，Global Load Requests 2618368/20684800，L2 Read Sectors约14.70M/88.28M，DRAM约22.19/22.44 MB。Active/Eligible warp 和 issue active 近似。支持 workload inflation，未隔离唯一瓶颈；counter scope 不假设严格相加。摊销每 loop 成本不等于循环体精确指令数。
- 正式热计时7.286×，与 NCU 一致。Cache eviction 取决于复用距离/竞争访问，超容量不必然带来8倍 DRAM；A4000 为 GDDR6。NCU kernel replay、clock-control none、cache-control all；cache/clock、serialization、instrumentation/replay 均可能扰动，当前一致不推广。Q Hoisting BAR 动态数上升、归一化 Barrier stall 下降，等待不能直接由 BAR 数推断。
- 工程决定保留 Q Hoisted High，证据与边界见 [S03 Review](S03_REVIEW.md)。停止 S03 新调查；后续由 learner 自主寻找结构优化入口，预审不公开候选、位置或收益，尚未实施/实测。

### 2026-11-28 · K-only 预取假设与证据校正

- K8 Q Hoisted SASS 原始证据：`runs/p3_c05_s03_reuse_performance/ncu_c05_standard_20261124T133146Z/n4096k8_q_hoisted_sass.txt`。f7e0/f7f0 LDG 写 R38–39/R36–37，f900/f910 消费 R39/R36，Long SB All Samples 4664/493；f8b0/f8c0 V LDG 写 R44–47，701a0/701c0/701e0/70210 PRMT 对应 Long SB All Samples 0。直接 def-use 与 stall 类型相容，但未读完整 scoreboard control bits，不能定位每次等待的唯一物理请求；sample counts 非 cycles。K 等待可能也覆盖 V 延迟。
- K8 Baseline→Hoisted 总动态 warp 指令 197125120→198045696（+0.47%），更正旧“总指令减少”表述；普通 MOV 计数不含全部 move-like 指令。Q LDSM 减少与总体指令增加不矛盾。
- 首轮待证假设：单级 K-only 预取使 K producer/consumer 跨迭代、减少暴露等待；保持逻辑工作量、原数值合同，增加 K live range 和相关 metadata。资源、静态代码、重算/MOV、occupancy/spill、V 新暴露和 wall-time 均待新编译/实测；不预报收益。设计与教学证据见 S03 Review §5、S04 Start Card；本条不是新实验。

### 2026-11-30 · Short Scoreboard Producer Attribution 接口边界

- 两份原始报告 SHA-256：High
  `c4bb7a415d3219b9b20a9d4af32ec08ceae6cd949a2d81c8a1e04a21ddcc437d`，
  K-only `03a6efb59357091bae407f38c07a40bab630b07b949e0136cd4cad27398ed65b`。
  本机唯一 NCU 为 `2025.1.1.0 (build 35528883)`。
- NCU CLI report import 的 Source/SASS CSV 只有 Warp Stall Sampling consumer 列与
  `stall_short_sb` All/Not-issued；官方 `ncu_report` 对每份报告实际读取 1 range、
  1 action、1193 metrics，Producer `Attributed Stalls` 候选为 0。公开 action API
  只有 metric、SASS/PTX/source correlation 等，不提供 GUI scoreboard attribution。
- NVIDIA release notes 显示 SASS scoreboard dependencies 在 2025.2 加入 Source 页，
  instruction mix / scoreboard dependencies table 在 2025.3 加入；当前文档定义
  `Attributed Stalls` 为将 long/short scoreboard 的 not-issued warp stall samples
  归到 producer location。它是 GUI 派生分析，不是本机报告 action 的普通 metric。
- Consumer 独立核验闭合：High All/NI 为 4484/2526，instance sums 相同，非零 PC
  53/50；K-only 为 6595/3071，非零 PC 76/72。API 单位为 `warp`，语义是 sampled
  warp count；不是 cycle 或 wall time，且 consumer 位置不能冒充 producer。
- 因真实 Producer 输入未取得，Producer 非零记录数、分类总量、Top 20 与 consumer
  residual 均保持 `N/A`。最小恢复动作是在 2025.3+ GUI 中以 SASS、Absolute、Full
  precision 启用 `Attributed Stalls — Short Scoreboard`，用页面 Export→CSV 各导出一次，
  再运行已归档脚本。此结论只是数据接口/证据边界，不是性能根因判断。

## 2026-11-30 · Prefetch 调查阶段性证据账（暂停微观归因）

- Hot CUDA Graph 同地址单次调用 GPU event，见 `runs/p3_c05_s05_prefetch_performance/run_20261129T065506Z_yOJSDxqK/summary.csv`。N256 c1/c2/c8 与 N4096 c2/c8 的 K-only 相对 High 延迟分别 −3.70%/−0.55%/+1.00%/−2.14%/−0.01%，KV +5.87%/+12.43%/+14.34%/+13.78%/+16.74%。cap1 无跨轮预取；微小差异不宣称统计显著；N130 c8 是不同编译资源专题，单列 K-only +9.70%、KV +6.73%，不混入 aligned 机制归因。
- N4096/c8：High/K-only/KV 的 registers/thread 118/128/161；SM86 四 warp CTA 的寄存器分配取整后理论 CTA 驻留 4/4/3，achieved occupancy 32.8312/32.8452/24.6022%。NCU W(issued warp instructions) 198121451/212254180/202688665，L(warp active cycles per issued inst) 6.441780/6.014312/5.513763，A(active warps per scheduler cycle) 3.939587/3.937876/2.950553；NCU duration 1410.688/1411.616/1648.384 us。T≈W·L/(S·f·A) 为宏观核算关系，不是独立因果模型。K-only 的 L 改善与 W 增长抵消；KV 的驻留下降是重要已证代价，不能称为唯一根因。
- K-only Long SB per-issued 0.843898→0.357561，Short 0.366831→0.511104；合计下降约28.25%，MIO throttle 0.496192→0.266145，Barrier 0.691787→0.642436。Wait/Short/Dispatch 等部分增加；局部 MMA accumulator RAW 和 shared 依赖相容，不证明 compiler regression、shared 饱和、单一微观根因或可消除等待。
- Codex 37de0d2 的旧版 CLI/Python 接口阻塞已由 learner GUI export 部分解除。2026-11-30 原始 high.csv/konly.csv 的 SASS 表分别864/1272行；上方高级源码表不重复统计。此轮重新核验附件哈希及实际内容：GUI Attributed Stalls 未按 Long/Short 拆分，合并 producer 归因 High→K-only：LDG7427→2373、STS1087→3244、LDS954→1883、BAR800→1688、LDSM538→865、SHFL1340→943、MUFU280→341、其他390→473，合计12816→11810。consumer Long/Short not-issued 4889/2526→1836/3071，与原始 NCU 一致。合计不守恒，不可当作唯一采样或时间，也不能将非LDG都当成Short。Short-only producer 仍未知。原报告及接口审计保留，不覆盖原历史。
- 动态 executed warp instructions 三版198045696/212179456/202614784。K-only 净增14133760 (+7.14% 约数)，主要 IMAD +3947264、PRMT +3873792、ISETP +2840576、NOP +2257920；其余完整分解见 Learner Notes f23751f。核心 HMMA、FFMA、FADD、FMUL、FMNMX、SHFL、LDG/LDS/STS 执行次数相同，不证明相同数据路径或访问模式。opcode 差异尚未建立源码语义级必要性、可控性或真实收益。
- 工程判断暂缓：证据足以解释大方向，不足以宣称明确可实施的新优化或最终选择。教学先补源码→物理执行→lowering→指令组的知识桥接，再依据真实证据判断是否值得继续。详见 S04 Start Card 当前续学教案。S04 active、count=0 defensive 未完成，S05/Gate/C06 未激活。


## 2026-11-30 · 教学深度、先修与路线再审查（研究备忘，待 learner 审议，不是执行合同）

### 范围与证据

Learner 要求在连续教学摩擦后重新研究培养目标、先修依赖、深度和实际学习路径，先归档再讨论是否修改计划。远端审查基线 `45e26f5788e44670787b78faf23e8a0539226295`；已核对 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、AI_INFRA_CURRICULUM（§1、§4 P3、§5）、LEARNER_CURRICULUM_PROFILE（11-01、11-18 等）、C05 TASK G01–G07、S04 Start Card、S03 Review、C02 Handoff、C05 progress/findings 与 Learner Notes。历史教学反馈已在 Learner Notes 的 e29d0ff、45e26f5 留存；本节不重复造动态状态。

事实：C02 已亲手完成 Reduction/Dense FA2、4W/8W 编译和测量对照（带引导归因）；C05 已亲手实现 Q Hoisting、Low-Reuse 与首轮 Prefetch，S03 工程收口；S04 已有 count 1–8 O/LSE parity、资源扫描、NCU 与 W/L/A / opcode 分析。C05 S03 Review 明确完整 CTA/Tile/MMA 工作账、后段 NCU 归因有导师支架，跨周独立保持未验证。K-only 设计是 learner 自主探索并经教练审查，不冒称完全无提示。现有工程成果不能替代个人掌握证据。Count 0 defensive 未完成；当前仍 S04 active。原 GUI CSV 字节归档待本地补齐；当前不阻塞教学。

教学事实：learner 反复要求不要长篇抽象讲授、固定正在看的 N4096/C8/High、需要知道指令对应如何建立但不想成为 instruction 专家；逐条 SASS 和 PTX 导致明显挫败。之前导师先从热点直接要求归因，再补 layout 却以同一复杂 kernel 的地址/常量偏移/远距离寄存器 def-use 为连续课堂任务，违反了已有深度与先修约束。不是 learner 已学机制不合格的证据。不能简单把此前四个主题声明为已熟练，也不能由此重开历史 Gate。

### 外部参照与限度

- Stanford CS149 2025 lecture index: https://gfxcourses.stanford.edu/cs149/fall25/lecture/ ，工作分配、locality/communication、GPU/CUDA、data-parallel patterns、DNN 映射等组织顺序；非该课程每项作业的独立完整审查。
- NVIDIA CUDA Best Practices §2.2 APOD: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html ，先定位高影响问题再增量优化与验证，不要求事前掌握全部优化方法。
- Triton Gluon official tutorial https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html ，并通过 GitHub 实读本仓库锁定 v3.6.0 的 https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/02-layouts.py (blob 537b580e0b3e8fbf78216bc31f220ddaf9b583b2) 与 https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/03-async-copy.py (blob 0abe84359d0e2dea579635104be9c1a82e9ad999)。前者由 memcpy/transpose 的访问连续性进入转换及 shared bank，后者由 elementwise add 进入 async copy、commit/wait、多缓冲。v3.6.0 Ampere API `python/triton/experimental/gluon/language/nvidia/ampere/__init__.py` (blob 38b012f017bfef9be182d70b4e6fe768565bfc1e) 确认 mma_v2 可用。使用版本固定代码，不复制 Hopper/Blackwell 或官方 MSA 实现。
- NVIDIA PTX ISA SM86 相关 warp-level MMA fragment 参考 https://docs.nvidia.com/cuda/archive/11.5.2/parallel-thread-execution/index.html；用于按需查阅 mma.m16n8k16，而非学习整套 ISA。Nsight Compute https://docs.nvidia.com/nsight-compute/NsightCompute/index.html 与 https://docs.nvidia.com/nsight-compute/ComputeTriage/ （后者仅检索摘要，全文未取到）；Source correlation 与 register dependency 是按需诊断工具，最新版 UI 不承诺本机 NCU 2025.1.1 有相同功能。GPU MODE https://github.com/gpu-mode/lectures 仅用于专题资源索引，不宣称逐讲审计。
- 教学研究 Sweller et al. (2019) Cognitive Architecture and Instructional Design: 20 Years Later, https://doi.org/10.1007/s10648-019-09465-5；Renkl & Atkinson 等关于 fading worked solutions, https://doi.org/10.1023/B:TRUC.0000021815.74806.f6；编程场景研究 https://doi.org/10.1177/07356331231174454 。支持针对新领域先示范再撤除支架的一般原则；不等于已验证针对本 learner 的最优教学效果。

### 培养目标与深度合同建议

总纲主线 P3→P4→P5→P6→P7 及 C05 G01–G07 无证据需要降低或重排；要补的是物理执行模型与工具能力，不把 SASS 逆向作为新增 Gate。核心六项：计算组织（数学→Tensor→Tile/CTA/Warp）、数据组织（ownership/layout/storage/reuse）、执行组织（依赖/同步/liveness/overlap）、成本建模（有效/名义工作、访问与资源）、实验诊断（控制变量/证据选择/反证）、工程决策（设计实现、正确性、收益适用范围与取舍）。以未来能独立实现/审查/修复核心机制为目标。

必修独立能力：shape/stride/address/mask 正确性；CTA/warp/lane 数据归属、代表性 layout 分布与 replication；线程内/warp 内/跨 warp 数据移动与同步必要性；coalescing/向量访问和 shared layout/bank 的机制与取舍；MMA 逻辑 tile/warp fragment/instruction shape/名义工作与 padding、累计状态；reduction/online state 的协作和生命周期；pipeline 的 producer/consumer、buffer reuse、资源反作用；用资源/计数/计时/Oracle 核验一项工程假设。精确 SASS 不作为前置。
按需工具能力：TTGIR 读 type/shape/layout、关键 op 和 loop-carried state；PTX 读最小常用句型、.loc、ld/st、predicate、bar/shfl/mma，能定位局部问题；SASS 识别有工程意义的指令族、关键 producer/consumer、静态 vs 动态计数，借文档/NCU/AI 对关键操作交叉核验。无需同时通读三个层级，不考寄存器编号、常量参数 offset、opcode 全表或完整 CFG/DAG、手工指令调度、完整 MLIR/LLVM/ptxas。源码/TTGIR/PTX/SASS/NCU 分别回答不同问题，证据不充分时承认不确定，不能让工具输出代替个人因果判断。
延期专项：复杂 swizzle 精确优化、手写 PTX/SASS、compiler passes、架构专有极限调优等，仅真实研究消费者触发；CUDA C++ 的代表性亲手实现仍是总纲要求，不因降低汇编深度删除。是否前移一个最小显式 CUDA 桥接需要 learner 同意并依据必要性判定，不自动新增语言课。

### 先修依赖与建议路径（尚未激活）

真实缺口有三类：Tensor→thread 视角、硬件机制→Gluon 控制、预测→证据工具。数学/shape、CTA、online softmax、GPU 层级已有实践，按需复用；不把已学与独立熟练混同。实际推进先用独立可控最小案例（不等于替 learner 写目标代码；可纸面/阅读，真实 GPU 运行仍由 learner 且需授权），再回真实 High/K-only。小例的价值在于隔离单一变化、可手算、可核证，而不是退回从零学 CUDA。

| 段 | 新机制与必要先修 | 教材/实践及能力停点 |
|---|---|---|
| A 线程执行与数据分布 | thread id、FP16/FP32字节和寄存器、shape/stride、warp/CTA、向量与合并访存；复用既有 GPU 和 Layout | 1D/2D copy 小例，两种 BlockedLayout；手推少量 lane 地址/ownership，解释向量宽度与 coalescing 的差别、重复映射；回 High K load，核两条 LDG.E.64 及0x40，不追全地址整数树。已理解者直接跳过重复讲授。 |
| B 数据交换和 Layout Conversion | 线程私有寄存器、warp shuffle、CTA shared、barrier、bank 基础 | 先用小型 transpose/布局变化，区分 logical permute 与 physical redistribution；展示同线程、warp 内、跨 warp 的具体数据搬运，理解何时需要同步和资源；回 High K→dot_b，用 TTGIR trans/convert 和 SASS STS/BAR/LDS 证明本次路径；若不懂目标 fragment，先补 C 的最小 warp MMA 接口，再返回，不强求线性背诵。 |
| C Tensor Core | 矩阵分块、warp collective、fragment；SM86 mma_v2 以16x8x16为代表 | 一个 warp 的小 GEMM（A/B/C fragment 语义与几何，查官方 fragment 图），再 High QK/PV；分清几何覆盖与实际 warp replication、padding/有效工作，核 archived HMMA 动态数；不手算全部 lane-register 地址或背 fragment 公式。 |
| D Reduction/状态 | 局部值、warp shuffle、shared 跨 warp 合并、同步；复用既有 softmax | 1D sum 或小二维 row max/sum，判断归约轴是否跨 lane/warp、输出 ownership；复用 C02 产物，回 High scores→m/l/acc，理解通信量和精度/状态；不重复全部 online softmax 数学。 |
| E 执行依赖与生命周期 | producer/consumer、loop-carried state、地址/Mask/predicate 最小知识、寄存器预算 | 用两轮独立 load/use 小例比较串行与提前 load，画数据生命区间，区别逻辑 prefetch、实际调度与异步 shared copy；回已有 K-only 与 KV 实测。Async copy 的路径/commit/wait 与 buffer reuse 按实际需要补，不新增必须实现的优化。 |
| F 证据与独立迁移 | 前述物理模型与工具最小语法 | 每段按需用真实 IR/NCU 核证；最后在代表性陌生小操作上由 learner 选择所需证据、解释机制、提出反事实并判断可控性，允许查资料及机械定位辅助。导师完整示范→共同分析→有限独立迁移；不是新增 Gate 或编译器逆向考试。 |
| G 工程收口 | 复用真实 Prefetch W/L/A、opcode 和资源 | 问额外工作是否已影响决策、是否有可验证且可控的新假设、是否值得继续。未证微观根因保留；不强求新加速、不重复全矩阵。count=0 仍需处理，S04/S05/Gate 依原合同和 learner 明确确认。 |

教学执行：每轮一个工程问题，先源码/小例→手画物理执行→导师示范最少证据→一项有意义的预测/同类变式→自然停顿；不要先发完整 IR、逐行 SASS、大统计表或答案式讲义。练习要与前面知识同类且有明确下一消费者；对未教知识直接补。优先使用当前 N4096/C8/High 已匹配 cubin SHA 的产物与已有 C02 小例，必要时才另做 micro-kernel/实验；任何新增核心实现归 learner。工具层按问题选：layout/ownership 查 TTGIR/可视化；指令宽度、async/MMA 查少量 PTX/SASS；真实动态工作/等待查 NCU；时延用公平 benchmark。检查 source/cubin/输入/指标范围，避免 source correlation 当精确语义映射。导师机械定位/统计，learner 解释和决定；不能把导师演示计为自主证据。
深度止损：能解释机制、预测可控变化、选择/核对一份有效证据并说出局限即可转向下一主题；若仍无法理解，先判断是物理模型、DSL API、工具语法或题面缺口，补最小前置，不展开整条指令链。低层调查仅在其可能改变当前 correctness/性能/设计决策时开展；若无法区分假设或收益上界很小，记录未证并停止。无需要求每一机制都做新 GPU 实验、每轮考试或固定时长，保留自然迁移与独立性验收。

### 变更建议与未批准项

建议选项 A 继续既有复杂 kernel 逐条 walkthrough（不推荐，已有失败）；B 保留总纲/TASK，仅在确认后修订 S04 Start Card 的教学主线与实际入口（推荐，优先用小例补模型并回真实 High）；C 若小例仍不能建立 thread 视角，经 learner 同意插入短显式 CUDA C++ 桥接（条件方案，保留总纲代表性 CUDA 实践，不把整个 CUDA 课提前）；D 大范围重排 P3/P4（目前无证据支持）。正式改动若批准：Start Card 为唯一实际教案、task_plan 仅更新指针/必要 checkpoint，CURRENT_STATE 仅在确认后的实际入口变化时维护，通用 COACHING_PROTOCOL 已有相应原则不必立即重写，profile 仅在复盘确认后提炼长期偏好，TASK/Gate/总纲不因本次纠偏降低或增加范围。当前仅归档研究与建议；未改 Start Card/task_plan/CURRENT_STATE/TASK/总纲/协议、未运行新 GPU 或改 Kernel、未重新激活/关闭任何单元。方案效果尚待真实教学与独立迁移验证。

### 2026-11-30 · 续审补充：教学架构与可观察停点（研究建议，未批准）

在 db5a742 复审及 ad40f7a Learner Notes 指针基础上补充，不另建教案。实读 C02 HANDOFF、C05 S01/S02/S03 REVIEW 与当前合同。独立回查 CS149 2025 lecture index、NVIDIA APOD §2.2–2.3、Gluon Layouts 正文、Nsight Compute 文档、Sweller et al. 2019、Renkl & Atkinson 2004 及 programming worked examples review（https://eric.ed.gov/?id=EJ1381113）。NCU Compute Triage 全文未获取，仅摘要；外部材料是参照，不是个体教学效果证据。

S01 原计划普通 Triton 控制与 GQA，11-22 扩大到 Gluon；S02 完整 Gluon baseline 由导师提供，learner 自主修改关键变体；S03 工作账及后段归因有支架。故不可把复杂 Gluon baseline 的存在当作独立构建能力，也不可要求通过逐条反汇编补回该实践。C02 已完成 masked load、reduction、FA2 及 4/8W 实测，不重开。实际缺口是改变消费约束后重建物理数据流、控制表达及证据选择，而非 opcode 记忆。

正向模型：语义→任务/ownership→物理数据和计算组织→依赖/资源→成本/实测/决策。IR/Profiler 是横向证据层，不是必须依次通读的课程层级。正向预测与定向证据反查均必修，后者允许工具，但不能接受 AI 黑箱归因。建议先以熟悉 High 的工程问题引入；若卡在机制，用一个隔离变量的最小例（copy、transpose、warp MMA、row reduction、两轮 pipeline）补足后马上回 High。可纸面或复用 C02，不新增必跑套件。若线程视角仍阻塞，经 learner 同意可用最小 CUDA C++ 桥接，不默认前移总纲 CUDA 实践。讲 dot_b 前按需给足目标 fragment 的最小知识。

可观察停点（非正式 Gate）：改变 blocked layout 能判断代表性 lane/warp ownership、每线程数据、连续与合并访问；给源/目标分布能判断通信层级及同步；给 GEMM 与 MMA shape 能估算名义工作及 padding/replication；给归约轴与 layout 能预测协作范围；给两轮 load/use 能解释 live range、依赖与资源代价；给明确性能假设能选择最相关 TTGIR/PTX/SASS/NCU/计时证据，核对并说明局限。自然消费者与有限陌生变式即可，不新增逐项考试。已懂则跳过；卡住只补阻塞前置。向下深挖前明确结果会改变何种正确性、设计或性能判断；不能改变则停止。导师先示范，逐渐撤除支架；不将示范计为独立掌握。最终依 G01–G07 正式验收，count=0 仍待处理。

后续建议：先批准仅修改 S04 教案并实测教学效果，不先重排 P3–P7；后续 hybrid autograd、KV state、backward ownership、runtime/graph、通信各为自然复用消费者。若出现跨章必要先修缺口，再评估依赖/收益/成本并获批准。保留 CUDA C++ 代表性实践及 compiler/IR 真实读用要求。本轮仅归档研究建议；不修改 TASK/Start Card/CURRENT_STATE/协议/总纲/未来计划，不改 Kernel、不代跑 GPU、不关闭或激活单元；教学效果未验证。

### 2026-11-30 · 独立复审结论：有条件认可，教案实施前需收敛

基线 a3c16a87e6dbe9a114c6f33029154487266f73f0。核对 AGENTS/CURRENT_STATE/COACHING_PROTOCOL/C05 TASK/S04 Start Card/总纲、既有 findings；额外实读 CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK、KNOWLEDGE_RETENTION_MATRIX、C01/C02 Chapter Review、S02/S03 Review。外部本轮实际回查 Gluon Layouts、NVIDIA CUDA Best Practices §2.2–2.3、NCU User Guide（网页当前版本不是本机版本；不作全量外部文献或未来课程审计）。

审计发现：A01 C05 由 Triton/GQA 扩到 Gluon 与指令专项，深度漂移（高）；A02 完整 Gluon baseline 为导师提供，个人从较小问题自主组织显式 layout/协作的能力尚缺充分证据（高，不等于确认不会）；A03 将定向 compiler/profiler 证据工具变为主线（高；热点驱动调查本身有效，但不宜替代必要机制教学）；A04 工程成果、引导式分析、独立迁移须分开（中高）；A05 CUDA thread-centric 视角可能值得前移最小实践，C01 有 CUDA/NVRTC coalescing 实证但脚本非 learner 独立从零实现（中高，不证明 CUDA 是 Gluon 硬前置）；A06 协议及领域手册已有先教、提示梯度、范围止损、learner 自主调查规则，反复未落实（高，非缺少更多通用规则）。

原 A–G 提案有条件通过，需修正：(1) 不把所有 D3–D4 能力或 A–G 主题都变成 S04 新必修；深度区分全课程目标、当前 C05 必要能力与后续自然复用。(2) 不能只听模型、看证据；需要至少一个有真实设计选择的有限正向 Gluon 实践作为建议补桥，例如独立组织小型 layout-sensitive copy/transpose 或同等已有任务变式；具体题面及标准待确认，不强制每主题新 kernel/考试，不要求重写 Sparse Main。(3) 先以已有 C01/C02 代码恢复 thread/warp/地址/协作视角；若不能独立表达，建议把总纲已有 CUDA C++ 代表性实践中的最小 thread/shared/sync 机制前移或先做短桥接，需 learner 批准；不把一次小练习自动算完成总纲全部 CUDA 实践。(4) 从 High/K-only 提取明确问题，隔离小例讲授后回真实消费者；按需选 IR，导师示范必要 opcode 再撤支架，最终 learner 主动选证据、定位原文并解释，不能永久由导师选证据。(5) 每个主题先定有限停点与未来消费者，不再开放式深挖；机制讲清并能应用于代表性变式即停止，未知细节不改变判断则留档。(6) 正式 Gate G01–G07 原样；当前工程缺口 count=0，S05 工程取舍、个人独立能力尚待确认。无证据支持把 W 微观根因全部破解、新加速或完整 SASS 阅读列为阻塞。(7) 教学与工程支线分离：不重新跑已匹配历史实验，新增小实践待批准且由 learner 实施；未来任务备课复用先修/深度边界而非现在全盘重写。建议先修订 S04 Start Card 与对应入口（待批准），协议若需变更只考虑落实机制，不复制规则；总体 P3–P7 暂保留，未逐章深审未来全部合同。此为文档与证据审计，不是能力实测/教学效果验证或 Gate PASS。未改 Kernel、未代跑 GPU、未修改正式教案/状态/总纲/协议，S04 active。

### 2026-11-30 · 执行合同改造建议（待确认，不是正式新教案）

Learner 明确反驳“文档很好只是未执行”：能被持续执行才是好的文档。接受该反馈，不能以增加原则或归责执行者代替可执行性设计。复核 a14bc04 的 AGENTS/CURRENT_STATE/COACHING_PROTOCOL/C05 TASK/S04 Start Card/findings；协议已有 385 行、规则齐全但反复未落实，当前 Start Card 仍是旧续学入口。建议结束反复审计，改造既有文档而非新增第二套合同：COACHING_PROTOCOL 将少量优先执行规则前置、合并重复表述，保留技术细则/历史证据；Start Card 只保留当前有效教学路线和明确的范围/先修/实际第一动作/停点/下一消费者；CURRENT_STATE 只指向已批准入口；TASK/总纲/G01–G07 不改。每个活动机制明确工程问题、可观察能力、前置、示范/实践、停止条件和禁止扩张项；每轮答复前静默核对是否增加核心能力、是否已到停点，不输出机械检查表。新增专题须说明必要性及承接并获批准；一次明确“讲不懂/太深/偏题”即停止原讲法，先辨别模型/表达/API/工具障碍，换隔离例或直接补知识，不用更多低层术语或要求猜；同类问题再次发生时暂停该支线，重新审查最小路径，不把反馈当作学员失败或自动关闭任务。单元交接只记已观察的能力、未完成项和下一动作；不用每次重读全部历史。

C05 建议路径：①一个有限的正向桥接实践：沿二维 tile 数据重组织（以 copy/transpose 为候选）建立 thread-centric ownership、地址与 coalescing、跨线程/跨 warp 数据交换、共享与同步；优先复用 C01/C02，最小 CUDA C++ 对照片段用于建立线程视角，是否亲手实现 CUDA 桥接按真实缺口和批准决定；learner 至少独立完成一个有 layout 决策的 Gluon 小变式，正确性与一项预期编译/性能证据，避免完整 CUDA/Gluon 课程或每主题新实验。②回 N4096/C8/High，以 K→QK→reduction→PV/状态为有限真实消费者，先补 MMA fragment 接口再解释布局转换；已掌握的数学、地址、mask、reduction 与生命周期按需调用；不通读 PTX/SASS，不追常量 offset/完整寄存器链；对明确工程问题选少量原始证据，导师示范后逐步交回选择/解释权。③恢复 Prefetch 已有证据，完成 count=0 defensive 及 S04 收口，再经批准进入 S05，完成工程取舍及原 Gate G01–G07；不要求破解全部 W/Stall 根因或新增加速。小例的具体选择及适用能力核验须在新教案中明确，不能新增独立 Gate；若既有独立证据已满足则复用。建议先批准文档重构与这一有限路径，再一次性实施、审查新旧规则有无冲突并实际教学；此处只是反馈/方案归档，尚未改正式协议、Start Card、CURRENT_STATE、TASK、总纲或 Kernel，未跑 GPU、未推进状态，效果未验证。
