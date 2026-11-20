# P3-C04 Learner Notes · S01–S05 与扩展复盘

> 本文件是 learner 的精炼复习入口，不是逐轮聊天记录。S01/S02 机制说明保留其学习时原貌；S03 已有真实 GPU correctness 证据。详细错误诊断与闭卷复习见 [C04 S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md)，进度以 `docs/course_context/CURRENT_STATE.md` 为准。

## S01 · Sparse Main 的系统边界与 Ownership

### 核心模型

~~~
C03 Index:
  Qidx/Kidx → Index QK → causal BlockMax → Midx

C03 Selection:
  Midx → Top-k + local forced + canonicalize
       → block_ids / valid_count

C04 Sparse Main:
  Qmain + block_ids / valid_count
    → selected block → token IDs
    → gather Main K/V
    → Main QK → causal/tail mask
    → per-head online softmax → PV
    → O / LSE
~~~

C03 的 Index QK 与 C04 的 Main QK 是两次不同目的的计算。C04 不消费 Midx，只消费最终 block_ids/valid_count。C04 不重做 Index、BlockMax 或 Selection。

### Ownership

- 第一版一个 CTA 负责一个 (b,q,hkv)。
- 组内 G=Hq/Hkv 个 Query Heads 共享这个 row 的 K/V 和 selected support；每个 Head 有独立 Q、Score、Softmax 状态、O 和 LSE。
- 不同 Query 的 selected support 可以不同，因此不能假设多个 Query 共用一套 K Tile。
- CTA 内可以用循环处理很多 Selected Blocks；CTA 工作量大不等于同时把所有 Key/Score 放进片上。跨 Selected Block 的 Online State 依赖决定首版顺序更新。
- CTA 内的 Tile/warp/lane 映射不是由逻辑 Tensor shape 或 num_warps 单独推断出来；S03 实现、S05 编译证据再核对。

### 延后假设

KV-outer 可能让多个 Query 围绕相同 K/V Block 组织，改善 K/V 复用和 dot M 轴填充；但它也需要处理不同 Query support 与结果状态归属。它是后续架构假设，不是 C04 当前 baseline。

## S02 · Sparse Main 的 Tensor/Dataflow 设计

### 最重要的轴关系

对一个 (b,q,hkv) CTA：

- G：GQA group 内的真实 Query Head 轴。
- D：每个 Q/K/V 向量的特征维度。
- BLOCK_N：当前计算轮的 Key Token 轴。

QK 收缩 D：

Q[G,D] @ Kᵀ[D,BLOCK_N] → Score[G,BLOCK_N]

Softmax 对每个真实 Head 沿 BLOCK_N 归约。

PV 收缩 Key 轴：

P[G,BLOCK_N] @ V[BLOCK_N,D] → O[G,D]

### learner 曾经混淆、现已纠正的心智模型

- Attention 权重 P 是对 Key Token 轴的标量权重集合。
- 每个 Key Token 的 V 是一个 D 维向量，不是一个标量。
- 输出 O 是这些 V 向量按 P 加权求和后得到的一个 D 维向量。
- 因此 acc[G,D] 保存的是尚未除以 l[G] 的 Value 加权累计向量；它不是按 Key 位置保存的概率或中间 V 列表。
- m[G]、l[G] 每个真实 Head 各一个标量；acc[G,D] 每个真实 Head 各一个 D 维向量。

### Gather 与 Mask

- metadata slot、block ID、token ID 是三个不同层次的索引。
- Block 内 token 地址连续；Block 之间根据 Query 的 Selection 跳跃。
- 同一 Token-valid 条件同时用于 K/V Load 和 Score Mask；无效 Load 填 0，无效 Score 填 -inf，避免 0 填充值参与 Softmax。
- 首版每轮处理完整 Selected Block；C03 canonical metadata 保证每个有效 Block 至少含一个当前 Query 可见 Token。未来若将 Block 拆成更小 Tile，子 Tile 可能全无效，应跳过而不是执行全 -inf Softmax。

### Online State 与计算表达

- m/l/acc 跨 Selected Block 保留；每轮依照 Online Softmax 公式更新并重标定。
- QK/PV 首选 tl.dot；Softmax 的 max/sum 仍是 reduction。
- D 是 Value 特征轴，所以 PV 后保留 D；Key 轴在 PV 中被归约掉。
- 语义状态是 [G] / [G] / [G,D]。物理 Dot Tile 可使用更大的 M 轴并对非真实 Head 行 padding；padding 行不能写回，也不能造成全 -inf 的 NaN 状态。

## S02 已确认的第一版候选

| 项目 | 候选 |
|---|---|
| CTA owner | (b,q,hkv) |
| 每轮工作 | 一个完整 Selected Block |
| Loop bound | valid_count |
| QK/PV | tl.dot |
| Online state | FP32 m/l/acc |
| GPU Fixture | B=1,N=34,Hq=4,Hkv=2,G=2,D=64,block_size=16,Ksel=2 |
| Dot Tile | BLOCK_M=16,BLOCK_N=16 |
| Warp | num_warps=4 |
| Q/K/V | FP16 |
| O/LSE | FP16 / FP32 |
| C03 metadata | block_ids/valid_count 均为 int64 |

上述 Tile、Warp 与精度路径是待编译和正确性验证的首版候选，不是性能结论。

### 固定支持集主 Fixture

每个 KV group 使用相同的 metadata pattern，Q/K/V 数据保持独立：

| q | block_ids | valid_count |
|---|---|---:|
| 0–15 | [0,-1] | 1 |
| 16–31 | [0,1] | 2 |
| 32 | [0,2] | 2 |
| 33 | [1,2] | 2 |

N=34、block_size=16，共 3 个数学 Block。该 Fixture 覆盖不同 Query support、local 强制入选、-1 padding、causal 与序列 tail。

纸面锚点 N=11,q=9,block_size=4,block_ids=[0,2,-1]：Block 0 展开 [0,1,2,3]；Block 2 展开 [8,9,10,11]；因果后有效 Token 为 [0,1,2,3,8,9]。

## S03 · 已验证的学习结果（2026-11-12）

- Learner 自己完成 CTA `(b,qtoken,hkv)`、GQA Head 映射、Selected Block Gather、QK/Score Mask、FP32 Online `m/l/acc`、PV 和 O/LSE Store；没有交由 Codex 重写核心算法。
- `n34`（G2）与 `n256`（G8、不同 Query/KV group 的 support）在 A4000/SM86 上两份 Oracle O/LSE mismatch 都是 0、Kernel O/LSE mismatch 都是 0，exit code 均为 0。源码、环境和完整日志见 `runs/p3_c04_sparse_main_learner/`，归档提交 `56a3fad`。
- 最重要的复习点不是再手写整个 Kernel，而是能脱离代码重建：固定 Query Token 时 M 轴是 Query Heads；Slot→Block→Token 的索引；Load Mask 的 0 与 Score Mask 的 `-inf`；空 Head 的 `m_safe/l_safe`；`alpha[:,None]` 的广播；O 与 LSE 的不同 Shape。
- **学习问题必须入 Git**：具体错误与成因、导师引入的混乱、R1–R8 闭卷题、复习间隔和评分口径均在 [S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md)，不能只留在对话里。

## S04 · 动态集成与数值验证（2026-11-13，11-18 复盘）

- 固定 Support 先隔离 Main，再将 C03 真实 GPU producer 接入；Masked Dense 与 Gathered Sparse 两份冻结 Oracle 路径不同，但共同依赖支持合同，不是绝对正确性证明。
- Case E B2/N34 动态 metadata，Case F full-support N34/K3 恢复 Dense causal mask；后者独立验证 Main，不能证明 Selection。原始 run 已推送并回读，exit0、O/LSE mismatch 0；E 最大绝对误差 4.878e-4 / 4.768e-7；F 4.563e-4 / 2.384e-7。原始证据见 [C04 Handoff](../../course_context/courses/phase3/C04/HANDOFF.md)。
- 相对误差在 reference 接近零时不稳定；atol+rtol*abs(ref) 与最大相对误差不可混同。FP16 P/O 与 FP32 state/LSE 路径不同，不能要求 bitwise equality。当前合同 2e-2 不是最优容差证明。
- 11-18 learner 重新澄清：静态的是 hq→hkv 归属，动态的是 (b,q,hkv)→block_ids；每个 token 有全部 Hq heads；同组同 token 共享 support，跨 token/组不保证。Learner 已自行复述此区分。

## S05 · 性能测量与物理执行（11-13 至 11-18）

- Event/Host/Graph 的边界；Graph 预记录提交，不等于 fusion；cache eviction attempt 不等于已证 cold；频率与执行顺序干扰曾使相同 Main 的轮间中位数从 1521 到 752us。最终 10s 同对象预热、独立进程、3×20 样本、每样本10次 graph replay，接受探索性 baseline，不宣称严格锁频/生产级。Joint 独立测量，不用三个分段 medians 求和代替。
- N8192/K8 锚点：L=260352 selected block iterations；Dense 有效274.911 GF、Main 有效8.028 GF、Main Tile17.062 GF、Index17.180 GF；Joint 名义 Dot 比例8.03x，实际 Dense5.464ms / Joint3.835ms=1.425x 加速。Main1.839ms；N8192/K32 Main6.610ms、Joint10.078ms 对 Dense5.480ms 慢。算术量比例不是性能上界；Selection/IO/reduction 等非 Dot 另计。六配置见原始成本账本。
- GPU 执行：CTA resident 不等于 instruction issued；SM86 48SM、4 scheduler/SM、4 warps/CTA、64 regs/thread、10752B dynamic shared；8CTA/SM、理论 occupancy66.67%/achieved65.94%，active7.91、eligible1.55、No Eligible42.32%。ILP/TLP 隐藏 latency；不同 pipeline peak 百分比不能相加或当时间份额。L1TEX/LSU约79%、DRAM19.83%、HMMA10.08% 指向调查片上路径而非直接宣称 DRAM bandwidth bound。
- Warp-level m16n8k16 MMA/ldmatrix fragment；blocked layout [4,1] vs MMA [1,4]，逻辑 Tensor 不等于线程数；当前 Score 16x16 的精确复制映射仍未完全恢复。num_stages=3 与 K/V 双缓冲不矛盾；shared 2K+2V+Q+512B scratch。RAW 等待读、WAR 保护旧消费者、WAW 保护写序。
- 真实计数合同：Inst→Request→Sector/Wavefront 分开；跨表 LDGSTS 不能重复相加，cache 命中计数不同阶段不可直接闭合。cp.async 16C+8L=2607104，LDSM 8*4*L=8331264、其中 Q 半数；BAR 4(9L+3C)=9765888。计数闭合不等于没有优化空间。
- SourceCounters 成功 run manual_sync_source_20261115T121700Z：All121074、Not-issued45621；Barrier28593/11656、MIO21963/15008、shortSB23158/10404。Max/Sum跨warp RAW约52.57% Barrier samples，scratch/buffer WAR约24.45%。MIO top5 LDS/LDSM/SHFL/STS/BAR 81.8% NI；LDSM→HMMA、SHFL→FMNMX、P/V→HMMA 点击实际 SASS PC 可恢复依赖。Actual/Ideal shared wavefront一致，削弱 excessive bank conflicts 假设。注意 predicated-off LDS、deferred barrier 后续PC、采样与 replay 的边界；不能将样本解释为 exact wall time。H1/H2 未经消融区分。参见 [性能调查](C04_S05_MAIN_PERFORMANCE_INVESTIGATION.md) 与 [Handoff](../../course_context/courses/phase3/C04/HANDOFF.md)。
- Learner 的实际调查价值：从 selected-block 数推导 cp.async 计数、发现固定差额、提出预取解释、读 PTX 核实；坚持区分 tooltip 口径而非扫指标；提出按 M 重排 Warp 计算和 KV-outer 的数据交换代价。导师曾过早归因/扩展范围，已将渐进收敛写入教学协议。

## S05 扩展推演 · 归档而不作为 Gate

- Q-outer完整输出 owner，K/V 重复；KV-outer reverse worklist 将 r 个同 K 的 Q group 拼 M=rG，潜在 M64/[4,1] 局部 row reduction；需要 Partial O/LSE workspace + combine。对不交叠 supports，LSE=logsumexp(LSE_i)，O=sum(exp(LSE_i-LSE)*O_i)；原始 m/l/acc 亦可合并。精度、空状态及精确 edge cover 是必要合同。
- CPU 快照 N8192/K8：260352 edges，其中 local32768；M64全 support 填充97.28%；紧凑 FP16 主 IO 1081→925.43 MiB，未计 LSE/metadata/cache/调度；FP32 partial 可逆转。二维 packing、Local+Combine fusion、因果位置归一化的路由诊断详见 [研究账本](../MSA_RESEARCH_CANDIDATES.md)；没有实现或 GPU 性能证据，不提前查看官方方案。
- 后续消费：C05 普通 Triton Tile/warp/layout/stages/资源与受控优化；C06 前后向接入；P5-C01 reverse metadata/task packing，P5-C02 backward ownership（2026-11-18 新编号，原 P4-C01/C02），后续研究回访上述候选。只按未来实际问题恢复，不将全部延期项当成前置。

## 当前证据边界与下次入口（2026-11-18）

七个技术复盘阶段已覆盖全部实际学习内容；S01–S05 原任务证据满足建议验收，2026-11-18 learner 明确认可验收结论并确认 Chapter Gate 收口。见 [Handoff / Gate review](../../course_context/courses/phase3/C04/HANDOFF.md)。无新增 GPU 实验、无 Kernel/Oracle 修改、尚未启动 C05；不要求先实现 KV-outer、Backward 或 proof of optimal bottleneck。延迟保持/陌生任务的独立迁移仍须后续实践检验。

## C04 个人能力与学习行为复盘（2026-11-18，learner 确认收口）

这是本章实际观察，不是人格定型、独立考试成绩或长期保持证明。细粒度错误仍以 [S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md) 为准；性能证据以 [调查记录](C04_S05_MAIN_PERFORMANCE_INVESTIGATION.md) 和原始 run 为准。

### 优先弥补的能力

| 优先级 / 问题 | 真实表现与当前边界 | 后续动作 / 消费节点 |
|---|---|---|
| P0 数学到 Tensor/代码映射不够自动化 | 曾把 Dense 的 M=token 迁移到固定 token 的 Main，混淆 d_model/head_dim、pid 解码、全局合法 Head 与本 CTA owner；slot/block/token、stride、广播、causal/tail 分别有错误。11-18 主动重新区分 static head mapping 和 dynamic support，说明必须以新 owner 恢复轴语义。R3 首答存在两处错误但 learner 说明看错题、自我确认后放行，非二次独立作答。 | C05/C06、P4-C03、P5-C02 等实际 ownership 变化时先用四行语义契约重建全局轴/固定轴/展开轴/有效性及写回（含合法 partial/reducer）；自然消费者处用受控变式无提示重建，不重复整章。 |
| P0 算法状态提取与 Triton 表达熟练度 | m/l/acc、alpha 符号、历史 max、空行安全及广播曾错；R4 无提示正确，S03 Kernel 已亲写并 GPU 验证。range/arange、dtype、命名、stride 笔误是不同层次问题。当前不能由一次实现证明可快速独立重写陌生 Kernel。 | C05 小步 learner-owned patch：先约束 shape/状态，再给最小 API，先编译/窄测试；P5-C02 在 backward 中用同一方法。 |
| P1 Profiler/IR 独立读证据尚不熟练 | 能读本案中真实 PTX/SASS 并做指令计数推理；仍需导师引导定位文件、列定义、物理布局和部分指令。曾卡在 Request/Sector/Wavefront/Other、L1 hit/miss 合同、不同 Stall 口径。不能据本案熟悉度推定陌生 Kernel 独立诊断能力。 | C05 由 learner 先选一个问题、原始指标和预期观察；再查文档/源码核对，练习从新配置的 TTGIR/PTX 自主定位。关键是层级、单位和分母，不背所有计数器及历史数字。 |
| P1 优化闭环尚未形成 | 已提出 Q fragment hoist、M 轴 Warp 分工、KV-outer、2D packing 与 Local fusion；现有证据仅为机制归因/静态成本，不是优化后的测量。 | C05 只推进一个受控小 patch，先预测指标与资源反作用、保持语义、测前后并记录反证；不要求优化一定加速。 |
| P1 渐进收敛与提取 | S05 扩展为片上机制、编译器与架构研究，多天才收束；learner 明确要求避免每个分支当场解完、保留后续节点，同时要求完整复盘已学内容。实际专注小时未统计。 | 按已确认 coaching protocol 管理范围；每阶段形成机制/证据/未证边界；非阻塞项记录到未来消费者。短期复盘不是跨周保持证据。 |

### 应继续强化的行为（有真实案例）

- 先追问“对象/单位/统计集合是什么”，不接受术语或 profiler 红色提示充当解释；曾要求核对 L1/TEX tooltip 和 Other residual，发现不能把全部 Other 归于 LDSM。
- 先有独立预期，再看观测；以 L=260352 推导 cp.async 数量，发现每 CTA 固定多16 Warp 指令并提出流水线预取解释，随后用 PTX 闭合。这是本案 learner-led 调查中最有迁移价值的实例。
- 发现证据不支持原假设时修订调查方向；DRAM 未饱和不等于无访存问题；无 excessive wavefront 不等于无服务等待；MIO/Short SB/Barrier 可共存但不能从聚合采样推导唯一因果份额。
- 对测试范围主动质疑：Full Support 恢复 Dense 不能证明 Selection 正确；要求分开测 Index/Selection/Main/Joint；反对把分段 medians 或不稳的热状态当作端到端结论。
- 习惯从结构与所有权寻找改进：按 M 轴重排任务、反转 routing、主动计算 partial state IO 及 causal exposure 对热点的影响。研究想法应保留 exact cover、数值、backward、调度和新颖性约束，不把 CPU packing 当 GPU speedup。
- 优先一段完整因果链，允许 learner 自主打断；不接受过碎、无输入的题目或直接替代 learner 判断的摘要。原始证据优先，但不是让 learner 无指导盲读陌生 IR。
- 希望先独立推演设计再对照官方代码；此前导师提前披露部分实现，属教学边界问题，不计入 learner 缺陷。后续官方对照需明确授权。

### Coach 与 learner 的责任边界

导师曾在题目/变量命名未锁定、Mask 解释未对齐真实代码、过早给完整答案或结论、泛化指标口径以及默认向深层研究扩展时引入额外摩擦。不得将这些全部归因于 learner 基础薄弱。后续保持统一命名与明确题面，先给调查对象/可读位置/判断口径而非答案，范围控制由 coach 主动负责。已确认原则见 [COACHING_PROTOCOL](../COACHING_PROTOCOL.md)。

本章评价：具备在指导下完成真实 Sparse Forward 开发、证据驱动调查与架构成本推演的能力；尚未证明无辅助陌生 Kernel 诊断、可重复的优化闭环、长期冷启动保持、生产级执行或完整训练系统能力。上述差距不构成原 C04 Gate blocker。
