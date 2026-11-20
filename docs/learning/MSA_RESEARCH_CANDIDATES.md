# MSA · 研究候选与验证账本

2026-11-17 建立。状态：RESEARCH_BACKLOG / NOT_IMPLEMENTED。独立于课程 Gate，保留 learner 在完成自己的设计之后再对照 MiniMax 官方代码的要求。不自动启动优化、GPU 实验或新章节；不修改冻结 Oracle 与 learner-owned Kernel，不宣称原创性。

## 1. 恢复 2026-07-20 至 07-25 的候选

来源：早期 MSA 论文精读对话（2026-07-20 08:21 UTC 的七项台账、07-23/25 后续讨论）和 07-28 Zotero 阅读登记的历史检索；本表为恢复摘要，不是原文逐字转录。此前决定先完成 A4000 复现、IO/FLOPs 推导与 profiling，再判断创新。

| ID | 方向 | 目标 |
|---|---|---|
| R01 | Hierarchical / compressed Index | 减少全上下文 Index 扫描 |
| R02 | Cluster-local / hierarchical Combine | 尽可能避免 Partial State 全局物化 |
| R03 | Selected-support KL 盲区 | 研究未选中重要支持的训练信号 |
| R04 | Communication-aware distributed routing | 降低跨设备数据与状态通信；真实跨 rank 路由需求下研究 remote-selected-block 请求、全局 LM/KL 有效分母与 routing metrics，非通用分布式必修的替代 |
| R05 | Hot/cold hybrid kernel | 不同稀疏结构采用不同计算模式 |
| R06 | Adaptive k / block size | 稀疏度、选择粒度、物理效率权衡 |
| R07 | Partial-ready asynchronous Combine | 降低状态准备与合并之间的等待 |

其余曾记录的验证债务：persistent CTA、backward chunking、GPU crossover、detach 范围。不能把已有 baseline 机制或复现能力称为研究贡献。

## 2. 2026-11-17 独立推演：R02/R05 的具体候选

- R02a **Fixed-shape 2D task packing / multi-block online combine**：以同一 batch/KV head 下的 (K_i,K_j) 为分桶 Key，把同时选择二者的 Query 按固定 r 个打包；每条原始有效 edge 只允许归属一个任务，重复 K 不可重复计入。完整矩形之外回退单 K 分桶。两个块可用同一 N16 Tile 连续处理并保持 online state，或拼 N32；二者独立核算。每 task 每个 Query 只写一次 O_partial + LSE。
- R02b **Deterministic Local + final Combine fusion**：强制 Local 由 Query 位置直接求得（当前等长 self-attention 合同 q//B_k）；非 Local 路由进入单 K/双 K 任务，最终 Query-owned CTA 直接计算 Local 状态，与 Global partial 在片上合并，写最终 O/LSE。不存储 Local partial。必须处理 causal offset、tail、空 global support、零质量与精度。可讨论 local 三角形 full/partial/skip，但其 QK 与 PV 成本不能混算。
- R05a **Structure-aware heterogeneous worklist**：Local / full pair / residual single。Hot/cold 只在实测分布及完整成本模型支持时纳入。固定 shape 物理执行，动态 task count，不做昂贵任意矩形优化作为默认路径。
- R02a 与 R02b 可独立验证，不要求同时实现；先获得合理 KV-outer baseline。R02b 更适合作为首个小改进候选；R02a 是需认真核算的一条调度研究线。顺序为建议而非课程承诺。

## 3. 原始路由证据及复算

- 捕获：[manual_sync_source_20261115T121700Z/metadata/metadata_snapshot.pt](../../runs/p3_c04_s05_performance/b2_evidence/manual_sync_source_20261115T121700Z/metadata/metadata_snapshot.pt)，commit b92121a021a147ef526c9d65c482a13cc6213802。
- 2026-11-17 用户上传快照的 SHA256：b52484b777724455195e03c8fa59521cf7cacc78c92c48f6942313e8aeaa99d5。CPU torch.load(weights_only=True)。shape [1,8192,4,8] / [1,8192,4]；G=8,D=64,B_k=16,Ksel=8。随机 benchmark routing，而非 trained model routing。
- E=260352；Local=32768；Global E_g=227584；Global 非空桶 2020。去掉 Local 后，按 (hkv, min(K1,K2), max(K1,K2)) 枚举，225370 个非空 Pair，680960 条 pair-query 记录，15915 个 Pair 至少有 8 个 Q。
- M64 (r=8) 全支持单 K 分桶 33454 CTA、M 行填充 97.2798%；去掉 Local 后 29358 CTA、96.9003%。M32 Global 单 K 57663 CTA、98.6699%。
- deterministic CPU 复算方法：遍历 hkv、q 升序，取 valid_count prefix，删 q//16，排序 K；direct 相邻两两配对；popular 按全局 pair count 降序、pair ID 升序在每个 Q 内贪心配对；global 按初始 pair count 降序、(hkv,k1,k2) 升序，逐 pair 过滤已覆盖 edge，按 q 升序取满 r 的整数倍；未覆盖边回退 M64 单 K。不是 GPU 调度实现，也不是最优解。

| 配对 | r | 双 K task | 少写的 Query-group partial 数 | residual M64 task | 比纯 Global M64 多的 KV block loads | 逻辑净 IO 节省 MiB |
|---|---:|---:|---:|---:|---:|---:|
| direct | 8 | 1904 | 15232 | 25550 | 0 | 44.625 |
| popular | 8 | 2778 | 22224 | 23802 | 0 | 65.1094 |
| global greedy | 8 | 4202 | 33616 | 20954 | 0 | 98.4844 |
| direct | 4 | 7829 | 31316 | 21528 | 7828 | 61.1680 |
| popular | 4 | 10279 | 41116 | 19070 | 10270 | 80.3398 |
| global greedy | 4 | 14635 | 58540 | 14711 | 14623 | 114.3828 |

这里的逻辑 IO 指紧凑有效数据 Q/partial FP16，单份 Q/partial 各 1024 B；一次被合并的 Query-group partial 节省 Q 读 + partial 写/读共 3072 B；每次 KV tile load=4096 B；减去额外 KV loads。未计 LSE、worklist、真实 DRAM/L2 traffic、访存事务、pad 实际读写、output、数值精度、调度和 compute overhead。r=8 组的名义 dot 算量与纯 Global M64 完全相同；r=4 组略少（残余 padding 差异），不能推断实际 MMA 指令数。局部融合可省 Local workspace 32 MiB FP16 O + 1 MiB FP32 LSE，逻辑读写 66 MiB；须扣除独立 Local Q/K/V/额外计算与 cache 代价，不能直接等同净收益。

## 4. 未完成的精算（必须先做，再选实现）

1. **语义/ownership**：edge exact cover、原 support/causal mask/Tail/GQA、LSE 稳定合并、-inf neutral、partial dtype 的误差；slot/inverse mapping 不重复、不遗漏。保持相同 support，禁止用改变路由集合冒充优化。
2. **完整 IO ledger**：Q/K/V、O/LSE、metadata、atomic/histogram/prefix sum/scatter/owner flags、scratch、partial precision、combine、actual padded slots；区分 requested bytes、cache transactions、DRAM bytes、workspace peak。Local fusion 计入原本共享 K/V 的损失。
3. **执行 ledger**：每任务 QK/PV 的实际 MMA/ldmatrix、Q 复用、Warp layout/reduction、BAR、m/l/acc lifetime、寄存器、共享内存、occupancy、CTA/grid，尾部和冷热负载；r=4 vs r=8 与 N16 双轮 vs N32 的资源与吞吐。
4. **调度算法**：固定配对、频率配对、离线 greedy 上界参考（非理论最优）；复杂度 O(E_g*k) 的候选枚举与 O(E_g) 单 K 基准，热点 atomics、扫描、分配与 launch；禁止将 CPU greedy runtime 解释成 GPU runtime。用可并行确定性 edge ownership，不引入跨 CTA 死锁。
5. **总账/对照**：对同一冻结 metadata 和同一 dtype O/LSE oracle 验证；逐步对照原 Q-outer → plain KV-outer → Local fusion 或 pairs（独立消融）→ 可选组合。计时含 worklist + forward + combine；另列 Index/Selection 与 Joint，对 dense baseline；Graph/缓存/预热口径一致。用已有 6-case 与更多 block/G/Ksel 扫描仅在后续授权后决定。
6. **泛化和新颖性**：训练后模型的路由、causal-exposure 校正、不同序列/层/head/训练状态/seed，才能评估稠密矩形稳定性。先独立冻结自己的设计和假设，经 learner 同意后再读原项目实现、对照公开相关工作。不预判创新或加速成功。

## 5. 阶段定位

历史记录：C04 S05 按原 TASK 收口，2026-11-18 Gate PASS；本账本不构成 C04 的再验收前置。C05 及后续按 [新版总纲](AI_INFRA_CURRICULUM.md) 与 learner 确认选择真实可检验的候选，不要求正向收益，也不自动升级任意候选为必修。最低研究成果是可复现正确、端到端计入额外成本的对照与机制解释（负结果也诚实归档）；不以达到官方性能或大型重构为条件。

### 2026-11-20 · 历史独立候选与论文 provenance

- **Dense→MSA continual pretraining (CPT)**：2026-07-26 V1.5 的旧 P2-C07 独立研究候选；旧 Main 权重复用、新 Index 初始化、checkpoint schema、转换前后同 anchor/公平训练对照与完整成本。是否实施由实际研究消费者决定，不是现在 C07 多层回访，也不替代正式模型回访 R（四层传播与公平 FULL/SPARSE/no-warmup）。原件路径见 [历史归档索引](../archive/chatgpt-project/2026-07-26/README.md)。
- **K23 历史 Index value-head**：R4 直读的 MSA paper v2（`2606.13392v2`，归档 `01_ALWAYS_ACTIVE.zip!/01_ALWAYS_ACTIVE/MSA_PAPER_2606.13392v2.pdf`，SHA-256 `595d4411649dc9cd6b4eac16585cfe57bd456f6d4b1cd8e02cd33e96ef7c2fe5`），Appendix B.2 pp.23–24 Eq.17–19/Fig.7（step-zero pilot：LM-only additive Oidx、KL-only、LM+KL），C.3 pp.29–30 Table 6（warmup 后 with/no-value 消融，结果混合；不构成系统性退化证据）。实验条件及梯度监督不同，不能互推；最终效率考虑移除 value head，不要求复建旧实现。作为 P5-C03 / R 的历史来源，不能代替当前模型实证或最新官方实现核对。

## 6. 2026-11-18 · R05b Causal-exposure-normalized routing diagnostics（learner 提议）

状态：CPU DESCRIPTIVE PILOT / RESEARCH BACKLOG，非训练正则化，不修改选块；不进入 C04 Gate。消费节点：P5-C01 reverse metadata/workload characterization 后，或完整前后向完成后的真实模型 routing 研究复访。先固定 scope 再决定是否实验。

- 去除 forced local；对 Query 所属数学块 j，历史候选 j 个、预算 min(7,j)。均匀无放回零假设下每候选概率 p_j=min(7,j)/j；每 head 的第 b 块期望 mu_b=16*sum_{j=b+1..511} p_j。实际 c_b/mu_b 观察相对热度，mu=0 不定义，低期望桶不作异常排序；保留绝对负载 c_b 供系统调度。不是独立 Bernoulli 显著性检验。
- 2026-11-18 只读 CPU 原快照复算（SHA256 与 §3 一致）：四 head 的 nonlocal 总数 227584 等于期望。位置四等分实际 135570/56985/27520/7509；期望 135215.9/57287.8/27282.8/7797.4，比例 1.0026/0.9947/1.0087/0.9630。
- 聚合四 head，期望≥100 的示例：block164 1084/508.2=2.133；378 284/134.9=2.105；254 635/312.7=2.031；55 2004/995.0=2.014；9 2716/1785.5=1.521；324 64/203.9=0.314；253 117/314.5=0.372；45 438/1084.0=0.404。每 head 分别计算 c/mu，筛单 head mu≥25 的 blocks，六组跨 head Pearson r=0.8865–0.9069。以上是描述统计，筛选阈值为 coach 本次诊断选择，不是正式检验标准。
- 输入生成核对：runs/p3_c04_s05_performance/benchmark_stage_a.py make_state，随机 q_idx [B,N,Hkv,Didx] 与共享 k_idx [B,N,1,Didx]。共享 Kidx 几何/范数、BlockMax 极值和有限样本可解释跨 head 共同热点；目前未验证根因，不能归为模型语义、不能直接推出 Main K/V 数据物理共享。不同 Query/head 的选择相关，不能简单以独立二项分布给 p-value。
- 后续候选：同一因果条件与预算的随机路由对照（多 seed、保留共享 Kidx 结构的对照）；距离条件残差、pair 超额共现，区分边际热度与额外关联；在真实训练后模型按 layer/head/sample 检查稳定性及与 Main attention mass 的关系。若能预测结构，再评估 packing、hot/cold scheduling、cache 效益。若需改变训练目标另立研究假设，不把统计归一化直接用于路由或训练。

### 2026-11-18 · R05b follow-up: per-KV-group structure and forward task implications

Learner explicitly requested per-group rather than pooled analysis; no Gate/state change. Same SHA256 snapshot in §3. Nonlocal binary support S[h,q,b], each h 56896 edges. Single-head expected count mu from previous causal null, mask mu>=25 (409 blocks). No GPU runs / kernel changes / official code reads.

| h | R min / median / p95 / max | R CV | Early→late R corr | Head-specific early→late corr |
|---|---|---:|---:|---:|
|0|.294/.959/1.592/2.204|.334|.904|.022|
|1|.255/.938/1.656/2.078|.343|.891|.000|
|2|.260/.968/1.602/2.283|.344|.896|.030|
|3|.373/.954/1.670/2.125|.341|.870|-.023|

Time stability: restrict K blocks 0..127 (all historical throughout both intervals); train q=[2048,4096), test q=[4096,8192). Within interval expected count identical across these K; divide count by sum of p_j. Per h select top32/bottom32 from train only. Fraction of test edges among K0..127 belonging to train top32: .3706/.3620/.3647/.3664; bottom32 .1539/.1581/.1591/.1524; test top32 overlap 25/23/25/22. Uniform reference .25. Subtract other three groups' mean R within each interval to obtain head-specific residual (diagnostic only, not pooling for scheduling); residual train/test Pearson above nearly zero. Shared Kidx and random Qidx likely major common component; cannot prove cause or generalize trained model. Neighboring KV block R autocorrelation lag1 -.029/.003/-.024/-.006; no clear contiguous heat clustering.

Locality: exclude q<128 and local edge. Consecutive q overlap mean .4342/.4362/.4316/.4292, uniform exposure baseline .4097. Within same 16-token query block consecutive overlap .4343/.4356/.4341/.4324 vs all distinct unordered pairs exact mean .4294/.4318/.4306/.4303 (computed sum c_b(c_b-1)/(16*15) over blocks). Contiguous groups of 8 q: all-8 shared nonlocal K mean .00893/.00794/.01190/.01190, unions 47.17/47.21/47.27/47.19 vs 56 edges. Distance-bin observed/expected (1,2–3,4–7,8–15,16–31,32–63,64–127,128–255,256–511) near 1: H0 .985/.990/1.010/1.009/1.005/1.009/.996/.998/.993; H1 1.065/.993/.994/1.016/.990/.984/.996/1.007/1.007; H2 1.014/.996/1.020/.980/1.000/1.003/.983/1.006/1.014; H3 .940/.993/1.010/.986/1.002/1.013/.992/.998/1.007. Thus no strong additional sequential locality in this random fixture.

Pair r8 greedy exact edge-cover control: observed savings 8336/8384/8400/8496 query-group partials per h. Uniform causal random 3 seeds 20261118..20 +100*h: H0 7280/7408/7376; H1 7336/7344/7296; H2 7208/7520/7256; H3 7256/7272/7280. Degree-preserving control within each 16-token query block j>=8: random valid double-edge switches, 16*7*25 attempts per block, same seeds; preserves each q budget and each k load within block exactly, not asserted uniform mixing. Savings H0 7840/7904/8000, H1 7928/7960/8016, H2 8080/8056/7920, H3 7896/8008/7856. Observed ~14.65–14.93% vs uniform ~12.78–12.93%, degree-preserved ~13.91–14.09%; incremental beyond matched marginal ~0.67–1.01 percentage points. Three control repeats descriptive, no formal significance. Sorting each q's seven nonlocal supports by absolute K count before adjacent pairing improves direct r8 savings from 3720/3896/3736/3880 to 3872/4112/3904/3992; by normalized heat gives 3368/3496/3312/3264. R useful for diagnosis, absolute c useful scheduling.

Promising bounded alternative R05a: reverse bucket independent per (h,k), full r16 groups (M128 or two M64 chunks reusing K/V), residual r8 (M64). r8 baseline tasks per h 7346/7343/7332/7337; mixed 4021/4020/4018/4001, full r16 tasks 3325/3323/3314/3336. Padded query-group slots unchanged exactly (58768/58744/58656/58696), partial counts unchanged; logical K/V tile loads reduce by ~45.2–45.5%, 51.95 MiB total across four independently counted heads; not measured HBM/latency. No need to use normalized R at runtime once exact c known. Full r32 + r8 remainder likewise 2711/2732/2700/2675 tasks but larger resource/parallelism uncertainty. Prefer simple full-tier tasks + tail before expensive pair search only as later candidate; no implementation promise. Keep distinct main K/V per h even when hot indices coincide. Need GPU resource, fragment reuse, task balance, and end-to-end validation later.
