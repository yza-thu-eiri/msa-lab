# MSA · 研究候选与验证账本

2026-11-17 建立。状态：RESEARCH_BACKLOG / NOT_IMPLEMENTED。独立于课程 Gate，保留 learner 在完成自己的设计之后再对照 MiniMax 官方代码的要求。不自动启动优化、GPU 实验或新章节；不修改冻结 Oracle 与 learner-owned Kernel，不宣称原创性。

## 1. 恢复 2026-07-20 至 07-25 的候选

来源：早期 MSA 论文精读对话（2026-07-20 08:21 UTC 的七项台账、07-23/25 后续讨论）和 07-28 Zotero 阅读登记的历史检索；本表为恢复摘要，不是原文逐字转录。此前决定先完成 A4000 复现、IO/FLOPs 推导与 profiling，再判断创新。

| ID | 方向 | 目标 |
|---|---|---|
| R01 | Hierarchical / compressed Index | 减少全上下文 Index 扫描 |
| R02 | Cluster-local / hierarchical Combine | 尽可能避免 Partial State 全局物化 |
| R03 | Selected-support KL 盲区 | 研究未选中重要支持的训练信号 |
| R04 | Communication-aware distributed routing | 降低跨设备数据与状态通信 |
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

P3-C04 S05 当前仍按原 TASK/Stage C/Gate 收口；本研究账本不是 C04 前置。C05 及后续在 learner 确认时选择一个带来可测量小改进的方向。最低研究成果是可复现正确、端到端计入额外成本的对照与机制解释（负结果也诚实归档）；不以达到官方性能或大型重构为条件。
