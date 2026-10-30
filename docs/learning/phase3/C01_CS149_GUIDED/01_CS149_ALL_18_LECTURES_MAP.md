# Stanford CS149 Fall 2025 · L1–L18 覆盖与阶段归属

> 讲次主题按 v2.1 已确认课程包整理。归属表示未来学习路线，不表示已经完成。官方入口：https://gfxcourses.stanford.edu/cs149/fall25/lecture/ 。

| 讲次 | 主题与关键问题 | 本课程归属 |
|---|---|---|
| L01 | Why Parallelism? Why Efficiency?；并行的加速与资源效率 | P3-C01 S01 |
| L02 | Modern Multi-Core Processor I；多核、SIMD、硬件线程 | P3-C01 S02 |
| L03 | Modern Multi-Core Architecture II + ISPC；延迟、带宽、执行抽象 | P3-C01 S02–S03 |
| L04 | Parallelizing Code；合法并行化、任务 DAG、依赖 | P3-C01 S04 |
| L05 | Work Distribution and Scheduling；粒度、负载均衡、调度开销 | P3-C01 S05 |
| L06 | Locality and Communication；数据搬运、复用、流水与争用 | P3-C01 S06 |
| L07 | GPU Architecture/CUDA；Grid/Block/Warp/SM、SIMT | P3-C01 S07 |
| L08 | Data-Parallel Thinking；Reduce、Scan、Compaction、groupByKey | P3-C01 S08 |
| L09 | Efficiently Evaluating DNNs on GPUs；Transformer/ConvNet、融合 | P3-C01 S09，C02/C06 实践 |
| L10 | Hardware Specialization；专用加速器和能效 | P4/P5 |
| L11 | Programming Systems for Specialized Hardware；编程系统与布局映射 | P4 |
| L12 | Mapping AI Applications to the Datacenter Computer；数据中心执行 | P5 |
| L13 | Domain-Specific Programming Systems；DSL、自动优化 | P3-C02 引入，P4 深入 |
| L14 | Cache Coherence；缓存一致性、false sharing | P4 runtime/CPU-GPU |
| L15 | Synchronization and Memory Consistency；同步、内存顺序 | P4 runtime |
| L16 | Fine-Grained Locking and Lock-Free Programming；原子、无锁结构 | P4 runtime |
| L17 | Transactional Memory I；事务式并发 | P4 延伸 |
| L18 | Transactional Memory II；事务与高级并发机制 | P4 延伸 |

L10–L18 不作为 P3-C01 的硬 Gate；P4 按实际 task graph、persistent runtime 和 queue 的 correctness 需求复访。
