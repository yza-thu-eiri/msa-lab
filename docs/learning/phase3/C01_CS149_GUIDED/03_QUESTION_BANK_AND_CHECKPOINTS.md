# P3-C01｜独立思考题与阶段判断（可直接用于网页端互动）

**规则**：先说自己采用的机器/程序模型、已知量、结果，再判断什么事实可能推翻结论。不在提问后自动附参考答案；教师应在 learner 回答后给推演或纠错。标有 [设定] 的数字是教学假设，非 A6000 测试结果。

## Gate A：处理器、并行性与调度（S01–S05）

**A01 — Amdahl 与可改善的串行部分 [S01]**
T1=120ms，90ms 可完全均匀平行化、30ms 不可；P=6，额外启动/通信 12ms。求理论理想/现实 speedup、效率；如果 P→∞ 会怎样？12ms 是每次固定还是随 P 变化，结论有什么不同？

**A02 — Work/Span [S01/S04]**
独立 A/B/C 各耗 4，全部完成后 D 耗 5，再执行 E 耗 2；画 DAG，计算 W、D，给 P=2,3,10 的理想下界。为何较高 P 不一定按 W/P 缩小？

**A03 — 指令/线程 [S02/S03]**
两个程序：I. 每个 i 独立 `out[i]=x[i]^2+1`；II. `x=x*x+1` 循环。问 SIMD、多核、超标量及硬件多线程各对哪些步骤有帮助；哪些无法通过增加 SIMD lanes 消去？

**A04 — Latency/throughput [S03]**
[设定] 每个内存请求返回 128B，延迟 200ns，通道可持续 64GB/s。若所有请求彼此独立，要支撑带宽大约需要多少 outstanding requests？若每个请求地址由上个请求返回结果决定又怎样？注意不要把请求数误当 warps 数。

**A05 — 合法并行重排 [S04]**
比较 Jacobi 式双缓冲 stencil 与就地 Gauss–Seidel。画一行三个点的更新依赖；red-black scheduling 是否保持和逐行顺序逐位相同的迭代状态？何种语义条件下可接受它？

**A06 — 静态/动态分配 [S05]**
两 worker，四独立任务成本 `[9,7,3,1]`。比较分配 `[9,7]|[3,1]`、`[9,1]|[7,3]`，分析最小 makespan。若动态调度每次多 2ms 开销，结论如何改变？

**A07 — MSA 程序依赖 [S04/S05]**
一个 query 的 Index 四个 tiles，之后 canonical selection，再 Main。说明 tiles 之间的独立性、selection 何时可执行、不同 query 之间能否流水、怎样保证某个 top-k block 不会被更晚到达 score 推翻。

## Gate B：数据局部性、GPU 与并行原语（S06–S08）

**B01 — 访存账 [S06]**
连续 2 个 elementwise kernel，各读 1 个 FP32 元素、写 1 个 FP32 元素，中间结果全局存储。假定无重用且确实写回全局，估算每元素字节；融合后的逻辑最小字节；为何实际 HBM traffic 不一定严格为该数字？

**B02 — Roofline 假设 [S06]**
[设定] 峰值 10TFLOP/s，持续 HBM 带宽 0.5TB/s。一个算子 AI=5 FLOP/byte 与 AI=40 FLOP/byte 时，roofline 上界分别多大？为何理论达到 compute roof 不表示实现一定 compute-bound？

**B03 — CTA/warp/SM 映射 [S07]**
有 256 blocks，每 block 256 threads，每 warp32：逻辑上多少 warps？可否由此推知所有 warp 同时活跃？还需哪些硬件约束？

**B04 — 访存合并 [S07]**
一个 warp 32 lanes 读 contiguous FP32 与 stride32 FP32，均读取 128B 有效数据；对 global memory transactions 预测哪个更可能低效？为何不能仅凭 128B 的有效请求字节直接估算 DRAM 字节？

**B05 — Prefix scan [S08]**
`valid_count=[0,3,1,2]`。手算 exclusive scan、总输出槽数，写出每个 query 的 output interval；若用一个 global atomic counter 分配空间，结果与数据稳定顺序/确定性有何差别？

**B06 — GroupByKey 到反向表 [S08]**
有 edges `(q0→k1),(q0→k3),(q1→k1),(q2→k2),(q2→k1)`。按 K block 作为 key 建 reverse adjacency，手工列 count、exclusive offsets、最终 consumer 查询数组。先说明是否要求稳定排序。

## Gate C：MSA 和真实运行时间（S09）

**C01 — 分层账本**
一个 toy run：[设定] dense GPU 计算 10ms；sparse `Index=4ms, selection=2ms, Main=3ms, extra launch/sync=3ms`，总时间多少？下一步若只将 Main 加速 3×，是否已经超过 dense？应该优先调查哪个环节？

**C02 — 可证伪解释**
P1-C05 某 tiny shape 显示参考 gathered 很慢和 CUDA kernels 数多。至少提出三条**互斥程度足够高**的候选瓶颈（host 发射、GPU memory transactions、资源/低并行度），为每一条给出能支持和反驳它的 trace/benchmark 证据。历史少样本时哪些不能断言？

**C03 — 准备进入 Triton**
给定 `block_ids[B,N,Hkv,k]`，只考虑 fixed-support Sparse Main：谁拥有一个输出 row 的 O/LSE？为什么先实现 per-head 而非立即做全 group-fused？mask/padding 的最少语义回归项是什么？

## 协同记录（不单纯打勾）

每题记录 `(假设 → 独立回答 → 纠错后的模型 → 可复用的工程判断)`。答错并不阻塞；若没有建立可推导的解释才继续下一题，课程会失去意义。