# P3-C04 S05 · N4096 Stage A Performance Review（2026-11-13）

> 审查证据：`runs/p3_c04_s05_performance/N4096_STAGE_A_EVIDENCE.md` 与 `stage_a_20261113_194206_n4096_stage_a_jLsqbi/results/{raw_samples.csv,summary.csv,manifest.json,correctness.json,triton_cross_checks.json}`，**直接重算 raw_samples.csv 2160 条**。执行源码 commit `c72ae33ed68c81dd351694f422aa403fdf27609b`；归档 commit `3ca58344c649931fe2b94b58a9f8e71a99ba8fb7`。Review 不代表已经开展第二次 GPU 运行、NCU 或 Stage B。

## 1. 已确证通过的边界

- `exit_code=0`，`stage_a_status=PASS`，2160 条原始样本，18 MeasureUnit × 3 Round × 20 Samples × GPU Event/Host Wall。
- Index/Selection/Route Main：Selection mismatch 0，Midx/O/LSE NaN 0；N4096 对 9 个 (q,hq) 代表性 O/LSE 做独立 selected-row 检查；N1024 另有完整 Frozen Gathered Sparse 和 Dense Flash GQA correctness；**N4096 Dense Full Reference 有意未做**。
- CUDA Graph 捕获、nodes、sentinel 记录通过：Joint 1-call=3 nodes；Dense/Main 1-call=1 node、10-call=10 nodes；Dense 10-call 两个地址复用，Main 10-call 一个地址重复覆盖。不是输出多样性或全量 Graph 数值正确性的证明。
- Geometry：A4000/SM86；B1/N4096/Hq32/Hkv4/G8/D64/Didx32，block16、Ksel8；实际有效支持集占 causal dense denominator 5.7969%。Flash GQA only；没有 implicit Math fallback。
- 同机第二次 N1024 preflight PASS；首次 N1024 `exit=139` 的原生进程崩溃仍无根因，不可标记为已修复。
- N4096 环境 before/after 记录 19:42:50–19:43:19，约 29 s（环境采集粒度的实际窗口，非精确纯计算耗时），此前 3–10 分钟仅为未经实测的保守估计。

## 2. 原始样本汇总与比较口径

下表均为 **GPU Event、Normal、Hot** 中位数（单位 µs）；不同对象按组测试，不是同一时间瞬间匹配，跨组的时钟/缓存差异需谨慎。

| Object | All 3 rounds pooled | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|
| Sparse Main | 887.744 | 1520.640 | 887.744 | 751.616 |
| Dense Flash SDPA | 1345.536 | 1324.528 | 1357.200 | 1346.560 |
| Full Joint | 1301.504 | 1279.380 | 1301.504 | 1299.808 |
| Index | 352.256 | 352.256 | 332.800 | 361.472 |
| Selection | 189.440 | 181.248 | 188.256 | 198.656 |

- Pooled Dense / Main = **1.516x**，但 Main 轮间 1521 → 888 → 752 µs，**不具稳态结论资格**；Round 1 Main 在启动时钟较低条件下比 Dense 更慢，后两轮相反。
- Pooled Dense / Joint = **1.0338x**，优势约 **44.032 µs、3.27%**。三轮各自 Dense/Joint 中位比值约 1.035 / 1.043 / 1.036，方向一致但收益很薄；只是一轮进程的三组数据，不能据此宣布真实端到端加速。
- Index 和 Selection 单独 median = 352/189 µs；不能把这两者与 Main 单独中位数相加来替代真实连续 Joint 时延，因为同 Stream 数据局部性、频率与采样顺序不同。
- Sparse 与 Dense Support 不同，Sparse Main 写 O 和 LSE，Dense public API 仅 O 且含自身输出分配；这些性能口径差异须随图显示。

## 3. 明确的稳态风险：P-state / 时钟

从 raw_samples.csv 逐条保存的各 round 开始 GPU 状态：
- Round 1：SM 960 MHz / Memory 810 MHz / **P5**；首个 Main Hot Normal 样本 `1524.736 µs`，该 Unit 20 条中位 `1520.640 µs`。
- Round 2：SM 1725 MHz / Memory 6500 MHz / **P2**；Main Hot Normal median `887.744 µs`。
- Round 3：SM 1695 MHz / Memory 6500 MHz / **P2**；Main Hot Normal median `751.616 µs`。

因此 Stage A **功能有效但性能样本混有显著 GPU 启动升频状态**。Round 2→3 仍在变化，不能仅靠两个 Round 的 P2 快照解释完整 Main 延迟漂移。禁止按 pooled Main 的 1.52x 声称稳态加速比。也不要事后删除 Round 1 原始样本；最多另给敏感性分析。

## 4. Hot/Eviction/Graph 目前能支持什么

- Sparse Main Normal Hot pooled median `887.744 µs`，`eviction_attempt` 为 `836.608 µs`，Rotating `872.448 µs`；Eviction 并没有稳定使 Main 更慢。Dense Hot `1345.536 µs` vs Eviction `1344.512 µs`。**不能从这些数字推出“L2 不影响性能”或“Cold 比 Hot 更快”**，需要先隔离频率/次序效应，并保留 `eviction_attempt` 标签（设备 L2=4 MiB，驱逐读缓冲 16 MiB）。
- Single Graph Hot Main `874.496 µs`、Dense `1338.880 µs`、Joint `1309.696 µs`，与 Normal 近似同量级；10-call Batched Graph Main `852.378 µs/call`、Dense `1361.146 µs/call`，仅为摊销，不是单次请求时延。
- Triton do_bench(clear-cache) Main `788.48 µs` / Dense `1293.31 µs`；Triton CUDA Graph Hot Main `876.19 µs` / Dense `1390.66 µs`。不同测量/缓存/运行时序，不能直接作为控制实验归因。
- 正式采样只记录每轮开始 GPU 状态，不记录每个 unit 的时钟；此处无需立即扩大为繁琐监测系统。

## 5. 下一步最小 Patch 与停止条件

**不是直接解锁 Stage B。** 为获得可解释的 N4096 性能数据，仅需在 `benchmark_stage_a.py` 正式 `collect_samples` 的首轮计时前，使用既有 CUDA 计算建立 **一次全局持续 ~2–3 秒的 GPU steady-state warmup**（不计时、不改输入语义；不改 C03/C04 Kernel、P2 Frozen Reference），再保留现有每 unit 分组 warmup、Hot/Eviction/Rotating 计时协议。选择最少几行 Host 代码即可，不引入额外 timer/state machine/复杂 runtime gating。

随后重新执行**一次** `n4096_stage_a`，继续保存 raw samples/各 round median 和 GPU P-state；按 Round 检查 Main/Dense/Joint 是否趋于稳定，再判断是否允许 Stage B。若仍出现 30%–100% 的 Main 跨轮差异或第二次发生 native SIGSEGV，应先隔离原因，不因为 exit0 强行宣布性能可信。

建议顺手在计时外加少量 stdout 阶段提示（Correctness 完成、Graph Capture 完成、每 Round 完成），以便进度可见；**这不是额外 Gate 阻断项**，优先保证稳态。

**结论：Stage A correctness / graphs / raw-evidence 接受；N4096 性能探索有价值，但稳态性能 Gate 暂留 pending。C04 Chapter Gate、Stage B 与 Profiler 均未通过/未启动。**
