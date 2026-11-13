# P3-C04 S05 · Stage A Host 静态 Review（2026-11-13）

> 审查提交：`bed286f1669700b0e42929fd67e6d8a2f01eb5dd`，远端 `learn/phase3`；只读源码审查，不曾运行 GPU / Benchmark / CUDA Graph / Cache Eviction。**结果：工程边界良好，N1024 Correctness Preflight 可作为独立正确性运行，但正式 N4096 性能比较前必须修复测量语义 P0。** 本文件是导师 Code Review，不是 GPU 成绩或 Gate PASS。

## 已确认结构

- 新增 `runs/p3_c04_s05_performance/{benchmark_stage_a.py,cache_control.py,run_stage_a.sh,PREPARATION_NOTES.md}` 四文件。没有修改已有 C03/C04 learner kernel、P2 frozen Reference 或旧 benchmark；已有提交内容静态可追溯。
- 五个被测对象：Main、Dense SDPA（仅 Flash GQA）、Index、Selection、Joint；Normal Event/Host Wall、Single Graph、Main/Dense Batched Graph、Main/Dense Rotating、Main/Dense Eviction Attempt 口径分离。S05 Bench 与 raw-run wrapper 保留元信息/原始数据的结构基本齐全。
- 实际 `make_measure_units()` 中：Main 6 + Dense 6 + Index 2 + Selection 2 + Joint 2 = **18 个核心 MeasureUnit**（每个再测 GPU Event / Host Wall 两种 timer）；外加 Main/Dense 各 2 种 Triton driver cross-check，共 **4 个额外系列**。勿继续使用旧口头汇总“17 个”的不准确数量。
- C03 Index BLOCK_K64 可以映射数学 block_size16；本版 C04 Main BLOCK_N16。N1024 与 N4096 的数学 shape 约束静态一致，实际编译资源仍未知。
- S04 raw-run Case E/F 本地完整性已经由 Codex Local 只读清点、退出码为0、九份 snapshot Hash 匹配；**原始运行目录目前仍是本地 untracked，不等于远端证据已归档**。

## P0 · Hot Cache 样本可能是 Cold/Warm 混合，必须先修

`benchmark_stage_a.py:847-930` 的 `collect_samples` 将所有 `hot`、`eviction_attempt`、`rotating` 测量单元交错执行：每个 unit 仅调用 `event_sample_us` 或 `host_sample_us`。当前 `event_sample_us` (`795-804`)、`host_sample_us` (`807-815`) 只对 `eviction_attempt` 执行 prepare、对 `rotating` 切槽；**`hot` 没有在对应样本前紧邻事件的 targeted cache priming**。

因此前一个 unit 可能刚刚以 4×L2 只读 eviction，或轮换读入另一批大数据，而下一个标签为 `hot` 的 Main/Dense 刚好测在目标输入尚未重新驻留 L2 的状态。程序开始时顺序 warmup 所有 unit 不足以保证此后交错测量的 Hot 前置条件。该错误会污染“Hot vs Eviction”结论，属于测量协议问题，不是 Kernel 功能错误。

**要求 Codex**：每个被标记为 Hot 的目标 measurement，在 GPU Event START/Host Wall 起点之前，使用**同样对象、同一状态/地址、同一 Graph/Normal 路径**执行一个可复现的 targeted priming；严格置于计时区间之外并确保目标操作在同一 stream 有序完成。每个 Eviction Attempt 紧贴实际计时对象之前，保持 eviction 在计时外。Rotating 保留切换地址并记录每次实际 slot；不要把对单个 input 的 warming 意外应用到 Rotating。增加 raw 标注和可审计执行顺序（至少 mode/cache/priming_calls/prepare_order），必要时简化交错采样而不能仅改标签。

建议增加受控小测试：按 `Hot → Eviction → Hot` 顺序执行相同目标输入，检查后一个 Hot 的 priming 确实发生在 Eviction 之后。没有 L2 hit/DRAM 佐证仍不能称 Hot 100% 命中或 Eviction 100% Cold。

## P1 · N1024 Preflight 不覆盖 Graph 的验证

`benchmark_stage_a.py:1085-1090` 在 `--preflight-only` 下 **直接 return**；实际 `capture_graph()` 只在之后的 `make_measure_units()` 创建（`1103-1108`）。因此 `preflight_status=PASS` 证明的是 N1024 C03→C04/两类 Reference 和 Dense Flash API 的普通路径，而**不能证明 CUDA Graph Capture、SDPA Graph Pool、sentinel overwrite/node count 曾验证**。

两种可接受修正：
1. 推荐：N1024 preflight 最小化捕获+重放 Main/Dense/Joint 各一张 Single Graph，检查 node_count、sentinel 和 replay spot correctness（其 capture/JIT 均不得计入任何性能测量）；之后输出独立 `graph_preflight` 字段；
2. 或保留 N1024 的纯 correctness 名称，N4096 Stage A 开始前单独设 `graph_smoke` 子阶段并在 PASS 前停止。**不能把当前 N1024 PASS 宣称为 Graph 后端已验证**。

## P1 · Runner 的 source snapshot 采集失败不会阻断 GPU

`run_stage_a.sh` 初始只设置 `set -u -o pipefail` (`line3`)，直到执行 Python 的 `set +e`(`line95`) 前都未开启 `set -e`。因此 `cp`、`sha256sum`（以及 environment collection）的个别失败可以被后续命令覆盖，最终 Python 若 PASS，脚本也可能退出0。这里损害的是证据可信度而非算法正确性。

要求在准备段使用严格失败处理（例如开头 `set -euo pipefail`，仅在 `tee` 前临时 `set +e` 保留真实 `PIPESTATUS[0]`），确保缺 source snapshot/hash 不会被标记为完整 raw evidence。环境日志采集的非关键失败应明确记录 warning/partial，不应无痕略过。

## P2 · 解释边界与小型改良

- `dense` 用 public SDPA 输出分配，而 Main-only 用预分配 O/LSE。结果可用于实际 API vs learner kernel 的对比，但不能**无额外对照**写成完全相同 allocation/输出工作量下的纯 Kernel speedup。
- N4096 `causal_index_blockmax` 全量 frozen Reference 生成的是 [1,4096,4,4096] 的 token score（约128 MiB FP16，另有临时 buffer），计算与同步不在计时内，但需要时间/显存预检；若失败不得降级为性能 PASS。
- `Graph` 的 batched 逻辑调用默认10次，循环使用同一 state/输出。必须把其时间标成**replay total / per-call amortized**，不是单请求延迟。Graph Node Count 和 dense output address reuse 仍需 GPU 实测。
- `triton.testing.do_bench` 与 `do_bench_cudagraph` 的 `return_mode='all'` 在 Triton v3.6.0 上有相应 API；前者测量前进行 cache-clear，后者将多个调用捕获进 Graph，测量条件不相同。若自动计算 `n_repeat` 极大，应记录实际耗时或控制 rep_ms，避免过大的 capture。
- `query_gpu_state()` 只在每个 round 查询一次设备状态；若样本有漂移可加细粒度状态采样，但不要把 nvidia-smi 查询置于计时内部。
- N4096 Spot O/LSE =9 rows 和 frozen Index/Selection 全量匹配可作为 Stage A Correctness 范围，但不能宣称 N4096 的 O/LSE 全量证明。

## 后续执行顺序

1. 先给 Codex Local 发本 Review，**只修 P0 + P1 Host/Runner**。不修改 C03/C04 Kernel/P2 Reference，不运行 GPU；新增日志字段要有 raw manifest/summary 对应定义。Codex 完成静态检查并提交/推送后由 GPT 审查改动。
2. 审查通过后，由 learner 亲自在 A4000 运行 `bash runs/p3_c04_s05_performance/run_stage_a.sh n1024_preflight`；检查真实 exit_code、correctness、dense backend、graph smoke 状态。
3. N1024 的 raw evidence Review PASS 后，再执行 `bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a`。如无法读取 L2 容量，按本机实际值提供 `--l2-bytes`；不能默默猜。
4. Stage B N8192/Ksel32 仍未授权；Stage A 本身也尚无 GPU 性能结果，C04 Chapter Gate 未关闭。
