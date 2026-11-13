# P3-C04 S05 · Stage A Host 静态 Review（2026-11-13）

> 审查提交：`bed286f1669700b0e42929fd67e6d8a2f01eb5dd`，远端 `learn/phase3`；只读源码审查，不曾运行 GPU / Benchmark / CUDA Graph / Cache Eviction。**结果：工程边界良好，N1024 Correctness Preflight 可作为独立正确性运行，但正式 N4096 性能比较前必须修复测量语义 P0。** 本文件是导师 Code Review，不是 GPU 成绩或 Gate PASS。

## 已确认结构

- 新增 `runs/p3_c04_s05_performance/{benchmark_stage_a.py,cache_control.py,run_stage_a.sh,PREPARATION_NOTES.md}` 四文件。没有修改已有 C03/C04 learner kernel、P2 frozen Reference 或旧 benchmark；已有提交内容静态可追溯。
- 五个被测对象：Main、Dense SDPA（仅 Flash GQA）、Index、Selection、Joint；Normal Event/Host Wall、Single Graph、Main/Dense Batched Graph、Main/Dense Rotating、Main/Dense Eviction Attempt 口径分离。S05 Bench 与 raw-run wrapper 保留元信息/原始数据的结构基本齐全。
- 实际 `make_measure_units()` 中：Main 6 + Dense 6 + Index 2 + Selection 2 + Joint 2 = **18 个核心 MeasureUnit**（每个再测 GPU Event / Host Wall 两种 timer）；外加 Main/Dense 各 2 种 Triton driver cross-check，共 **4 个额外系列**。勿继续使用旧口头汇总“17 个”的不准确数量。
- C03 Index BLOCK_K64 可以映射数学 block_size16；本版 C04 Main BLOCK_N16。N1024 与 N4096 的数学 shape 约束静态一致，实际编译资源仍未知。
- S04 raw-run Case E/F 本地完整性已经由 Codex Local 只读清点、退出码为0、九份 snapshot Hash 匹配；**原始运行目录目前仍是本地 untracked，不等于远端证据已归档**。

## P0 · 最小改动修正 Hot / Eviction 混排（learner 2026-11-13 决策覆盖旧建议）

Learner 指出：没必要对每个 Hot 样本实现逐次 targeted priming，只要**按条件分组测量**即可。此前“每个 Hot 样本都单独 priming + 新增 prepare_order/多余控制实验”的要求**已废止**。

当前问题：`benchmark_stage_a.py:collect_samples()` 在每个 sample 内把所有 Hot、Eviction、Rotating unit 交错；Hot 结果因此不一定在 Hot 前置条件下获得。

**Codex 最小 Patch：只改 `collect_samples()` 的执行顺序和组前 warmup，不改 Event/Host Wall 原计时实现。**

1. 每个 round 将现有 MeasureUnit **整组执行**：按照 `unit` 分组，一个 unit 先做自己的 warmup（在计时外），然后连续采集它的 Event 样本与 Host Wall 样本；组内不插入其他对象、Rotating 或 Eviction 单元。充分复用现有 `unit.fn()` 与 `prepare`；可按轮次反转 unit 组的顺序，以减小“Hot 总在前/Cold 总在后”的设备时钟/温度顺序偏差。保留样本 round、order、slot 的可追溯记录。
2. **Hot**：在当前 unit 的整组正式计时开始前，用同一地址、同一执行路径跑已有 `warmup` 次；组内连续测，不在每条 Hot 样本前再执行额外 priming。其含义是“同地址连续运行的热缓存倾向”，不是“证明全部数据都命中 L2”。
3. **Eviction Attempt**：保持原有 `prepare=eviction.launch()`，在**每条** GPU Event / Host Wall 样本前执行并位于计时外，不只做组前一次；不在 Joint 三个内部 Kernel 之间清理缓存。
4. **Rotating**：独立成组，继续按样本切换不同地址；不为它增加同地址热预热，也不伪称每条完全 Cold。
5. 无需增加新的对象/模式/原始日志字段、专门 Cache 状态机或复杂调度器。已有 `cache`、`mode`、`round`、`sample_order` 足以追踪组的执行顺序；如有简短 group-order 记录可选，不是阻断项。

这能以最少 Host 改动得到**可解释的 Hot / Eviction 对照**。L2 实际命中率仍需针对性分析，不把 eviction_attempt 称严格 Cold。

## P1 · N1024 只做 Correctness，不强求重复 Graph Smoke（最小化变更）

现有 `n1024_preflight --preflight-only` 在普通前向 correctness / Flash Backend 验证后 return，**没有测试 Graph**，这一事实必须在日志与报告中如实表述，不能把 `preflight_status=PASS` 写成 Graph PASS。

但 `n4096_stage_a` 中 `make_measure_units()` 已在**正式测时之前**逐一调用 `capture_graph()`，并检查 Graph node count、sentinel overwrite 和 Replay。只要这些验证失败会非零退出且不会写 Stage A 性能 PASS，**就没有必要为 N1024 再单独实现 Main/Dense/Joint Graph Smoke**。保持现有 Graph 检验位置即可；GPU 实测后核查其真实结果。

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

1. 先给 Codex Local 发本 Review，**仅修 P0 的 collect_samples 分组顺序/组前 warmup，以及 P1 Runner 的严格失败处理**。N1024 不加新的 Graph Smoke，维持 N4096 在正式测时前已有的 Graph 验证。禁止扩张测试矩阵/日志字段，不修改 C03/C04 Kernel/P2 Reference，不运行 GPU。静态检查后提交推送，由 GPT Review。
2. 审查通过后，由 learner 亲自在 A4000 运行 `bash runs/p3_c04_s05_performance/run_stage_a.sh n1024_preflight`；检查真实 exit_code、correctness、dense backend、graph smoke 状态。
3. N1024 的 raw evidence Review PASS 后，再执行 `bash runs/p3_c04_s05_performance/run_stage_a.sh n4096_stage_a`。如无法读取 L2 容量，按本机实际值提供 `--l2-bytes`；不能默默猜。
4. Stage B N8192/Ksel32 仍未授权；Stage A 本身也尚无 GPU 性能结果，C04 Chapter Gate 未关闭。
