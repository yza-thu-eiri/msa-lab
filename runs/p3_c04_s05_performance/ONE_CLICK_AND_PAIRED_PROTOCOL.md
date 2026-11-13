# P3-C04 S05 · 一键运行/归档与 N4096 ABBA 配对性能实验

> **已被新方案取代（历史文档）**：本文件记录先前 ABBA/BAAB 配对设计，**不再是默认一键运行入口的行为**。当前默认方案为 Main / Dense / Joint 三个独立 Python 进程，见 [ISOLATED_BENCHMARK_PROTOCOL.md](ISOLATED_BENCHMARK_PROTOCOL.md)；如需回访旧配对模式，必须显式传 `n4096_paired`。本文件保留原设计的可追溯性，不将其误认为已测 PASS。


> 状态：**Host/Runner 已写入 Git，未在 A4000 运行/编译；不能声称本新测试 PASS 或 C04 Gate PASS。**

## 一次性的本地初始化

在原本地 WSL repo 的 `learn/phase3` 分支：

```bash
git pull --ff-only origin learn/phase3
bash -n runs/p3_c04_s05_performance/run_stage_a_and_push.sh
bash -n runs/p3_c04_s05_performance/run_stage_a.sh
.venv/bin/python -m py_compile runs/p3_c04_s05_performance/benchmark_paired.py
```

以后只需执行一行（**默认推荐的聚焦对照实验**）：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh
```

也可明确选择旧 Stage A 完整矩阵或 N1024 预检：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh n4096_stage_a
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh n1024_preflight
```

选用默认实验时，可按需传 `--cycles 8 --samples-per-block 12 --replays-per-sample 10`；不要与旧 Stage A 的 `--rounds` 参数混淆。

**自动 Runner 的边界**：

1. 开始时先 `git pull --ff-only`，检查分支和测量相关源文件干净；允许已有的 `.vscode` 修改及未跟踪的旧 S04 raw-run。不自动 stash、reset、覆盖私有改动。
2. 执行 `run_stage_a.sh`，该脚本留存独立 run dir、命令、版本、source snapshot/hash、GPU 环境、stdout/stderr、实际 exit code。CPU/native/GPU 错误保留失败现场。
3. 只识别这次新建的目录；校验证据退出码/关键文件，并扫描新日志和结果中的疑似凭据。证据不完整或含疑似凭据则停止上传，原目录在本地保留待检查。
4. 完成后再次 `git pull --ff-only`，`git commit --only -- <本次run目录>`，`git push`，`git fetch` 核对 HEAD 与远端以及 `exit_code.txt`。**不自动提交代码、.vscode、旧 S04 raw-run、其他文件**。
5. 失败的 GPU run 可以按 FAIL_exit_N 状态归档，但 shell 仍以原退出码结束；脚本不会自动重跑，不会对未通过的 Benchmark 宣布 PASS。Git 网络/冲突失败时保留本地 run，不声称推送成功。

## 为什么要单独做这次 ABBA 实验

Stage A 已发现 GPU P-state 升频、18 MeasureUnit 的交错与正/反序偏差；Graph 在同样几何下三轮中位数更稳定，但 Normal 还有 Dense 内部时延阶跃。继续增加预热时长/反复跑完整 18 组并不能把这些因素消除。

这次只回答一个问题：**在同机同数据、可重复的 CUDA Graph 热缓存工作状态下，完整 Index→Selection→Main 是否确实比高效 Dense Flash GQA 节省 GPU 工作时间？**

- 固定 B1/N4096/Hq32/Hkv4/D64/Didx32/block16/Ksel8，两个对象使用同一 Qmain/Kmain/Vmain。Sparse 与 Dense 的支持集不同，输出语义不相等；只比较计算工作量，Dense 只输出 O，Main 额外输出 LSE。
- 仍执行 N4096 Index/Selection/Main selected-row correctness + Dense Flash-only 检查；Graph capture + node/sentinel checks 先于计时。
- 全局预热 Main **10 秒**；之后只测 `dense_single_graph` 和 `joint_single_graph`，不混入 Eviction、Rotating、Host Wall、Index/Selection 独立计时或 Triton cross-check。
- 配对 Cycle 交替按 **Dense → Joint → Joint → Dense（ABBA）** 和 **Joint → Dense → Dense → Joint（BAAB）** 执行；对称顺序减少时间线性漂移，交替还能平衡对象总在开头/末尾的系统偏差。每块单独 replay warmup 10 次（计时外）；每块默认 12 个样本；每样本用 1 对 CUDA Event 计时 **10 次 Single-Call Graph Replay 总耗时，并除以 10**。
- 默认 **8 cycles × 4 blocks × 12 samples = 384 个 GPU Event 样本**，每样本 10 次 Graph replay。时间单位为 `amortized_gpu_us`，这是**持续回放摊销延迟/吞吐口径**，不是“单次独立请求 Latency”。
- 在每个 Cycle 开始时记录一次 GPU P-state/Clock（不在 Event 区间内）；严格在每个 block 前重新 warmup；每个 cycle 各取两块 Dense median 的平均、两块 Joint median 的平均（对应 ABBA/BAAB 次序），计算 **成对 speedup = Dense / Joint**。
- 输出 `paired_summary.json`（8 对结果、median/min/max、是否每对 Joint 都快）、`paired_cycles.csv`、`raw_samples.csv/json`、`correctness.json`、`manifest.json`，不做自动性能 Gate PASS。

## Review 时怎样判定

1. 先验 `exit_code=0`、`paired_status=PASS`（仅执行/正确性 PASS）、快照 hash、Graph 节点/输出 sentinel。
2. 看 **8 个成对 speedup 是否方向一致**、与 1.0 相距多远；比较 cycle-to-cycle spread、是否存在跳变/异常样本；遇到 1–3% 小差距时不强行宣称收益，优先标注“当前条件下难以区分”。
3. 看 P-state/clock 是否变化；若发生异常，报告原始样本及 cycle，不事后静默删样本或通过重复测试追到喜欢的结果。
4. 只有配对指标足够一致，才可以为此明确口径报告一个受约束的性能比较；并不能证明真正 Cold-L2、真实在线输入、严格单请求延迟或最终部署速度。Stage B 和 C04 Gate 另行审查。

新脚本首次 CPU/GPU/Graph 行为尚待 A4000 实测，不允许在 Git 文档里预先打勾。
