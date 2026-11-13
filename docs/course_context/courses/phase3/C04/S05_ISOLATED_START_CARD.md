# P3-C04 S05 · 独立进程 GPU Benchmark Start Card

**本轮目标（唯一问题）：** 在 N4096/Ksel8 的同输入几何下，分别建立 Main-only、Dense Flash GQA、Full Joint 三个对象的独立进程、同对象预热、热缓存 CUDA Graph GPU Event 基线，检查每个对象自身的轮内/轮间稳定性。**本轮不证明端到端稀疏加速，不启动 Stage B 全矩阵。**

## 本地 Learner 唯一入口

```bash
git pull --ff-only origin learn/phase3
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh
```

以后可只执行第二行（脚本运行前后自动 pull、只归档本次新 raw-run、push 并核验）。脚本本身自动做 Bash/Python 语法静态检查，且会拒绝带着未提交的 Kernel/Benchmark/Reference 启动。保留已有 `.vscode` 及 S04 untracked 原始现场，不执行任何清理。**这批新脚本还没有在本地 GPU 上跑过；第一次运行即为真实 Smoke，不能先声称通过。**

该入口默认 `n4096_isolated`，由一个不 import CUDA 的父进程依次派生三个 Python 子进程：Main、Dense、Joint。每个子进程单独创建 CUDA context，准备数据/必要 metadata，运行自己的 correctness/Graph sentinel，使用自己的 Graph 预热 10s，采样 3轮×20条；每条 Event 包含10次 Graph Replay 并除以10，**只测 Hot 的重复回放摊销 GPU 时间**。打印三个进程/每轮进度；不混入 Eviction/Rotating/ABBA/Index 单项/Selection 单项。

## Review 需要带回的证据

新 `RUN_DIR` 下：

- 外层 `exit_code.txt`、`environment_before/after.txt`、`source_snapshot/`、`source_sha256.txt`、`stdout_stderr.log`；
- `results/child_exit_codes.json` 三个进程返回码；
- `results/main`、`results/dense`、`results/joint` 各有 `raw_samples.csv/json`、`summary.json`、`manifest.json`、`correctness.json`；
- `results/summary.json` 的两个跨进程比值只作描述性参考；Review 优先逐对象核查三轮、时钟和异常样本。

**停止条件：** 若再次出现原生 exit139、Graph 不执行、独立正确性失败或新的编译/资源错误，保留原始数据并停止（不自动反复重试）。只有 learner 看到并理解证据后，才决定是否进一步做重复性检查及 Stage B。

后续实施顺序、N8192/Selection 风险与 Chapter Gate 见 [S05_STAGE_B_C_EXECUTION_AUDIT.md](S05_STAGE_B_C_EXECUTION_AUDIT.md)。详细一键入口说明见 [ISOLATED_BENCHMARK_PROTOCOL.md](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。
