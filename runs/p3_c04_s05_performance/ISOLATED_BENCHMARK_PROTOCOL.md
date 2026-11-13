# P3-C04 S05 · 独立进程基准（取代 ABBA 默认入口）

> **当前状态：Host + Shell 已推送，尚未经本地 A4000 GPU 运行证明。只有先运行、审查真实 raw evidence 后，才能作任何稳态/Gate 结论。**
>
> 历史 Stage A 18-unit 混合测量与 ABBA 跨对象配对脚本保留作参考，**不再作为默认 Benchmark**。

## 0. 一条命令

在原 WSL checkout 的 `learn/phase3`：

```bash
git pull --ff-only origin learn/phase3
bash -n runs/p3_c04_s05_performance/run_stage_a.sh
bash -n runs/p3_c04_s05_performance/run_stage_a_and_push.sh
.venv/bin/python -m py_compile \
  runs/p3_c04_s05_performance/benchmark_stage_a.py \
  runs/p3_c04_s05_performance/benchmark_isolated.py \
  runs/p3_c04_s05_performance/benchmark_isolated_suite.py
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh
```

完成首次同步/CPU 静态检查后，每次仅执行最后一行。该脚本默认 `n4096_isolated`，无需额外参数。不可把本次自动提交的 `EXECUTION_PASS_PERFORMANCE_UNREVIEWED` 当作性能 Gate PASS。

## 1. 进程边界及测量对象

```text
run_stage_a_and_push.sh
  ├─ pre-pull + 测量源码 clean check
  ├─ run_stage_a.sh （唯一独立 raw-run 根目录）
  │    └─ benchmark_isolated_suite.py （只调度子进程，不 import torch/CUDA）
  │         ├─ Python 子进程 1: Main
  │         │    初始化固定输入，生成合法 C03 metadata（计时前）
  │         │    正确性 + capture Main Graph + Main-only 10s prewarm
  │         │    Main-only 3轮×20个GPU Event样本，退出
  │         ├─ Python 子进程 2: Dense
  │         │    同 seed 输入，Dense Flash GQA 独立 spot correctness
  │         │    capture Dense Graph + Dense-only 10s prewarm
  │         │    Dense-only 3轮×20个GPU Event样本，退出
  │         └─ Python 子进程 3: Joint
  │              同 seed 输入，Index/Selection/Main correctness
  │              capture Joint Graph + Joint-only 10s prewarm
  │              Joint-only 3轮×20个GPU Event样本，退出
  └─ 校验 → post-pull → 仅本次 raw-run commit → push → fetch 核验
```

每个子进程都有**自己的 CUDA context、State、Graph、计时 Event**，正式计时阶段只重复自己的对象。Main 生成 Metadata 以及 Main/Joint 的透明 Reference 检查发生在该进程 **正式预热前**；没有与其它对象在时间窗口内混测。不借用前一进程的 Graph、对象预热、Python 状态或 allocator。

## 2. 唯一基础测量口径

- 固定 B1、N4096、Hq32/Hkv4/G8、D64、Didx32、block16、Ksel8、FP16、seed20261113，与 Stage A 对齐。
- 三个进程默认都测**单逻辑调用 CUDA Graph** 的重复回放：每个 Event 样本包含 10 次 `graph.replay()`，记录的 `amortized_gpu_us = elapsed_us / 10`。这是连续重复回放的摊销时间，**不是随机到达的单请求端到端 latency**。
- 每个进程正式采样前**对同一对象自身的 Graph**预热10s；每轮计时前仍回放10次。每对象3轮×20样本、总60 Event样本，每次进程只有一种对象与一种缓存条件（同地址 Hot），不做 Eviction、Rotating、ABBA、Triton cross-check。
- 每轮前记录 GPU P-state/SM Clock/Mem Clock；保留全部原始样本及 round median/spread，不在计时 Event 里面进行 nvidia-smi。没有锁定 GPU 时钟，没有 NCU 证明的 Cold Cache。
- Dense 仍通过 Flash-only SDPA GQA（Public API返回O并有自身输出分配）；Main/Joint 额外写 LSE。Dense 与稀疏 selected support **数学语义不同**，这是计算代价对比不是完全等价算子对比。

## 3. 原始证据与一键归档

同一次命令生成一个 `stage_a_*_n4096_isolated_*/`，其中 `results/main/`、`results/dense/`、`results/joint/` 各含 `correctness.json`、`manifest.json`、`raw_samples.json/csv`、`summary.json`；顶层 `results/summary.json` 和 `manifest.json` 只做描述性聚合，并有 `child_exit_codes.json` 逐进程真实状态。

Shell 在运行前 pull；自动拒绝测量源码 dirty，但允许本地既有 `.vscode`/S04 未提交数据保留。运行后再 pull，`git commit --only` 仅提交本次 run dir，push 后验证远端分支及 exit_code 证据。GPU 失败也保留证据/错误码，禁止自动重试、自动打性能 Gate。若 Git 网络或源码状态异常，**停止上传但本地 raw-run 保留**。

## 4. 是否“干净”，如何判定？

1. 先核对三份 child process exit=0、correctness（Main selected 9 rows/Index+Selection；Dense selected 9 rows；Joint Index+Selection+Main），Graph 节点与 sentinel、三个 CUDA contexts 的独立进程分界及源码 snapshot/hash。
2. 三对象**分别**看60个样本、3个 round 中位数、P10/P90、P-state/SM/MEM Clock、outlier；不能因为 pooled median 漂亮就忽略组内阶跃。
3. 若某一对象跨轮有明显跳变，优先只调查该对象，不重跑三个对象混合的18-unit矩阵；必要时定位 Host idle/频率/显存/Graph 再选择单变量对照。
4. 分别有可重复的对象基线之后，才比较 Main/Dense 与 Joint/Dense。即使单对象稳定，三个进程是顺序执行，**仍可能存在跨进程设备状态/顺序效应**；小于噪声的端到端收益应如实标为不可分辨。后续需要时再进行多个独立套次或有理据的配对对照，而非现在优先 ABBA。

**先验测量目标是获得可复查的单对象基线，不是“必须证明稀疏更快”。**
