# P3-C04 S05 · Stage B N8192/Ksel8 五对象独立 GPU Benchmark Review（2026-11-13）

> **核心观察：当前未融合/未针对性能调优的动态稀疏 Full Joint 在 A4000 上 N8192/K8 的 Hot CUDA Graph 摊销 GPU 时间，约为 Dense Flash 的 70.2%，即描述性加速比 1.4249×，延迟降低 29.82%。** 这不是两算子同支持集的数值等价加速证明，不代表在线请求延迟、模型质量或生产环境性能。

## 一、可追溯证据、执行合同

- 原始 run: `runs/p3_c04_s05_performance/stage_a_20261113_231843_isolated_zsMGin/`，GPU 实际运行源码 commit `9b53378e01b5b2cc10e0194ee392fe2284324a4a`，GitHub `learn/phase3` 基于该 commit 新增52个文件且全部位于该run目录。自有 `benchmark_isolated.py`、`benchmark_isolated_suite.py`、`run_stage_a.sh`、`run_stage_a_and_push.sh`、learner C03 Index/Selection和C04 Main源码快照与该 commit 的Git内容逐文件一致。
- 命令 `--n 8192 --k-sel 8 --objects index,selection,main,joint,dense --acknowledge-large-n`，**不含**`--smoke-only`；先前N8192/K8 Smoke 已Review/放行。五个独立Python/CUDA Context依次执行，各自针对本对象完成必要fixture/Correctness、Graph Capture与Sentinel、自身10秒 Hot Graph预热、3轮×20 Event样本、每个Event样本连续10次Graph replay后耗时/10，自动归档/Push完成。全部 `returncode=0`，外层 `exit_code=0`，一共**300条原始Event样本**。
- 图节点与 correctness: Index1/Selection1/Main1/Joint3/Dense1，sentinel PASS。Index独立6 selected row检查；N8192 Selection采用全张量metadata invariants+6 selected row检查而非全Frozen row parity；Main/Joint另用9 O/LSE selected-row独立参考；Dense9 causal GQA selected row检查，均PASS。**不称全量数值或逐Replay验收、不称Dense与Sparse数学支持集一致**。
- A4000 SM86、Torch2.11+cu128、Triton3.6、CUDA12.8，环境GPU P-state每轮为P2，memclock6500MHz，SM时钟随进程/轮变化，没有锁频。固定地址Hot Graph重复运行测试**不是独立请求延迟或Cold Cache**。

## 二、五对象 GPU 时间（单位 µs）

| Object | Round1 median | Round2 median | Round3 median | All60 median | Round max/min |
|---|---:|---:|---:|---:|---:|
| Index | 1342.402 | 1345.176 | 1338.214 | **1344.717** | 1.00520 |
| Selection | 553.976 | 551.211 | 550.190 | **550.704** | 1.00688 |
| Sparse Main | 1833.154 | 1838.011 | 1849.226 | **1839.309** | 1.00877 |
| Full Joint | 3832.003 | 3832.960 | 3837.943 | **3834.862** | **1.00155** |
| Dense Flash | 5447.870 | 5445.581 | 5504.907 | **5464.269** | 1.01089 |

- 直接测得完整 Joint vs Dense: `5464.2689/3834.8623=1.4248931×`，`1-3834.8623/5464.2689=29.8193%` 相对GPU时间降低。Main-only vs Dense: 2.97083×。**在这组Run中相差约1.629ms，远大于各对象轮中位数变化**；因而可以确认探索性的当前实现成本优势，而非N4096/K8仅约1.7%的微弱趋势。
- N8192/K8真实 `effective_support_density=0.02920175716` (2.920% causal denominator)，有效支持token总和3919872，对应全因果对数134234112，最大每Query有效128 tokens。仅证明减少的支持集/操作成本，不评价算法质量。
- **有瞬态但没有大幅轮中位数漂移**：Index每轮首样本约1076/1149/1083µs低于约1340µs主平台；Selection每轮首3样本约507–525µs vs 主平台550µs；Main个别偏快/偏慢点（第三轮1655和2136µs）；Joint第2/3轮第1样本约4264/4183µs vs中位3833/3838µs；Dense个别峰值接近5963µs。这些原始数据不剔除、不猜测为特定Clock或Cache效应；round medians高度接近仍不能称严格锁频稳态。

## 三、N4096→N8192 (K8) Scaling 与动态路由成本

| Object | N4096/K8 µs | N8192/K8 µs | N×2耗时增长 |
|---|---:|---:|---:|
| Index | 326.030 | 1344.717 | **4.125×** |
| Selection | 125.429 | 550.704 | **4.391×** |
| Main | 861.901 | 1839.309 | **2.134×** |
| Joint | 1356.427 | 3834.862 | **2.827×** |
| Dense | 1379.328 | 5464.269 | **3.962×** |

- 当前Index/Selection近二次增长，Main在Ksel固定时接近线性增长，这与现有Kernel计算结构预期相符；但仅3个N点不能拟合泛化渐近复杂度。Joint增长少于Dense，首次在N8192产生明显完整链路优势。
- Index+Selection的**独立进程**中位数合计约1895.421µs，Main独立中位1839.309µs，合计约3734.730µs vs 直接Joint3834.862µs；由于跨进程硬件状态和Graph内调度/访存差异，不能把这些合计和残差当作严谨端到端归因。当前路由为潜在高价值优化目标，具体瓶颈需 Stage C TTGIR/PTX/NCU。
- Dense Flash SDPA只返回O，Sparse还显式计算LSE；两者支持集不同，不是同语义替代基准。没有Kernel Fusion/手工性能优化；此记录只说明**当前工程实现的GPU计算成本**，非模型质量。

## 四、Review决策与下一轮

1. 本次 **B6 N8192/K8 正式实验的执行/Correctness/Graph/源码追溯 PASS；性能可用作探索性Scaling结论**，首次观察到完整动态稀疏Joint约1.425× 描述性优势。大差距远超本次轮间变化，不需强制跨运行重复。C04 Chapter Gate仍未通过。
2. **下一配置仅 N8192/Ksel32 Smoke-only 五对象**，必须先核对编译/内存/资源/有限正确性/Graph并人工审查（K8 Smoke不会自动放行K32）。独立执行：
```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 32 \
  --objects index,selection,main,joint,dense \
  --smoke-only
```
3. Smoke完成Review后再显式 `--acknowledge-large-n` 执行N8192/K32正式计时，不自动启动；之后只选重要机制进入Stage C IR/资源/NCU，不在Stage B对Kernel做无方向大幅优化。
