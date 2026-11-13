# P3-C04 S05 · Stage B N1024/Ksel32 五对象独立基准 Review（2026-11-13）

> 运行证据：`runs/p3_c04_s05_performance/stage_a_20261113_225207_isolated_VxSQhB/`。执行源码 commit `8aed1cc68d30ace2eb788b79d5e142ea63f15db8`；本次 `learn/phase3` 自该提交起仅增加这个完整 raw-run（60个文件）。本 Review 直接核对每对象 `raw_samples.csv` 全部 60 条，共 **300 条原始 Event 样本**、correctness/manifest/environment/source snapshot；未在导师侧运行 GPU。

## 一、执行、隔离与 Correctness

- 原始命令：`--n 1024 --k-sel 32 --objects index,selection,main,joint,dense`；五子进程顺序分别建立独立 Python/CUDA Context，各自抓取本对象 Graph、自身10s预热并以3轮×20样本采样，每个样本为10次单逻辑 Graph Replay 的 GPU Event 摊销时间；运行结束全体 exit 0，Suite exit 0，自动证据归档/Push 成功。
- Correctness：Index 独立 selected Query-row spot（6行）、Selection `full_frozen_selection`（4096行）和全张量 metadata invariants、Main/Joint selected 9-row O/LSE、Dense causal Flash GQA selected9-row PASS。Graph 节点 Index1、Selection1、Main1、Joint3、Dense1，Sentinel/output reuse PASS。**这不是不同支持集 Dense/Sparse 的语义等价校验**，也不是每次 Replay 后的全输出数值验收。
- `benchmark_isolated.py`、`benchmark_isolated_suite.py`、`run_stage_a_and_push.sh` 的 source snapshot 与运行 Commit 内容一致；不修改 learner-owned Kernel、Frozen Reference。RTX A4000、SM86、Torch 2.11+cu128、Triton3.6、CUDA Runtime12.8；各轮 P2、显存频率6500MHz，SM clock/热状态未锁定；GPU结束时约71–75°C（按 nvidia-smi snapshot）。

## 二、N1024/Ksel32 原始 GPU Event（µs）

| Object | R1 median | R2 median | R3 median | all60 median | round max/min |
|---|---:|---:|---:|---:|---:|
| Index | 20.224 | 20.275 | 23.282 | **20.275** | **1.151** |
| Selection | 15.662 | 15.758 | 15.667 | **15.667** | **1.006** |
| Main | 623.616 | 615.731 | 618.070 | **618.035** | **1.013** |
| Joint | 677.274 | 671.334 | 662.835 | **672.307** | **1.022** |
| Dense | 103.662 | 107.059 | 105.267 | **105.574** | **1.033** |

- Index 第三轮后半段出现约23–26µs plateau，前两轮多为20µs；索引端仍存在轮内变化（最大/最小1.151），不称严格稳态。Main三轮开始阶段有约508–565µs的偏快段，随后多为615–655µs；Joint也有初始548–650µs偏快段与部分>700µs峰值，但**三轮中位数较一致**。Dense有单点145.8µs尖峰。不能静默删除这些原始数据，更不能无证据归因到具体 Clock/Cache。
- 所有对象至少进行了本对象 Graph 的10s预热；虽然这次三轮median好看，依旧只验收为探索性 Hot Graph repeated-replay 基线，不提升为严格设备稳态或真实在线请求延迟。

## 三、Ksel8→32 对照（相同 N1024，跨独立进程/独立运行中位数）

| Object | Ksel8 all median (µs) | Ksel32 all median (µs) | K32/K8 耗时比 |
|---|---:|---:|---:|
| Index | 24.339 | 20.275 | 0.833 |
| Selection | 11.162 | 15.667 | **1.404** |
| Main | 188.550 | 618.035 | **3.278** |
| Joint | 229.069 | 672.307 | **2.935** |
| Dense | 108.632 | 105.574 | 0.972 |

Index 和 Dense 在逻辑上不应因为 Ksel 改变而减少核心计算；这两项的小幅变化主要是**跨运行设备状态/噪声等未控制因素的描述性差异**，不能称 K32 使 Index/Dense 更快。Selection 成本仅增长约1.4倍，而真正主导 K32 增量的是 Sparse Main 的工作量。K32 的 `Joint / Dense = 6.368x`（**耗时比**），因此这个短序列高预算配置目前没有性能收益。

- 真实支持密度（causal denominator）`K8=0.2214634120`、`K32=0.7424390316`，即22.15%→74.24%（×3.35）。N1024只有64个长度16的Key blocks，Ksel32已覆盖绝大多数因果支持位置，稀疏计算节约空间很小。
- K32 的 `Joint - Main` 跨进程中位数差约54.27µs；`Index+Selection` 独立中位数和约35.94µs。这不是严格可加的时间会计，不能直接用差额断言别的开销；Joint 是独立测得的真实总链路成本。
- **K32 变化只反映当前 Kernel/配置的性能，不意味着选取更多 Block 在模型质量上有/没有必要；Dense 与 Sparse 的支持集不同。**

## 四、Review 决策

1. **Correctness/Graph/自动归档 PASS；K32 N1024 性能数据接受为带噪声声明的探索性 Scaling 证据**。不安排默认跨运行复测，不修改 Kernel/Reference、不自动进入 Stage C。
2. 下一配置：**N4096/Ksel32 五对象**，仍用统一的单配置独立进程 Shell：
   ```bash
   bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
     --n 4096 --k-sel 32 \
     --objects index,selection,main,joint,dense
   ```
   重点检查真实支持密度降低后 Main 的 K32/K8 增幅，以及 Full Joint 是否能与 Dense 收敛；Index 不依赖 Ksel，应保留不同运行状态的测量边界。
3. 完成N4096/K32 Review 后再决定 N8192/K8 的 `--smoke-only`，单独核对资源/编译/正确性，手动确认后才能以 `--acknowledge-large-n` 运行正式计时。Stage C 定向 IR/NCU 和 C04 Chapter Gate 均 pending。
