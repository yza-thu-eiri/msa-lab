# P3-C04 S05 · Stage B N1024/Ksel8 五对象独立基准 Review（2026-11-13）

## 证据与边界

- 完整归档：`runs/p3_c04_s05_performance/stage_a_20261113_222720_isolated_EOSO5r/`，执行源码 `272c3452f9d3f91ec4f1bc5869454eefb96e4dd8`。当前远端 `learn/phase3` 相对执行源码仅新增本次归档的 60 个文件；导师按每对象 `raw_samples.csv` 的 60 条样本核验，总计 **300 条原始 Event 样本**。未由导师侧运行 GPU。
- 五个独立 Python/CUDA Context：Index、Selection、Main、Joint、Dense；顺序执行、各自 Hot Graph 10秒预热。五子进程 exit 0，总体 exit 0，Graph 节点数分别 1/1/1/3/1，sentinel checks PASS、输出地址复用 same_address；内层均为每轮20个样本、共3轮，每样本10次单逻辑 Graph Replay 的 Event GPU 时间摊销。
- 正确性：Index independent selected query rows（q=0/512/1023，Hkv=0/3）PASS；Selection `full_frozen_selection` 4096 rows PASS + full metadata invariants；Main/Joint selected 9-row O/LSE + Index/Selection PASS；Dense causal GQA selected9 rows PASS。**不是完整 N1024 Dense/Sparse 全输出比对或每次 Replay 的全量数值核验**。
- GPU A4000 SM86、torch 2.11+cu128、Triton3.6；每轮采样前 P2、MemClock6500 MHz，但 SM clock、温度、利用率存在变化；进程之间温度依次上升，无法锁定完全一致硬件条件。结果不用于独立请求延迟或相同数学支持集的 apples-to-apples 比较。

## 五对象 Hot Graph GPU Event 原始样本

单位 µs。表中 All median 为本对象60条原始样本中位数，而非三个分轮 median 的数学平均。

| Object | Round1 | Round2 | Round3 | All median | max/min |
|---|---:|---:|---:|---:|---:|
| Index | 20.173 | 24.342 | 25.088 | **24.339** | **1.244** |
| Selection | 10.581 | 11.397 | 11.299 | **11.162** | **1.077** |
| Sparse Main | 177.661 | 193.640 | 193.741 | **188.550** | **1.091** |
| Full Joint | 205.005 | 244.736 | 244.787 | **229.069** | **1.194** |
| Dense Flash | 102.282 | 110.328 | 109.926 | **108.632** | **1.079** |

本次 `Joint / Dense = 2.109x`，`Main / Dense = 1.736x`（**这里是耗时比，不是加速倍数**），Dense 明显更快。实际有效 sparse support density `0.2214634120464325`（causal denominator）。Index+Selection 分进程 median之和仅 `35.501 µs`，Joint–Main median差为 `40.518 µs`，数量级相近，**不能当作严格可加分解**。对于 N1024，Main 占独立分段中位数合计约84.2%，是明显的主要成本；此时不能把 Joint 慢全归因于 Index/Selection。

对比之前 N4096/Ksel8 B0 的 Main `861.901 µs`、Joint `1356.427 µs`、Dense `1379.328 µs`：N×4，Dense 耗时×12.70，Main×4.57，Joint×5.92（两个单点的观察，不是渐近阶拟合）。Sparse 的实际 density 从 N1024 的 22.15% 降至 N4096 的 5.80%；本实验揭示了随 N 增大稀疏路径从明显劣势走向 Joint 与 Dense 近乎打平的趋势。**未验证同等数学语义或模型质量**。

## 不可忽略的组内跃迁与可解释性

- Index Round1 中位数 `20.173`，Round2 `24.342`，Round3 `25.088 µs`，max/min 1.244；虽然同轮相对集中，跨轮变化明显，不能标作稳定。
- Main Round1 前13条多为 `174–181µs`，末5条约 `213µs`，中间有 `267.78µs`尖峰；Round2前11条约 `188µs`，后段约 `208µs`；Round3末段也约 `209µs`。
- Joint Round1前15条约 `205µs`、末5条约 `252µs`；Round2与3也观察到短暂的多平台/阶跃切换，三轮 median `205/245/245µs`。这说明即使独立 CUDA Context、10秒自身预热，**GPU 工作状态仍有未建模变化**；不可无证据归因为特定频率/缓存、也不可静默删除样本。
- Dense Round1/2/3 median `102/110/110µs`，也存在约8%漂移，但 N1024 的 Joint 对 Dense 劣势约2.1倍远大于当前噪声，**不需为了证明劣势而强制跨运行复测**。

## 审查决策与下一步

1. **本次功能/Correctness/Graph/自动归档 PASS；性能作为探索性 scaling 数据 ACCEPT WITH TIMING CAVEAT**。不宣称严格稳态，也不自动重复本配置。
2. **下一步仅补 N4096/Ksel8 的 Index 与 Selection 两个独立对象**，使用同一 Harness：`bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh --n 4096 --k-sel 8 --objects index,selection`。原因：N4096 的 Main/Dense/Joint 已有 B0 180条独立证据，不应机械重复；补齐两段后可直接比较 N1024→4096 的分段增长。与 N4096 既有 B0 之间的跨运行数值仍是描述性关系。
3. 随后 Ksel32 的 N1024/N4096 分别单配置运行，再决定 N8192 的 Smoke-only（资源/编译/正确性）与正式计时。Stage C 的 TTGIR/PTX/NCU 归因在 Scaling 后单独开展；S05 Gate/Chapter Gate 不因本次 PASS 自动关闭。
4. 本地 S04 staged raw-run 与 `.vscode` 未被一键脚本纳入提交；勿重置用户工作现场。
