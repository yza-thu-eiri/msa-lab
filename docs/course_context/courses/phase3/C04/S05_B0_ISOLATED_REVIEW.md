# P3-C04 S05 · B0 参数化单对象基准首次实测 Review（2026-11-13）

**证据唯一入口**：`runs/p3_c04_s05_performance/stage_a_20261113_220228_isolated_9yzrZM/`；run 执行源码 commit `4b97fce92a6efd59b65911e4470532a904378508`，该目录由 GitHub `learn/phase3` 新增归档（与该源码 commit 相比只有 42 个本次证据文件）。本 Review 使用 3 个 `raw_samples.csv` 的各60条样本重算，并查看 summary、manifest、stdout、correctness、环境和源码快照；未在导师侧运行 GPU。

## 一、执行证据

- 外层 `exit_code=0`，`child_exit_codes.json` 三独立进程 Main/Dense/Joint 均为 `returncode=0`，`EXECUTION_PASS_PERFORMANCE_UNREVIEWED`；自动归档流程成功、没有包含 `.vscode`、本地 S04 staged raw-run 或修改 Kernel/Reference。源码快照的 `benchmark_isolated.py`、`benchmark_isolated_suite.py` 与 `run_stage_a_and_push.sh` 与执行 commit 的 blob 对齐。
- 三个进程分别生成新 Input/State、Capture 自己的 Graph 并进行自身 10s Graph prewarm（11392 / 7168 / 7296 graph launches），三轮各20个 Event样本、每样本10次 replay；总180条完整原始数据。
- Main 的 Index selected row 检查、Selection 全量 Frozen parity (`16384` rows) 与 Sparse Main O/LSE selected 9-row PASS；Dense causal GQA selected9 rows PASS；Joint 同类检查 PASS。Graph node/sentinel：Main1、Dense1、Joint3 均PASS；这不等于每个 Graph Replay 对全量张量数值逐次验证。
- 测量窗口：RTX A4000 SM86, Torch2.11+cu128、Triton3.6、CUDA runtime12.8。环境 before GPU idle P8、after 65°C P0，但每轮开始各对象均为 P2、显存6500MHz；SM时钟有明显变化，故不声称锁频。

## 二、原始样本分轮重算：N4096/Ksel8，Hot 单逻辑调用 Graph 连续重放

单位 µs，数字为**每 Event 区间10次 replay 后摊销**，不是独立请求的时延：

| 对象 | Round1 median | Round2 median | Round3 median | All 60 median | round max/min |
|---|---:|---:|---:|---:|---:|
| Main | 875.059 | 862.106 | 853.811 | **861.901** | **1.02489** |
| Dense | 1384.397 | 1377.536 | 1381.774 | **1379.328** | **1.00498** |
| Joint | 1346.538 | 1356.427 | 1370.931 | **1356.427** | **1.01812** |

Main 相对 Dense `dense/main=1.6003`，Joint 相对 Dense `dense/joint=1.01688`；仅为**不同 Python 进程间的描述性比较**。数据不支持声称 1.7% 的 Joint 稳态加速具有统计或部署上的确定性。Main/Joint 实际有效 Support Density `0.05796924605965614`（对 causal denominator）。

## 三、轮首短时异常仍应原样记录

- Main Round1 首3 Event 样本 `703.57,703.90,738.41 µs`，之后多数约860–930 µs；Round2 首4 Event `750.08,768.92,799.42,798.82 µs` 后多数约862–877 µs；Round3 前3个约821 µs，之后约854 µs。
- Dense 三轮首样本 `1174.94,1186.41,1157.61 µs`，低于相应中位数约1378–1384 µs。Joint 三轮首样本 `1121.05,1151.15,1120.97 µs`，低于相应中位数约1347–1371 µs。**在每对象10s Graph预热后仍出现组首偏快瞬态**，底层机制未知，不能无证据归因为GPU Clock、Cache 或事件机制。
- 此轮中位数间稳定性较前期18-unit混测显著改善；不得事后静默丢掉轮首样本，也不以其存在要求整个实验无穷重跑。若 Stage B 某点对小于2–3% 差异作强因果解释，需要单独针对测量状态做进一步控制；否则按探索性基线留存原始样本即可。

## 四、结论与下一轮

- **B0 代码/正确性/归档链路 PASS；可接受为 N4096/K8 的单对象探索性性能基线。** 性能数字已可用于 Stage B 扩大配置、寻找趋势，而非用于认证1–2%的端到端优势。正式 S05/C04 Chapter Gate 仍 PENDING。
- 按 learner 已批准的逻辑：**不设强制 B0-R 跨运行重复，也不继续重做 N4096**。下一轮可用同一套 Harness **只跑 N1024/K8，objects=index,selection,main,joint,dense**；比对每个单独进程的稳态和成本。Stage B 以每次一配置执行，review 后再升 Ksel32，N8192 仍需 smoke-only + 书面审查。
- 历史本地 S04 staged raw-run 和 `.vscode` 仍由 learner 自行管理；一键 Runner 没有自动提交它们。

> 此 Review 为导师审查结论，不代表已经实际运行 Stage B。
