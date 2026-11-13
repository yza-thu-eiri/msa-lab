# P3-C04 S05 · N4096/Ksel8 Index + Selection 独立测量 Review（2026-11-13）

> 这是 Stage B 分段成本补全，不是 Kernel 优化、Stage C 或 Chapter Gate PASS。证据目录：`runs/p3_c04_s05_performance/stage_a_20261113_223740_isolated_rfcHWj/`；执行源码 `89d3ba8e7ea682481abbc63c71b6513ad63a2f29`。导师核对两份 CSV 全部 **120** 条原始样本、Correctness、Graph、Manifest、环境、SHA 与源码快照，并结合历史 N1024/K8 五对象及 N4096/K8 B0 三对象数据，仅做描述性比较，未执行 GPU。

## 一、执行和正确性

- 本次仅 `--n 4096 --k-sel 8 --objects index,selection`；Index、Selection 各独立 Python/CUDA Context、自己预热 10s、Graph 单逻辑调用重复执行。外层 `exit_code=0`，两个子进程均 returncode0；`raw_samples.csv` 各 60 条，3轮×20 Event samples，每个 Event 样本为10次 Graph replay 的摊销 GPU 时间。
- Index 独立选定 Query-row/Group BlockMax 校验（q0/2048/4095，hkv0/3）PASS；Selection N4096 全 `16384` 行 Frozen parity、metadata invariants PASS；两个 Graph node_count=1，sentinel PASS、output reuse same_address。执行源码快照 `benchmark_isolated.py`、`benchmark_isolated_suite.py`、`run_stage_a_and_push.sh` 与执行 Commit 对齐。仅新增本轮 raw-run，未碰 learner-owned Kernels/冻结 Reference。
- RTX A4000 SM86、Torch2.11+cu128、Triton3.6；轮起始 P2、显存6500MHz；Index SM Clock 1740/1380/1410MHz，Selection 1875/1755/1710MHz，GPU 状态并未锁频。外层状态从 P8 28°C 到 P0 55°C（snapshot），不等同测量窗口内部温度轨迹。

## 二、本次原始样本按轮复核

单位 µs；`All60 median` 是60条原始 Event 样本的中位数（Event每样本10次 Graph replay 并除以10）。

| Object | Round1 median | Round2 median | Round3 median | All60 median | Round max/min |
|---|---:|---:|---:|---:|---:|
| Index | 330.843 | 303.757 | 326.030 | **326.030** | **1.089** |
| Selection | 122.840 | 125.440 | 126.874 | **125.429** | **1.033** |

- Index 的三轮存在约8.9%轮间差异；Round1前9条多处约266–276µs，随后多个样本330–349µs，并有单点403.46µs；Round2前10条多为286–298µs，后段339–345µs；Round3同样有多个283–284、326、350µs区间及单点406.12µs。**组内阶跃仍存在，不称严格稳态，也不静默过滤**。
- Selection 各轮主要围绕123/125/127µs，Round3存在167.63µs尖峰，三轮中位数较接近。无需因为一条尖峰自动重跑完整 Suite。

## 三、Ksel8 Scaling 完整五对象成本表

把 N1024/K8 五对象已审查数据和 N4096/K8 的 B0 Main/Joint/Dense 及本次 Index/Selection 连接，得到**分别独立进程、不同时间运行的描述性中位数**：

| Object | N1024/K8 µs | N4096/K8 µs | N×4 耗时变化 |
|---|---:|---:|---:|
| Index | 24.339 | **326.030** | **13.40×** |
| Selection | 11.162 | **125.429** | **11.24×** |
| Sparse Main | 188.550 | 861.901 | 4.57× |
| Full Joint | 229.069 | 1356.427 | 5.92× |
| Dense Flash | 108.632 | 1379.328 | 12.70× |

- Index 和 Selection 均随 N 增长得比 Main 更快。Ksel 不变时，Index 搜索仍按当前 Kernel 全范围 Query×Key 分块，近似二次工作量；Selection 每个 Query 处理的候选 Block 数 Nb 随 N 增大，Top-k 实际效率需 Stage C 验证。不能仅凭两个点拟合真实复杂度或宣称瓶颈机制已证实。
- N1024 单独分段 `Index+Selection≈35.50µs`，N4096≈`451.46µs`；分段成本在三段相加中的描述性比例由约15.8%升至34.4%。N4096直接测 Joint–Main≈494.53µs；三段单独中位数之和1313.36µs，与 Joint1356.43µs差约43.07µs，**跨进程中位数不可当作可加的严谨成本会计**。
- N1024 Joint/Dense 耗时比约2.109（Sparse 慢），N4096 Joint/Dense≈0.983（几乎持平，1–2%小差别不足以声称确定收益）。实际有效 Support Density 从 N1024的22.146%降至N4096的5.797%。数学支持集不同，不表示算法质量/准确率获得证明。

## 四、Review 决策

1. **本轮 Correctness/Graph/Git archive PASS；Index/Selection 数据接受为探索性 Scaling 基线，附 Index 阶跃和频率波动 caveat。** 不追加默认跨运行重复，不再重测 N4096/K8 五对象。
2. Ksel8 的 N1024 和 N4096 五对象成本信息已齐，可以执行同一统一 Harness 的 **N1024/Ksel32 五对象**，再执行 N4096/Ksel32 五对象；先观察 Ksel 增大如何改变选块密度、Selection、Main、Joint，不在 Stage B 调优 Kernel。
3. N8192/K8、K32 必须先 `--smoke-only` 的正确性、Graph、编译资源预检和人工 Review，再显式 `--acknowledge-large-n`；Stage C 才对关键瓶颈做 TTGIR/PTX/NCU。S05/C04 Chapter Gate pending。

下一条本地命令：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 1024 --k-sel 32 \
  --objects index,selection,main,joint,dense
```
