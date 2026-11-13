# P3-C04 S05 · Stage B N8192/Ksel32 正式 Benchmark Review（2026-11-13）

> **结论：原计划 N∈{1024,4096,8192} × Ksel∈{8,32} 六配置，五对象独立进程 GPU 探索性 Scaling 已全部完成。N8192/K32 的 Main/Joint 分别约6609.75/10078.26 µs，而 Dense 为5480.24 µs，Joint 耗时是 Dense 的1.839×。N8192/K8 的 Joint 则比 Dense 快约1.425×。Ksel 预算对端到端结果影响重大。Stage C TTGIR/PTX/必要NCU 与 learner-led 机制归因尚未完成，S05/C04 Gate **PENDING**。**

## 一、实际执行、证据与边界

- 本次原始目录：`runs/p3_c04_s05_performance/stage_a_20261113_233716_isolated_2PWfcN/`；实际 GPU 运行源码 SHA `c469bdc5b0ad5e05d7f316f3e6e91d5bc2e9ec3a`。正式命令 `--n 8192 --k-sel 32 --objects index,selection,main,joint,dense --acknowledge-large-n`，**不带**`--smoke-only`。五对象分别独立Python/CUDA Context、自身10秒Hot Graph预热；每对象3轮×20 Event样本，每样本为10次单逻辑调用Graph replay的GPU计时/10；共300条原始 `raw_samples.csv`。已直接审查所有300条样本与结果摘要。
- 外层 `exit_code=0`、五子进程 `returncode=0`；Index1、Selection1、Main1、Joint3、Dense1 CUDA Graph nodes，sentinel/output reuse PASS。N8192正确性范围：Index选定6条BlockMax、Selection全metadata invariants+6条独立选块行、Main/Joint9条O/LSE独立行、Dense9条causal GQA行，均PASS；**不是全量 Frozen Selection Reference、全N输出逐行检验、等支持集Sparse/Dense数值等价或模型质量验证**。
- 本次运行目录有独立命令、GPU环境、原始采样、正确性和源码快照；七份主要 Benchmark、Shell和learner-owned C03/C04源码与执行Git `c469bdc5` 完全一致。先前N8192/K32 Smoke `stage_a_20261113_232714_isolated_n3REWA` 已PASS并Review。正常正式计时被提前授权，不需重新运行。
- A4000 SM86；3轮各自GPU P2、显存时钟6500MHz，但SM时钟和温度变化、未硬锁频。测的是热状态固定地址单逻辑调用CUDA Graph连续重放的**摊销GPU Event时间**，不是独立在线请求延迟、吞吐上限或Cold-cache。

## 二、五对象 GPU 时间与稳定性 (µs)

| 对象 | Round1 median | Round2 median | Round3 median | All60 median | max/min |
|---|---:|---:|---:|---:|---:|
| Index | 1333.555 | 1333.094 | 1344.461 | **1340.672** | 1.00853 |
| Selection | 1897.216 | 1914.163 | 1948.467 | **1931.469** | 1.02701 |
| Sparse Main | 6558.352 | 6614.528 | 6625.229 | **6609.753** | 1.01020 |
| Full Joint | 10059.674 | 10096.016 | 10118.887 | **10078.259** | 1.00589 |
| Dense Flash | 5481.523 | 5497.080 | 5469.789 | **5480.243** | 1.00499 |

- 三轮中位数的相对偏差均在2.8%以下，**适合作为探索性成本证据**。原始样本仍含Index轮首约1075–1128µs偏快、部分尖峰；不剔除也不归因于未知GPU状态。GPU未锁频，不能声称严格稳态或在线服务延迟。
- `Joint/Dense=1.8390×` **是耗时比（越高越慢），不是加速**；`Dense/Joint=0.5438×`。本K32配置下即使Main-only也比Dense慢约20.6%（6609.75 vs5480.24µs），说明性能问题不能仅归结于额外Index/Selection。

## 三、N8192下Ksel8→32的成本与密度变化

| 对象 | K8 µs | K32 µs | K32/K8耗时 |
|---|---:|---:|---:|
| Index | 1344.717 | 1340.672 | 0.997× |
| Selection | 550.704 | 1931.469 | **3.507×** |
| Sparse Main | 1839.309 | 6609.753 | **3.594×** |
| Joint | 3834.862 | 10078.259 | **2.628×** |
| Dense | 5464.269 | 5480.243 | 1.003× |

- 实际因果支持密度由K8的`2.9202%`上升到K32的`11.9370%`（4.088×），K32有效Token对16023552（全因果134234112）。Main与Selection成本均显著增长，远大于Index的微小变化；**稀疏支持密度并不直接等于性能加速比**。
- Index逻辑上与Ksel无关，K8/K32相近，符合预期。独立进程各段中位数不宜机械相加解释Joint的真实内部重叠/调度/访存；严格完整链路用Joint自身计时。
- 理论 FLOPs 课堂题目尚待做：至少分别明确固定选择后的Main算术工作量上界`1/density`（忽略padding/额外搬运）以及Index近二次搜索、Selection Top-k和实现效率带来的完整Joint差异，不能把理想Main的FLOPs倍率直接叫作端到端理论加速。

## 四、Stage B六配置总表

| N | Ksel | 有效causal支持密度 | Index µs | Selection µs | Main µs | Joint µs | Dense µs | Joint/Dense耗时比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 22.15% | 24.339 | 11.162 | 188.550 | 229.069 | 108.632 | 2.109× |
| 1024 | 32 | 74.24% | 20.275 | 15.667 | 618.035 | 672.307 | 105.574 | 6.368× |
| 4096 | 8 | 5.80% | 326.030 | 125.429 | 861.901 | 1356.427 | 1379.328 | 0.983× |
| 4096 | 32 | 23.11% | 327.614 | 440.829 | 3053.347 | 3903.219 | 1435.074 | 2.720× |
| 8192 | 8 | 2.92% | 1344.717 | 550.704 | 1839.309 | 3834.862 | 5464.269 | 0.702× |
| 8192 | 32 | 11.94% | 1340.672 | 1931.469 | 6609.753 | 10078.259 | 5480.243 | 1.839× |

- 只有N8192/K8的Joint相对于Dense存在约29.8%的明显GPU执行成本优势（1.425×描述性加速）；N4096/K8约1.7%微小优势不能当作确定结论；其余Joint更慢。支持集不同、不含模型效果或训练质量。
- 在当前未融合/未专项优化实现中，Ksel32的Main工作量显著放大；当前数据提示分析Index二次搜索、Selection Top-k以及Main gather/CTA GQA利用效率，但**没有Profiling不能判定最终硬件瓶颈**。

## 五、交接给 Stage C

1. **Stage B六配置原计划执行与独立运行Review已完成**；不再重复固定配置、自动重复跨运行或扩大测试矩阵。
2. 下一次先课堂化计算理论 FLOPs 的三个层次：Dense causal、Sparse Main fixed selected support、Joint（Index+Selection+Main），注明Index BlockMax/Top-k属于不完全等价的算术与非FLOP成本；明确为何 `1/density` 不是整体理想加速；与实测表建立对照。**先讲清机制与符号，再决定采集什么IR/Profiler证据。**
3. Stage C只针对少量代表配置和最有价值的问题，查看TTGIR/PTX、register/shared、CTA/Warp、必要的NCU访存/瓶颈。 learner至少手动推导并解释一个真实机制；不做NCU全矩阵，不擅自优化learner-owned Kernel。
4. S05 Performance/Gate和C04 Chapter Gate**仍PENDING**。S04本地staged raw-run和`.vscode`保持独立，不自动提交。
