# P3-C04 S05 · Stage B N4096/Ksel32 五对象独立实验 Review（2026-11-13）

> 原始证据：`runs/p3_c04_s05_performance/stage_a_20261113_230137_isolated_hTyJQb/`。本次 GPU 执行源码 commit `4ebb53180006d81e1e5814fb6c3923846385fd9e`；本 Review 逐对象读取每份 `raw_samples.csv` 的60条样本，总计300条，同时核对 Correctness、Graph、Environment、执行记录和源码快照。Reviewer 不在远程 A4000 重新执行。

## 一、执行证据

- 命令 `--n 4096 --k-sel 32 --objects index,selection,main,joint,dense`。Index/Selection/Main/Joint/Dense 分别启动全新 Python/CUDA Context，各自捕获本对象 Graph、针对本对象连续预热10秒、三轮×20条 GPU Event 样本（每条10次 replay，除10得到摊销时间）。5个子进程返回0，总 Exit Code0；自动归档 Git 成功。
- Correctness：Index 独立6条 selected Query/Group BlockMax parity；Selection N4096×Hkv4 共16384条 Frozen parity + full-tensor metadata invariants；Main/Joint 9个 O/LSE selected-row spot；Dense Flash causal GQA 9 row spot，全部PASS。Graph nodes Index1 / Selection1 / Main1 / Joint3 / Dense1，sentinel/output reuse PASS。不是全N输出逐项比对，也不证明Dense和Sparse数学支持集相同。
- 主要源码快照 `benchmark_isolated.py`、`benchmark_isolated_suite.py`、`run_stage_a_and_push.sh` 与执行时commit blob一致；不修改 C03/C04 learner-owned kernels 或 Frozen Reference。
- A4000 SM86，PyTorch2.11+cu128，Triton3.6，CUDA runtime12.8；每轮前P2，显存时钟6500MHz，但SM时钟波动，GPU在五进程顺序执行中逐渐升温，未锁频、没有 Cold Cache 保证。

## 二、本次 N4096/K32 数据（Hot single-call Graph repeated replay 的 GPU Event 摊销时间，µs）

| Object | Round1 median | Round2 median | Round3 median | All60 median | round max/min |
|---|---:|---:|---:|---:|---:|
| Index | 333.210 | 317.574 | 331.213 | **327.614** | **1.049** |
| Selection | 442.458 | 440.730 | 440.672 | **440.829** | **1.004** |
| Main | 3052.733 | 3048.651 | 3057.971 | **3053.347** | **1.003** |
| Joint | 3886.080 | 3894.157 | 3912.653 | **3903.219** | **1.007** |
| Dense | 1431.296 | 1428.685 | 1455.397 | **1435.074** | **1.019** |

Index Round1/2/3 均有约267–300µs低平台到330–360µs高平台的组内变化（单点最大约404µs）；Selection开头一段≈403–423µs、随后≈440–445µs，偶有≈482µs尖峰；Dense个别偏快的轮首样本与高尖峰也存在。Main与Joint轮间median已较稳定，但所有现象如实保留，**不是严格锁频稳态证明**。对K32相比K8的约3倍差异足够用于探索性趋势；不需要重复整套运行。

## 三、Ksel8→32 对照（N4096）

| Object | K8 µs | K32 µs | K32/K8 |
|---|---:|---:|---:|
| Index | 326.030 | 327.614 | 1.005× |
| Selection | 125.429 | 440.829 | **3.515×** |
| Sparse Main | 861.901 | 3053.347 | **3.543×** |
| Full Joint | 1356.427 | 3903.219 | **2.877×** |
| Dense Flash | 1379.328 | 1435.074 | 1.040× |

- 有效因果支持密度：K8 `0.0579692461`（5.80%），K32 `0.2311447412`（23.11%），扩大约3.99×。K32每个Query最多读取512 tokens，K8最多128 tokens。K32下 Joint/Dense **耗时比=2.720×**，所以当前未经融合优化的K32链路未达到Dense性能。
- Index在数学计算上不依赖Ksel，K8→32计时基本不变；Selection/ Main 两者都显著增加成本，和N1024/K32时Selection仅1.4×的变化不同。不能仅靠两组点归因于Top-k寄存器/访存，Stage C如需要再做针对性IR/Profiler。
- Joint是直接捕获Index→Selection→Main的3 kernel Graph。分段独立进程中位数相加与Joint的数值不可当作严格耗时会计；此外Dense只返回O、Sparse另产生LSE且两者Support不同，非完全等价算子性能对比。

## 四、N×Ksel 四个已测配置综合

| N | Ksel | Density | Index µs | Selection µs | Main µs | Joint µs | Dense µs | Joint/Dense 耗时比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 22.15% | 24.339 | 11.162 | 188.550 | 229.069 | 108.632 | 2.109× |
| 1024 | 32 | 74.24% | 20.275 | 15.667 | 618.035 | 672.307 | 105.574 | 6.368× |
| 4096 | 8 | 5.80% | 326.030 | 125.429 | 861.901 | 1356.427 | 1379.328 | 0.983× |
| 4096 | 32 | 23.11% | 327.614 | 440.829 | 3053.347 | 3903.219 | 1435.074 | 2.720× |

这四组支持两个探索性解释：（a）固定Ksel时N增长，Sparse Main相对Dense的成本逐步改善；（b）固定N时Ksel增大，特别是Main的Gather/Attention工作量与Selection Top-k成本都会增长。**N4096/K8与Dense的1–2%小差距不宣称确定加速**，未测试质量/模型效果/独立请求端到端延迟，也不推断算法最优Ksel。

## 五、Review与下一任务

1. 本轮 **执行/Correctness/Graph PASS，Scaling数据接受（timing caveat）**；不用默认跨运行重复，不改算法/Kernel，不关闭S05或Chapter Gate。
2. 四个N1024/4096×K8/32配置已全部测完五对象；下一步先运行**N8192/Ksel8 Smoke-only**：只做每对象资源/正确性/Graph编译/捕获验证，不做10s预热或计时。
3. Smoke运行命令：
   ```bash
   bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
     --n 8192 --k-sel 8 \
     --objects index,selection,main,joint,dense \
     --smoke-only
   ```
   待原始日志与每进程 `resource_smoke`、Correctness、Graph审查通过后，由learner明确使用 `--acknowledge-large-n` 放行 N8192 的正式计时。Smoke PASS≠性能PASS，也不保证N8192/K32已安全。
4. 完成N8192/K8后再针对K32单独Smoke/Review；随后Stage C择重要瓶颈做TTGIR/PTX/NCU。C04 Chapter Gate pending。
