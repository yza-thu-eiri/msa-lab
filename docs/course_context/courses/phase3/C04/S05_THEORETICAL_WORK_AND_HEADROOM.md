# P3-C04 S05 · 六组 Benchmark 的理论工作量、理想算术倍率与剩余优化空间

> **2026-11-13 · Stage B 收口后的模型/数据对照。** 本报告从 learner-owned Index/Selection/Sparse Main 的实际源码、S05 Host 几何、六次实验真实Metadata统计与单对象Hot Graph GPU Event中位数独立推导。**算术量倍率不是端到端 GPU 性能上限、不是预测未来优化的实际加速倍数。** 正式阶段状态仍为Stage C `ready_not_active`；本报告只是理论与实测分析，不自动优化Kernel或关闭C04 Chapter Gate。

## 0. 如何复算，证据在哪里

- 纯Python标准库、**不启动GPU**的检查程序：[theory_cost_model.py](../../../../../runs/p3_c04_s05_performance/theory_cost_model.py)。从仓库根目录运行 `python runs/p3_c04_s05_performance/theory_cost_model.py`；或加 `--format csv` 输出完整29列，可与提交的 [THEORY_COST_SIX_CASES.csv](../../../../../runs/p3_c04_s05_performance/THEORY_COST_SIX_CASES.csv) 比对。脚本逐一读取真实 `results/{object}/manifest.json`、`summary.json`、`results/joint/correctness.json`，校验 `N/Ksel`、Graph、60条样本计数、真实统计的整数Token-pairs与独立组合公式一致；不重跑Benchmark。
- 主要源码：[Index](../../../../../runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py) 的 `index_blockmax_kernel`；[Selection](../../../../../runs/p3_c03_selection_learner/selection_experiment.py) 的 `selection_kernel`；[Sparse Main](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) 的 `sparse_main_forward_kernel`；[benchmark_stage_a.py](../../../../../runs/p3_c04_s05_performance/benchmark_stage_a.py) 的 `StageACase`、`launch_*`、`effective_support_statistics`；[benchmark_isolated.py](../../../../../runs/p3_c04_s05_performance/benchmark_isolated.py) 的测量口径。
- 六组原始实验根目录均在 `runs/p3_c04_s05_performance/`：
  - N1024/K8：`stage_a_20261113_222720_isolated_EOSO5r`
  - N1024/K32：`stage_a_20261113_225207_isolated_VxSQhB`
  - N4096/K8：Main/Joint/Dense来自 `stage_a_20261113_220228_isolated_9yzrZM`；Index/Selection来自 `stage_a_20261113_223740_isolated_rfcHWj`；**不能为整齐表格擅自重测、假装五者来自同一进程**
  - N4096/K32：`stage_a_20261113_230137_isolated_hTyJQb`
  - N8192/K8：`stage_a_20261113_231843_isolated_zsMGin`
  - N8192/K32：`stage_a_20261113_233716_isolated_2PWfcN`
- [B8 Review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md)有六配置耗时和完整实验验收边界。此处固定几何 `B=1, Hq=32, Hkv=4, G=8, Dmain=64, Didx=32, block_size=16, Index BLOCK_M=16, BLOCK_K=64, Main BLOCK_M=16, BLOCK_N=16`。输入均为FP16，Index Midx为FP32。约定 **1 FMA=2 FLOPs**；下表仅 QK/PV 或 Index QK 的点积 FLOPs，**不含**softmax(exp/max/sum)、缩放、LSE、Top-k比较排序、地址运算、存取/Launch。
  
## 1. 三个必须严格分开的 FLOPs 口径

记 `Nb=N/16`，`P=N(N+1)/2` 为每个Head的全因果有效(Q,K)Token-pairs，`E` 为实验中实际 `effective_support_tokens_sum`，其统计已**包括全部 B×N×Hkv 但不包括 G=8 的 Query Head复制**。因此真实支持密度是 `ρ=E/(B·Hkv·P)`，**分母不是N²、不是每row密度平均值**。

### A. Dense causal Attention 有效算术

每个有效Token-pair：QK点积 `2D` FLOPs，PV加权累积 `2D` FLOPs，即 `4D`；共有 `B×Hq×P` pairs：

```text
F_dense = 4 × B × Hq × Dmain × N(N+1)/2
        = 4096 × N(N+1)  (当前几何)
```

这是**Dense理想有效QK/PV工作量**。Flash SDPA内部按Tile执行、可能多算对角Masked区域，不能由此推出实际FP16 Tensor Core指令条数或真实DRAM访存。

### B. Sparse Main：有效算术量 vs 当前Kernel名义Dot工作量

**有效算法工作量**（只对实际causal selected Token执行数学运算）：

```text
F_main_useful = 4 × G × Dmain × E = 2048 × E
F_dense / F_main_useful = 1/ρ
```

所以`1/ρ`**仅仅是Sparse Main有用QK/PV算术量的理想倍率**，它既不包含Index/Selection，也不代表其实际Kernel/Fused Joint的加速比。

**当前实现的更贴近Kernel的名义Dot工作量**：源码一个CTA固定 `(b,q,hkv)`；每条记录的valid selected block执行两次 `tl.dot`（QK、PV），两次的shape均含 `BLOCK_M=16, BLOCK_N=16, D=64`。虽然逻辑 G=8个有效Query Heads，`BLOCK_M=16`另有8行Padding；local block的部分未来Token也进入Dot Tile后再mask。

```text
S = 16,  K = Ksel,  Nb = N/16
A = Σ[j=0..Nb-1] min(K,j+1) = K×Nb - K×(K-1)/2
selected_block_loops = B×Hkv×S×A
E_expected = B×Hkv×[S²×A − S(S−1)/2×Nb]
F_main_tiled = selected_block_loops × [4×BLOCK_M×BLOCK_N×Dmain]
             = selected_block_loops × 65,536  FLOPs
```

这组整数 `E_expected` 已与六份**真实GPU Metadata**中 `E` 逐组精确相等。每轮选择的Block ID可能不同，但本实验所有可见Block的Index分数有限、local必选、一个数学Block对应16个Query，所以单个Query的 `valid_count=min(K,j+1)`；被选的非local块都完整causal可见。**不能将此特定配置的组合公式外推到非规则Tail/稀疏无效块/其它block_size。**

`F_main_tiled/F_main_useful≈2.03–2.13`：其中主要是**16行Dot Tile对应8个有效Head造成约2×**，其次是local block内无效的未来Token计算。它是源码Tile层面的名义工作量，**不是NVIDIA硬件实际执行的FLOP计数**；是否由编译器优化部分操作，需要Stage C TTGIR/PTX核验。

### C. Index：它当前确实执行完整 N×N 的Dot工作

Index Grid为 `(N/16, N/64, B×Hkv)`；每CTA运行 `tl.dot([16,32],[32,64])` 后**才**进行因果Mask和BlockMax。即使Query/Key Tile全位于未来，它也先计算点积：

```text
index_ctas = B×Hkv×(N/16)×(N/64)
F_index_full = 2×B×Hkv×Didx×N² = 256×N²  FLOPs
F_index_causal_hypothetical = 2×B×Hkv×Didx×N(N+1)/2
```

`F_index_full`是**当前源码的名义Dot工作量**，不是只算因果区的理想Index数。约一半Dot分量属于后续被Mask丢弃的future scores；理论上可以讨论跳过完全future tile，但这**不是现有Kernel做过的优化**，边界tile/Mask与实际编译机制需要另外验证。BlockMax `tl.max`是比较规约，不包含在点积FLOPs中。

### D. Selection不是零成本：不能给它强行定义一个“精确FLOPs”

Selection每个CTA处理16 Query行、候选宽度 `Nb`；前K个Local数学Block走fast-path；其它每CTA执行 `K` 次 `tl.argmax([16,Nb], tie_break_left=True)`、每次winner排除、最后对 `[16,K]` `tl.sort` canonicalization。它主要做comparison、index update、排序及Midx访存，而非Tensor Core浮点点积。

为了**给规模一个可算、可复核但非指令精确的代理指标**，取一行每次ArgMax在Nb个候选上的规约约需 `Nb−1` pairwise comparisons：

```text
heavy_Selection_CTAs = B×Hkv×(Nb−K)
Selection_argmax_cmp_proxy = heavy_CTAs×16×K×(Nb−1)
```

不包含argmax tie处理、winner排除中的更新比较、最终sort、fast-path以及编译后的Warp规约细节。这个数**不是浮点FLOPs也不是精确GPU指令计数**，不能直接与Dense FLOPs相加计算真实“整个Joint算术量”。

## 2. 六个Case的 **全部理论QK/PV / Index Dot工作量**

单位 **GFLOPs（十亿浮点运算）**，按上面FMA=2 FLOPs、FP16矩阵乘加名义工作量计。每组实际effective support的精确整数见脚本和CSV。

| N | Ksel | 支持密度 | Dense causal有效 | Index全N² Dot | Main有效Dot | Main当前Tile Dot | Joint当前名义Dot合计 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 22.15% | 4.299 | 0.268 | 0.952 | 2.030 | **2.298** |
| 1024 | 32 | 74.24% | 4.299 | 0.268 | 3.192 | 6.510 | **6.778** |
| 4096 | 8 | 5.80% | 68.736 | 4.295 | 3.985 | 8.472 | **12.767** |
| 4096 | 32 | 23.11% | 68.736 | 4.295 | 15.888 | 32.279 | **36.574** |
| 8192 | 8 | 2.92% | 274.911 | 17.180 | 8.028 | 17.062 | **34.242** |
| 8192 | 32 | 11.94% | 274.911 | 17.180 | 32.816 | 66.639 | **83.819** |

**Joint当前名义Dot = Index全N² Dot + Main当前Tile Dot**；**尚未包含Selection**，也不包括Index BlockMax和Main Softmax、LSE等大量非Dot工作，故并非精确总操作量。这张表要与后面的耗时表同时读。

## 3. 六个Case的“理论算术倍率 vs 实测加速比”

全部倍率取 `Dense / Sparse`，**大于1表示稀疏较省算术量/较快；小于1表示更费算术量/较慢**。

- 列A **`1/ρ`**：Dense有效QK/PV ÷ Main有效QK/PV。只表示理想Main有用算术量；不包括全链路。
- 列B **Joint有效算术口径**：Dense有效Dot ÷ (当前Index全N²Dot + Main真正有效Dot)。已纳入Index但假装Main没有Padding，也**完全忽略Selection与其他操作**。
- 列C **Joint当前Tile Dot口径**：Dense有效Dot ÷ (Index全N²Dot + Main实际循环与Tile的名义Dot)。这是最适合与当前源码对照的**等算术吞吐率假设下倍率**；它仍然**不是实际/理论性能上限**。
- 列D：真实的 `Dense Flash GPU Event median / Full Joint median`。

| N | Ksel | A. Main有效算术倍率 | B. Joint有效算术口径 | C. Joint当前Tile Dot口径 | D. Full Joint实测加速 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | **4.52×** | 3.52× | **1.87×** | **0.474×** |
| 1024 | 32 | **1.35×** | 1.24× | **0.63×** | **0.157×** |
| 4096 | 8 | **17.25×** | 8.30× | **5.38×** | **1.017×** |
| 4096 | 32 | **4.33×** | 3.41× | **1.88×** | **0.368×** |
| 8192 | 8 | **34.24×** | 10.91× | **8.03×** | **1.425×** |
| 8192 | 32 | **8.38×** | 5.50× | **3.28×** | **0.544×** |

这里不应该计算 `C/D` 后说“还有恰好5倍优化空间”，因为C假设相同算术吞吐效率且Selection/Softmax/Gather/访存成本忽略，而D反映真实未锁频条件下不同算法的GPU运行时间。这个差额是**性能机制需要解释的落差**，不是已证明可实现的倍数。

## 4. 用到的实际执行数量（不是FLOPs）

| N | K | Index CTA | Main CTA | Main累计Selected Block循环 | Selection重Top-k CTA | ArgMax pairwise比较代理 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 4,096 | 4,096 | 30,976 | 224 | 1.81M |
| 1024 | 32 | 4,096 | 4,096 | 99,328 | 128 | 4.13M |
| 4096 | 8 | 65,536 | 16,384 | 129,280 | 992 | 32.38M |
| 4096 | 32 | 65,536 | 16,384 | 492,544 | 896 | 116.98M |
| 8192 | 8 | **262,144** | **32,768** | **260,352** | **2,016** | **131.86M** |
| 8192 | 32 | **262,144** | **32,768** | **1,016,832** | **1,920** | **502.33M** |

- `Index CTA`随N²增长且原程序没有跳过future-onlyDot；`Main CTA`随N线性增长，但每个CTA遍历K个selected blocks。两者尽管都是理论上的Tensor Core Dot，却具有不同的CTA粒度、数据布局和访存重用条件。
- Selection的`tl.argmax`每一轮要重新规约全 `[16,Nb]` 工作矩阵；K32的比较代理非常高。**这些在“Joint名义Dot”列中是零**，但GPU时间可能很高。
- Main 每个被选block读K/V Tile，地址随metadata跳跃、per-query CTA之间有重复数据；Index的Q/K Tile会被不同key/query tile重复加载。**以上是源码请求的工作模式，不能将每次tl.load的字节相加直接当真实DRAM流量**：L1/L2缓存和Graph地址重放会改变物理访问。

## 5. 与真实A4000计时对照，回答“还有多少空间”

| N | Ksel | Index µs | Selection µs | Main µs | Joint µs | Dense µs | Joint/Dense耗时比 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 8 | 24.3 | 11.2 | 188.6 | 229.1 | 108.6 | **2.11×** |
| 1024 | 32 | 20.3 | 15.7 | 618.0 | 672.3 | 105.6 | **6.37×** |
| 4096 | 8 | 326.0 | 125.4 | 861.9 | 1356.4 | 1379.3 | **0.98×** |
| 4096 | 32 | 327.6 | 440.8 | 3053.3 | 3903.2 | 1435.1 | **2.72×** |
| 8192 | 8 | 1344.7 | 550.7 | 1839.3 | 3834.9 | 5464.3 | **0.70×** |
| 8192 | 32 | 1340.7 | 1931.5 | 6609.8 | 10078.3 | 5480.2 | **1.84×** |

**N8192/K8，性能正例：**
- Dense有效Dot **274.91 GF**；Sparse Main有效Dot仅 **8.03 GF**（34.24×），但当前Main名义Tile Dot **17.06 GF**（有效算术2.125×）；Index另有 **17.18 GF**；Index+Main名义Dot **34.24 GF**，等算术吞吐率参考倍率 **8.03×**，实测完整Joint只有 **1.425×**。
- Index与Main的名义Dot几乎各占一半，Selection还需约 **1.32亿** ArgMax比较代理；这些是可解释落差的重要来源。
- 当前Main-only实测约 **1.839ms**、Dense **5.464ms**（约**2.97×**）。即便幻想“Index/Selection瞬间免费”、**完全不优化Main**，所能参照的也是当前 Main-only 的约2.97×，而不是 `1/ρ=34.24×`。此处来自不同独立进程，不是直接的真实可达到部署上限。
- 若只把Main的当前Tile Dot从17.06 GF压到8.03 GF，而Index仍是17.18 GF，则整体**名义Dot**从34.24 GF降至25.21 GF，理想同吞吐率参考倍率由8.03×变为10.91×；**不意味着真实GPU时间也能得到对应改善**。再假想只算因果Index Dot约8.591 GF，则Index+Main有效Dot约16.619 GF，对Dense理论比例16.54×，但仍未算Selection，且不是已实现/已证明可达到的上界。
- **下一阶段性能研究真正要问的是：Index大量CTA为何只得到有限吞吐、Main的8→16 Head Tile填充和Gather访存带来多少硬件浪费，以及Selection在ArgMax上的执行代价多大。** 必须看真实IR/计数器区分。

**N8192/K32，性能反例：**
- 稀疏支持密度虽仅11.94%、Main有效算术理想倍率8.38×，但当前Main名义Tile Dot达 **66.64 GF**，Index另17.18 GF，Selection估算有**5.02亿** ArgMax比较代理。等吞吐率Joint名义Dot参考倍率3.28×，实测却只有**0.544×**。
- 当前Main-only实测**6.610ms**，已慢于Dense的**5.480ms**；所以即使Index/Selection全部免费，**保持Main原样也不能在本配置超越Dense**。必须优化Main本身或降低/调整选择预算，才可能改变完整链路的竞争力。
- 当前Joint **10.078ms**，要达到Dense的5.480ms，完整链路必须总计降低约**4.598ms / 45.6%**（在当前测量口径下的差距）；这仅是**性能目标**，不是已经找到的可执行优化措施。

**共同的不可跨越推论边界：**
1. `1/ρ` 是逻辑稀疏主计算QK/PV的算术比例；`F_dense/(F_index+F_main_tiled)` 是近似Kernel Dot工作量比例；两者都不是GPU性能的物理上界，更不是“应该测到”的速度。SM时钟、Tensor Core占用、DRAM/L2、Warp occupancy、Launch等影响实际时长。
2. 当前Selection比较规约、Index BlockMax、Softmax、LSE、metadata、分组Gather等未纳入点积GF。**算术倍率高但实际低不一定意味着Kernel错误**；也不能将未知部分全部归咎于“索引太烂”。
3. Dense只输出O，Sparse还输出LSE；**数学支持集合不同，速度数据不证明相同输出质量或模型准确率**。不做模型质量推断。
4. 所有分段来自独立进程，不能把三段中位数强行相加当作严谨Joint耗时；必须用直接实测Joint作完整链路时间。原始样本存在少量瞬态，未锁频，但N8192/K8与K32的差别远大于这些噪声。

## 6. Stage C 最小学习/分析建议（暂不自动执行）

**第一步：learner手动核算N8192/K8一行**：从`Nb=512, K=8`算出`A=4068`、`selected_block_loops=260352`、`E=3919872`、`F_index_full=17.180GF`、`F_main_tiled=17.062GF`，解释为什么Main有效算术8.028GF却要发出约17.062GF的名义Dot Tile。再用K32对应整数解释性能反例。

**第二步：只选一个最重要的假设**，而不是立即堆NCU实验矩阵。优先候选：`N8192/K8` Index `262144 CTA + 全未来Dot` 的真实TTGIR/PTX/资源；或 `N8192/K32` Main 16行Tile仅8行有效、长Selected Block loop及Gather。选择由Learner决定。只取一个极小定向样本，核对寄存器/Shared Memory/CTA/Warp和真实编译情况，确有未决瓶颈时再做NCU。
  
**Stage B已完成；此分析不关闭S05/C04 Chapter Gate、不修改任何learner-owned Kernel。**
