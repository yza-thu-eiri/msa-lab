# P3-C04 S05 · Stage B 执行审计与 Stage C 机制候选（2026-11-13）

> **状态更新（2026-11-13）：Stage B六配置五对象GPU Benchmark均已完成Review，原B0/Stage B逐级放行清单是历史执行计划、不要重复。** 结果以 [B8六配置Review](S05_B8_N8192_K32_BENCHMARK_REVIEW.md) 为准；当前只推进Stage C的理论FLOPs解释和定向IR/资源证据。C04 Chapter Gate仍未关闭。
>
> 来源：本章 `TASK.md` Chapter Gate、`task_plan.md`、`S05_BENCHMARK_DESIGN.md` 和真实 `benchmark_stage_a.py`、Index/Selection/Sparse Main kernel 的张量与 Grid 合同。Stage A 原始诊断在 `S05_STAGE_A_*_REVIEW.md`。唯一新入口参见 [ISOLATED_BENCHMARK_PROTOCOL](../../../../../runs/p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。

## 1. 为什么先停在 N4096 单对象基线

Stage A 18-unit 混合采样已验证正确性和 Graph 实际执行，但出现 P-state 升频、组顺序依赖以及 Dense Normal 的组内时延阶跃；这不只是 prewarm 时长问题。learner 明确要求改变实验次序：

**单配置、单对象独立进程测量 → 看本配置内三轮稳定性 → 直接复用同一 Harness 逐级扫描 N/Ksel → 最后只对重要现象定向 Profiling。** 不设置跨运行重复作为常规必经 Gate；仅异常/小差异关键结论时触发。

此前 ABBA/BAAB 是比较实验而非基础基线，保留为可选后续对照，**不自动执行**。

### 历史 S05-B0 放行清单（已执行，不再作为当前任务）

- [ ] 本地先 `git pull --ff-only origin learn/phase3`，`bash -n` 检查两份 Shell，`python -m py_compile` 检查新 Python 脚本；静态失败不跑 GPU。远端只完成源代码准备，尚未 GPU 复核。
- [ ] 首次用 **一条命令** `bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh`，默认 N4096/Ksel8 的 Main、Dense、Joint 独立进程；自动只归档本轮 run。
- [ ] 审查各进程的 `correctness.json`、Graph sentinel、`manifest.json`、`summary.json`、3×20 raw samples、GPU P-state/Clock、`child_exit_codes.json`、exit status/source SHA。**不要立刻拼三个 pooled medians 宣称定量加速。**
- [ ] 若本配置各对象正确且轮内/轮间表现可解释，则**接受单次配置并推进 Stage B 下一配置**；无需默认跨运行重复。失败只针对异常对象定位；重大结论/与噪声相近的差异可另行选择性重复。

## 2. Stage B 规模扫描：逐级放行而非一口气跑完

原课程合同：`N = {1024,4096,8192}` × `Ksel = {8,32}`，B1/Hq32/Hkv4/G8/Dmain64/Didx32/FP16/block_size16；每组记录 Main、Dense、Joint、Index、Selection，真实 support density 与计时边界。**参数化 Host 已实现**：`run_stage_a_and_push.sh [--n N --k-sel K --objects index,selection,main,joint,dense]`，每次只运行一个配置，不自动跨 N/Ksel 循环。默认 n4096/k8 的 Main/Dense/Joint；选定 Stage B 配置时可显式增加 Index/Selection 独立进程。此参数化 Host **已完成六配置 GPU 实测并Review**；原 B0 Review 是当时的逐级放行条件，现已经履行。N8192 计时强制先以 `--smoke-only` 独立验证并人工审查，再显式给出 `--acknowledge-large-n`；不能自动全配置运行。

| 拟执行顺序 | 配置 | 主问题 | 放行条件 |
|---|---|---|---|
| B1 | N1024, Ksel8；N4096, Ksel8 | N 增加后 Index/Joint 与 Dense 如何增长；复核已有基线 | B0 单对象测试原始样本可信 |
| B2 | N1024, Ksel32；N4096, Ksel32 | Ksel 从 8→32，Main 与 Selection 成本怎样变化 | 新 Ksel32 的 metadata/selected-row correctness + CUDA Graph Replay 确认 |
| B3 | N8192, Ksel8 | 大 N 的 Index O(N²) 开销与 A4000 资源是否可承受 | 先单独编译/分配/少量 correctness/resource smoke，不能直接全矩阵 |
| B4 | N8192, Ksel32 | 大 N × 大 Ksel 对 Selection、Main 和 Joint 的压力 | B3 smoke 及 B2 K32 correctness 均通过 |

**Index 和 Selection 分段费用要各自在独立 GPU 进程取样**，不能从不同状态下的单独中位数相加替代真实 Joint。Joint 本身必须始终作为端到端主指标。Dense 的输出仅 O，Sparse 的 O+LSE 不等工作量，应在所有性能表保留语义边界。

### N8192 的静态资源预警

按目前真实实现：`Midx: FP32[B,N,Hkv,ceil(N/16)]`，`Index grid=(ceil(N/16),ceil(N/64),B*Hkv)`；Selection 的 `BLOCK_NB=next_power_of_2(ceil(N/16))`，带 top-k 迭代；Main 每 (b,q,hkv) CTA 遍历合法 Ksel。B=1/Hkv=4 时：

| N | Nb | Midx 容量 | Index CTA 数量 | Selection BLOCK_NB |
|---:|---:|---:|---:|---:|
| 1024 | 64 | 1 MiB | 4096 | 64 |
| 4096 | 256 | 16 MiB | 65536 | 256 |
| 8192 | 512 | 64 MiB | 262144 | 512 |

这些数字是 **shape/grid 静态计算，不是显卡运行结果**。64 MiB Midx 本身并不意味着 A4000 16GB 必然 OOM；更应注意 Index 的 262144 个 CTA、Selection 的大候选轴与 Ksel32 编译/寄存器开销及 Reference 工作时间。N8192 禁止在全流程压力测试前用 Python 透明 Reference 全 Query 穷举：优先有限独立 selected-row/metadata spot，并保留 N1024 完整 Frozen 语义基线；如编译、资源、校验失败，原样记录并停止，不擅自降低容差或更换后端。

**有效稀疏度**必须逐 Case 真实计算；固定 Ksel 随 N 增长密度自然变化，不能将“更稀疏带来的更少算量”与“Kernel 实现效率提升”混成一个结论。若曲线无法分辨，才增加少量近似固定支持密度的对照。

## 3. Stage C：只对有价值的现象做归因

等 Stage B 暴露最重要的机制差异后，再选择**少量代表性/异常点**采集：Triton 编译资源（register/shared memory）、TTGIR/PTX、CTA/Warp 映射和需要时的 NCU (L2/DRAM/吞吐/stall)。尤其检查：
- Index 的 N² score 分块与重复 Q/K 读取；
- Selection 的 BLOCK_NB/Top-k 串行循环和 K32 压力；
- Sparse Main 的一个 CTA 对一个 (b,q,hkv)、跨 tile Online Softmax、QK/PV、Gather K/V 重复加载和 GQA 共享边界。

不做 Stage C 全配置 NCU 矩阵，不在 C04 优化 learner-owned Kernel（GQA reuse 深化是 C05）。Learner 至少对**一个真实瓶颈**自己解释数值、CTA/warp、访存/执行证据之间的因果链。

## 4. C04 Chapter Gate 与剩余独立事项

- **正确性**：S03 fixed support，S04 dynamic C03→C04 与 full support→Dense，以及当前 N1024/N4096 spot evidence 已有；原 S04 两份本地 raw-run 仍未推送到 Git，应单独整理，不让 Benchmark 隐式提交。
- **性能**：不能只拿 Main-only 的 1.5×–1.8×相对 Dense 宣称完整稀疏链路胜利；查看 N/Ksel 下真实 Joint vs Dense、Index/Selection 成本、样本稳定性和有效密度。
- **机制学习**：补 S05 TTGIR/PTX/资源和至少一个 learner-led 解释；独立 GPU Stage B/C 的数据不能替代这一项。
- **稳定性风险**：历史 N1024 首次 exit139 原因未明，若新独立进程再次出现 SIGSEGV 则停止盲目重试并保留日志/原始失败现场。

**当前结论：Stage B 六配置原始证据已完成并Review；不再重跑B0或扩大Scaling。下一步先将理论Dense/Main/Joint算量与实测对应，再选少量代表性IR/资源/必要NCU进行Stage C机制归因。Stage C ready_not_active；S05/C04 Chapter Gate尚未通过。**
