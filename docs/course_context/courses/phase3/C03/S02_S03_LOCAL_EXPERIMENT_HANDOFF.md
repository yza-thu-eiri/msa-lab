# P3-C03 · S02→S03 本地单实验交接（2026-11-05）

> 本文件是本章当前**唯一的本地实验设计说明**；不新增多套 Kernel/四个独立实验项目。动态状态仍以 `CURRENT_STATE.md` 为准，章节 Gate 仍以 `TASK.md` 为准。本文件记录网页 GPT 与 learner 的 S01 设计决策和下一步 Codex 行动。**尚无 C03 Kernel、正确性运行或性能证据。**

## 一、我们确定了什么：先建立清晰的可测 Baseline

```text
上游 Index Projection
Qidx [B,N,Hkv,didx], Kidx [B,N,1,didx]
           │
           ▼
唯一 learner-owned Triton Index Kernel
  Score Tile: Q @ K^T / sqrt(didx)
  causal + 尾部 mask → 每个数学 Key Block 独立 Max
  不将 [B,N,Hkv,N] Token Score 写入 HBM
           │
           ▼
全局 Midx [B,N,Hkv,Nb], Nb=ceil(N/block_size)
           │
           ▼
已有冻结 P2-C02 Selection Reference（初版不重写）
           │
           ▼
block_ids [B,N,Hkv,k_sel], valid_count [B,N,Hkv]
           │
           ▼
现有 P1 Support/Main 消费合同（本章不开发 Main）
```

**为什么先分开**：跨 CTA 产出的 BlockMax 以 Midx 为明确的中间接口；可以分别验证 Index 与 Selection，S05 计入 Midx 写/读、Selection、metadata/launch 的整路径成本。不是声称该架构比融合更快。MiniMax 官方公开代码作为长期工程对照：[MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)，不作为本章移植或复刻要求。

## 二、唯一 Kernel 的任务、所有权与 Tensor 形状

- **数学输出归属**：每个 `Midx[b,q,g,j]` 唯一的 Program owner；一个 CTA 可拥有 `BLOCK_M` 个 Query × `R` 个**完整数学 Key Block**，并为每个 Block 输出独立 Max，不能把 R 个 Block 混合归约。
- **第一版只实现 R=1**，不要为了未来可扩展而预先实现 R>1 的内核逻辑；R>1 属于后续有证据时才考虑的设计修改，不是第一轮普通调参。
- **暂定 Grid**：`(ceil(N/BLOCK_M), Nb, B*Hkv)`；`program_id(0)` 映射 Query tile，`program_id(1)` 映射数学 Key Block，`program_id(2)` 解出 batch/group。
- **CTA 内形状**：`Q [BLOCK_M,BLOCK_D]`，`K^T [BLOCK_D,BLOCK_K]`，`S [BLOCK_M,BLOCK_K]`，在 Key 维 (`axis=1`) 做 Max，得到 `[BLOCK_M]` 写入各自 `Midx`。
- **区分三个量**：`didx` 是 QK 收缩维；`block_size` 是数学 BlockMax 归约范围；`BLOCK_K` 是 CTA 每次计算的 Key tile 宽度。它们不能互相替代。起步取 `BLOCK_K=block_size`（如需要，对非 2 的幂宽度做编译期 padding 和 mask）。未来如果测出必要性，可在**同一个 Kernel**中支持 `BLOCK_K<block_size` 的 CTA 内分段 Max；这一能力不是 S03 首版必要条件。
- **Causal ownership**：future-only Program 跳过 QK 但仍在合法的 Midx 输出位置写 `-inf`；partial-visible 做逐 token causal mask；full-visible 正常 Max。序列末尾、特征 padding 和 Query tail 均用 mask。**所有合法 Midx 位置须被确定写入**；不要把未初始化的 Midx 交给 P2 Selection。
- **共享 Kidx**：`Kidx[...,1,didx]` 的 singleton group 轴是语义事实，多个 Index Group 的 Q 不同，但读取同一组 Kidx。
- **物理 MMA 方案暂不锁定**：参考 C02 `tl.dot` 的经验，Codex 先核实 A4000/SM86、Triton 3.6.0 的 FP16 MMA 可行性与数值条件；若具体输入/形状不适合，说明原因和最小 SIMT 替代。MMA 指令形状 ≠ CTA 的数学输出 ownership。不要把预测的寄存器、occupancy 或性能写成已观察事实。

## 三、一个有意义的本地主测试，不做四遍

固定 **一个主场景**，同一份代码/脚本中调整参数：

| 数据/几何 | 起步值 | 说明 |
|---|---|---|
| `B,N,Hkv,didx` | `1,1024,4,32` | 适当规模的 A4000 本地 Index 工作负载；独立实验，不宣称是已有模型的训练配置 |
| `block_size,k_sel` | `64,8` | `Nb=16`，Selection 有实际 Top-k 任务 |
| `Qidx/Kidx` | FP16 | 首选与 C02 MMA 实践衔接；对照 P2 Reference 的精度误差需显式报告 |
| `Midx` | FP32 候选 | 方便查看 BlockMax 数值和后续 Selection；与 P2 FP16 输出的比较需按真实计算 dtype/rounding 约定，不能声称 bitwise parity |
| `BLOCK_M` | 16 起步 | 后续同一实现中试 32 等候选 |
| `BLOCK_K` | 64 起步 | 第一版恰好覆盖一个数学 Key Block |
| `num_warps` | 4 起步 | 在已有正确性之后再试 8 或其他值 |

> 主场景 `Midx` 为 `[1,1024,4,16]`，按 FP32 约 256 KiB。单次测试先不加入大的生产参数扫描。

**少量边界 case 是同一个程序的数据输入，不是四个实现或四套工程**：例如 `N=9,block_size=4` 检查 early/future/partial；`N=130,block_size=64` 检查末尾 partial block / Query tail。必要的 tie、forced-local、small-margin 在 S04 的同一 Host 中构造，用冻结 P2-C01/C02 作 Oracle。以最窄可诊断结果为优先，不为 malformed input 枚举防御矩阵。

**数值注意**：P2-C01 Reference 的返回 dtype 跟随输入；FP16 QK→FP32 Midx 的执行路径与 P2 PyTorch FP16 中间舍入可能不一致。Host 应打印 FP32 的误差、最大误差与受影响的 row，并通过明确的容差/排名敏感用例核对，不把 exact/bitwise parity 作为未经验证的要求；若必须区分算法错误与精度差异，可增加同一个实验程序中的 FP32 数学对照，不能暗改冻结 Oracle。

## 四、最小工程组织

优先复用仓库 C02 的 learner-run/raw-run 约定。在一个目录维护**一份 learner-owned Kernel**和**一个 Host 实验入口**（可在同一 Python 文件中）；需要 shell wrapper 才加，不预建四个 case 文件或通用 Benchmark Framework。

```text
runs/p3_c03_index_blockmax_learner/
  index_blockmax_experiment.py    # 一个 Kernel TODO + Host/fixture/Reference 对照入口
  [run_experiment.sh]             # 可选薄 wrapper
  <run_id>/                       # learner 真实执行后生成：命令、环境、stdout/stderr、exit code、必要原始数据
```

本轮 Codex 可确认是否更合适放于 `src/msa_lab/kernels/` 并保持单份 Kernel 真源，但**不可并存两份复制的 Kernel**；C02 的实验代码仅作格式参考。不要新建独立的 SIMT/MMA/多 Block 实现，除非后续经讨论确有必要。

## 五、执行顺序和真实完成标准

1. **S02 · Codex 准备**：核对当前分支和真实文件；确认输入 layout/stride、MMA/dtype 约束、Program→Midx 映射；准备可运行 Host、固定随机种子、P2 Reference 对照、最少边界 case、raw-run 薄脚手架。中央 Score/Causal/BlockMax/Store 保留 learner TODO。**不跑 GPU、不写核心实现、不自动 commit/push**。到这里暂停。
2. **S03 · learner 亲手实现与运行**：先在同一个 Kernel 内完成 Q/K 地址、Score、Causal 与尾部 mask、每 Key Block 的 Max、唯一写回；先看原始输入/输出与第一处错误，再根据证据诊断；跑主场景和必要的小边界 case。
3. **S04 · 保持原 Selection 语义**：将 GPU Midx 交给冻结 `select_topk_blocks`，独立检查 `block_ids/valid_count`，特别是 ties、local、small-margin 和 `-1` padding；不擅自重写 Selection。
4. **S05 · 同代码受控参数对照**：先测 Index→Selection 全路径并分段计时，再只改变一个参数（优先 `BLOCK_M` 或 `num_warps`）；如证据表明 Key tile、Spill、causal 不均衡或 Selection 是瓶颈，才扩展实验。CUDA Event、编译资源、必要时 NCU；保留真实运行原文，说明测量边界。速度结论不得只报告 Index 内核。
5. **Gate · GPT 复盘**：数值/Selection parity、Token Score 未 materialize、全路径成本账与实验可追溯、学习者能解释 Program 输出 ownership 和性能证据的支持范围；不要求最优生产 Kernel。

## 六、明确不做

当前不要求：在线/分层 Top-k、compact causal scheduling、生产级 MMA 极致调参、多个 Kernel 后端、稀疏 Main、GQA 复用、Hybrid Autograd、训练整链改造。疑问记录到本章 findings，等测量有信息增益再打开。

**下一步动作**：切换本地 Codex 只做 S02 的最小脚手架准备。S02 的接口复核和可手算输出 mapping 确认之后，learner 进入 S03；不用在 GPT 中继续假想 64 与 128 的性能优劣。
