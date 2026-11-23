# P3-C05 · S02 Review / Handoff — Gluon Sparse Main 与复用实现

2026-11-23。**S02 的当前实现与编译/正确性证据已复核并收口；S03 尚未授权激活。** 本页不是 C05 Chapter Gate/PASS，也不是 Kernel 速度提升的证据。动态活动入口仍以 `CURRENT_STATE.md` 为准。

## 一、实际产物与实现责任

分支 `learn/phase3`，本轮复核输入 HEAD `d0d6c33c053a649694e98412bb7d6a6bb78e8f11`。

| 变体 | 路径 | 核心物理变量 |
|---|---|---|
| Gluon Baseline | `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_baseline.py` | (b,qtoken,hkv) group-fused；Q Shared→DotOperand 读取在 selected-block loop 内 |
| Q Hoisted | `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py` | 同一 CTA/Tile/数学路径；仅将 Q Shared→DotOperand Load 移至 loop 外 |
| Low-Reuse | `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_low_reuse.py` | 沿用 Q Hoisted；CTA=(b,qtoken,hq)，hkv=hq//G；每 CTA 有效 M 行=1 |

原 C04 learner-owned Triton Main、独立 Reference/Oracle 与历史 runs 未改写。Baseline Gluon 完整实现由导师在 learner 同意后提供；learner 亲自修改 Q Hoisted 与 Low-Reuse 关键变体、纠错、运行 GPU、提交日志和 IR。**不能把辅助提供的完整 Baseline 算作 learner 从零独立设计/编写 Gluon Main 的证据**；核心修改与真实运行属于 learner 本轮实践证据。

Gluon 路径均保持 Q [B,N,Hq,D]、K/V [B,N,Hkv,D]、canonical block_ids/valid_count [B,N,Hkv,...]、FP16 QKV、FP32 Online m/l/acc、selected-only、causal/tail、O/LSE 语义。测试边界固定为 Triton 3.6.0、SM86、BLOCK_M/N/D=16/16/64、4 warps、Ksel=2。

## 二、真实数值与编译资源（原始日志）

原始输出：`runs/p3_c05_gluon_sparse_main/evidence/{baseline,q_hoisted,low_reuse}/{n34,n256}.log`。均由 learner 在 GPU 上运行并 Push；导师只远端回读、静态审查。

| 变体 | n34: O/LSE mismatch | n34 regs/spills/shared | n256: O/LSE mismatch | n256 regs/spills/shared |
|---|---|---|---|---|
| Baseline | 0/0 | 124 / 0 / 4096 B | 0/0 | 124 / 0 / 4096 B |
| Q Hoisted | 0/0 | 121 / 0 / 4096 B | 0/0 | 118 / 0 / 4096 B |
| Low-Reuse | 0/0 | 125 / 0 / 4096 B | 0/0 | 127 / 0 / 4096 B |

三变体在对应 Fixture 下报告的 O 最大绝对误差一致：n34 `3.25202942e-04`、n256 `3.31938267e-04`；LSE 最大绝对误差均为 `4.76837158e-07`。Oracle 检查使用脚本当前 O/LSE 容差 `rtol=atol=0.02`，不等于逐位相等，也没有广泛 Shape/性能回归证据。n256 的 max relative error 受近零元素影响，不应脱离 absolute error 和 mismatch 口径解释。

## 三、编译前后实际变化

- Q Hoisting 源码仅将 `q_dot = q_smem.load(dot_a_layout)` 从循环内提到循环前，另改独立 IR 输出目录。TTGIR Baseline 的 Q `ttg.local_load` 位于 `scf.for` 内（n34/n256 第 164 行），Hoisted 位于循环前（第 104 行）。PTX 中 Q 对应 4 条 `ldmatrix.sync` 也由 loop 内转为 loop 外；静态总条数仍为 4，不等于每 CTA 性能或实测 LDSM 计数。
- Low-Reuse 的 `hkv_id = hq_id // G` 继续用于 K/V、block_ids、valid_count；Q 行由 `hq_id + qm` 构造，`qm < 1`、`mm < 1` 与 LSE Store Mask 保证各 CTA 只输出一个 Query Head。对应 `ttg.local_load` 仍在 loop 外，和 Hoisted 路径一致。
- n34: G=2、High CTA=68、Low CTA=136；n256: G=8、High CTA=1024、Low CTA=8192。两个变体保留 M16/N16/D64 的名义计算形状；PTX 静态每个 selected-block 循环体包含 QK 8 条与 PV 8 条 `mma.sync.m16n8k16`，Low-Reuse 没有自动把单有效 M 行缩成 SIMT 或更小 MMA。
- 固定 Fixture 的选块次数由 C04 `make_canonical_metadata` 可推导：前 16 个 query 选 1 块，其余选 2 块。Q Hoisting 在同一 High CTA 下 Q `ldmatrix` 的**理论动态路径执行次数**由 n34 的 416→272、n256 的 7936→4096；这是基于 PTX 循环位置/Fixture 的计算，不是 NCU 实测指令数或速度提升。
- Low-Reuse 每组的总名义 MMA 工作量随 CTA 数按 G 倍增长；其与 High 的比较同时改变了 CTA 并行机会、K/V 请求重复、M16 Padding 利用率、资源与调度。不能仅用两者总时延差分离出“纯 K/V Cache 复用收益”。

## 四、S02 收口复核与后续边界

**已满足的实施证据**：三套可审查源码；两个固定 Fixture 的双 Oracle O/LSE PASS；独立原始日志、TTGIR/PTX；Q 物理 Local Load 外移；Low-Reuse Head/metadata/Store Ownership 映射；资源报告。S02 的当前“正确实现与主要编译差异”目标已完成，不需为了理想化名义 MMA 公平对照额外重写复杂打包 Kernel。

**尚未完成、不可升级的结论**：
- 当前归档未提供新变体的 SASS、实际 LDSM 动态计数、完整 barrier/occupancy 归因与公平延迟/吞吐/NCU 测量；不能宣称 Hoisting 或 GQA Fusion 加速。
- Low-Reuse 是**语义/测试输入匹配、执行成本不匹配的物理对照**；已确认混杂但未实现隔离 K/V 复用的干净消融。C05 G04/G06 仍需 S03 的公平测量及边界判断。
- 个人独立 Gluon 架构与非平凡自主设计的 Chapter Gate（G02/G03/G05 等）仍需按实际实现责任和后续独立证据检查，不能因为 PASS 与导师提供的 Baseline 直接标通过。
- `ir_dumps_` 保存的是 TTGIR/PTX 而非 SASS；不能将 PTX 静态计数写成最终机器指令统计。当前 Low-Reuse Python 头部/循环注释仍沿用“Q Load 在循环内”的旧描述，待下一次 learner-owned 代码整理时修正，不为了档案而越权改 Kernel。

## 五、进入下一轮的入口（未激活）

S03 的研究问题应是：在相同 Fixture/输出和明确测量边界下，分别评估 **同路径 Q Hoisted vs Baseline** 与 **GQA High vs Low**；先建立编译/CTA/名义 MMA/资源成本账，再设计同条件计时与必要的 SASS/NCU 证据。不能把低复用的 2×/8× 名义 MMA 差错归因于 K/V 请求，更不能把单 Main 时间当作 Joint/训练收益。

待 learner **明确同意启动 S03** 再准备/激活具体 Start Card；C05 Gate、C06 均未激活。
