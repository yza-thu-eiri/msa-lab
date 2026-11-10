# P3-C03 S05 成本账本

## 测量边界

正式结果来自 A4000 raw run `20261110_115137_bxfT0t`。每个 CUDA Event raw sample
包含 200 次正常 Triton launch 的平均值，六个 Triton 对象交错采样；P2 每 sample 为
20 次 callable。每项均保存 50 个原始 Event 样本。Host wall 每项保存 30 个样本，包含
现有 API 的输出分配、Python 调度和最终同步。JIT、输入生成与 Host→Device copy 不在计时内。

前三轮 `20261110_114706_HeHI2c`、`20261110_114843_9Diopg`、
`20261110_115009_IFw7IG` 保留为失败的测量诊断：单 launch 分辨率不足，随后又发现顺序采样
期间设备状态漂移；正式轮通过批量、交错和轮换首对象控制比较边界。

## 正常 CUDA Event 结果

表内均为 `P10 / Median / P90`，单位为微秒。Index 与 Joint 采用 `BLOCK_K=128`，
Selection 采用 4-Warp。

| case | Index | Selection | Joint（实测） | P2 callable stream | P2 Host wall |
|---|---:|---:|---:|---:|---:|
| fast_only | 14.380 / **15.019** / 16.899 | 15.043 / **15.408** / 16.725 | 30.395 / **31.221** / 37.046 | 312.269 / **327.194** / 412.588 | 355.553 / **371.046** / 399.793 |
| main N=1024 | 15.813 / **16.990** / 20.546 | 15.096 / **15.578** / 19.327 | 30.397 / **31.458** / 41.152 | 446.503 / **451.249** / 485.089 | 528.634 / **545.567** / 766.065 |
| N=2048 | 56.386 / **58.324** / 62.211 | 15.179 / **15.891** / 20.598 | 67.256 / **69.701** / 71.646 | 1418.163 / **1443.277** / 1467.861 | 1587.635 / **1609.367** / 1639.088 |

P2 的 Event 表示其多算子 callable 在 CUDA stream 上的时间区间；内部仍有 materialization、
分配和 Host 调度。Host wall 才包含完整 Python callable 与同步成本。因此 P2 数字用于透明
Reference 的成本参照，不能和“单一预分配 Kernel”解释成完全相同的 API 边界。

现有 Triton Host API 的主场景 wall 中位数为 Index `60.457 us`、Selection `55.301 us`、
Joint `85.522 us`。它们高于纯 Event，因为每次调用分配输出并经过 Python/Triton launcher；
这也说明 production API 仍需要独立优化，不能把纯 Kernel 数字直接当调用方看到的延迟。

## Joint 与分段关系

| case | Selection / Joint | Index + Selection − Joint | 解释 |
|---|---:|---:|---|
| fast_only | 49.35% | -0.794 us | 两个微型 launch 主导；负差在分布误差内，不能解释成融合收益 |
| main | 49.52% | +1.110 us | Joint 必须实测；分段中位数之和不等于同一次连续发射 |
| N=2048 | 22.80% | +4.513 us | Index 随 N 增长而主导，Selection 增长较慢 |

主场景 CUDA Graph 交叉验证为 Index `17.033 us`、Selection `2.699 us`、Joint
`19.351 us`。Graph 中每个 replay 含 20 个节点后取单节点平均，摊薄了 Host launch；它说明
Selection 的正常 Event `15.578 us` 很大一部分属于短 Kernel 的 launch/timeline 成本。
Graph 不是正常 API 结果，不替代上表。Graph 中 Selection/Joint 为 13.95%。

## Index Tile 对照

| case | BK64 Index Median | BK128 Index Median | BK128 相对加速 | BK64/BK128 Grid |
|---|---:|---:|---:|---:|
| fast_only | 14.896 us | 15.019 us | 0.992× | 2 / 2 Programs |
| main | 19.210 us | 16.990 us | **1.131×** | 4096 / 2048 Programs |
| N=2048 | 75.162 us | 58.324 us | **1.289×** | 16384 / 8192 Programs |

fast-only 两种 Tile 都只有两个 Program，差异落在分布内。N 增大后 `BK128` 的 Grid 减半，
受控 Event 收益增加。资源与指令原因见 [Profiler 结论](S05_PROFILER_FINDINGS.md)。

## Selection Warp 对照

| case | 4-Warp Median | 8-Warp Median | 8/4 |
|---|---:|---:|---:|
| fast_only | 15.408 us | 15.381 us | 0.998 |
| main | 15.578 us | 15.447 us | 0.992 |
| N=2048 | 15.891 us | 15.535 us | 0.978 |

P10–P90 高度重叠，不能宣称 8-Warp 有正常执行加速。NCU 反而显示 8-Warp 的 replay
duration 和物理指令更高，因此当前基线保持 4-Warp，不修改 Kernel。

## 逻辑字节账

`Midx` 为 FP32。Selection 快速 Program 不读取 Midx；常规 Program 当前读取整行所有 Nb
候选，包括当前 Query 不可见但在物理 Nb 范围内的列。下表的 read 按实际 fast/regular
Program 分支计算；它仍是逻辑 load 字节，不等于 DRAM 实际流量。

| case | Midx 容量 / Index 逻辑写 | S04 逻辑读 | metadata 逻辑写 | 完整 Token Score FP16 / FP32 理论容量 |
|---|---:|---:|---:|---:|
| fast_only | 216 B | **0 B** | 576 B | 324 B / 648 B |
| main | 256 KiB | 128 KiB | 288 KiB | 8 MiB / 16 MiB |
| N=2048 | 1 MiB | 768 KiB | 576 KiB | 32 MiB / 64 MiB |

主场景完整 FP32 Token Score 若物化是 Midx 的 64 倍；当前 P2 输入为 FP16，因此其实际
token-score Tensor dtype 跟随 FP16，容量为 8 MiB。这里比较的是 Tensor 逻辑容量，不是
P2 或 Triton 的实测 HBM traffic。NCU 显示 Index 的 L2 hit 约 98%，DRAM throughput 低于
4% 峰值；不能把上述逻辑写读直接标成 HBM 字节。

## 当前成本判断

- 主场景正常路径中两个 launch 都重要；Graph 边界表明 Selection 内部计算小于其正常
  launch 成本。N=2048 时 Index 明显主导。
- Midx materialization 的逻辑容量远小于完整 Token Score，且当前 NCU 没有显示 DRAM
  饱和。仅凭 256 KiB 写和 128 KiB 读不足以证明应立即融合。
- 后续成熟实现值得重新评估“融合 Selection、减少 launch、避免 Midx 写读”，原因主要是
  短 Kernel launch 边界和生产链路，而不是本轮已经证明 HBM 是瓶颈。
