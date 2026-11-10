# P3-C03 S05 Nsight Compute 结论

## 采集边界与假设

raw run：`runs/p3_c03_s05_performance/ncu_20261110_115241_9mdSIj/`，NCU 2025.1.1，
A4000/SM86。四个配置均 exit 0，并保存 15-pass replay 的 `.ncu-rep`、raw CSV 与 details。
NCU duration 是 replay/profile 条件下的单次 Kernel 指标，不进入正常 Event 分布。

采集前的两个假设：

1. `BLOCK_K=128` 可能用更大 shared-memory Tile 换取更少 Program 和重复物理工作。
2. Selection 8-Warp 可能提高并行占用，但也可能执行更多指令和片上协作，抵消收益。

## Index：BLOCK_K=64 与 128

| 指标 | BK64 | BK128 | 观察 |
|---|---:|---:|---|
| Grid Programs | 4096 | 2048 | BK128 减半 |
| Threads / Program | 128 | 128 | 相同 4-Warp |
| NCU duration | 40.22 us | 33.79 us | BK128 快 16.0%；只作 replay 内对照 |
| Warp-level instructions | 3,284,992 | 2,279,424 | BK128 少 30.6% |
| Registers / Thread | 47 | 48 | 基本相同 |
| Dynamic shared / Program | 5,120 B | 9,216 B | BK128 增加 80% |
| Theoretical occupancy | 83.33% | 83.33% | 相同 |
| Achieved occupancy | 74.06% | 73.61% | 基本相同 |
| L1/TEX throughput | 77.90% | 76.44% | 接近 |
| L2 throughput | 50.84% | 60.61% | BK128 较高 |
| L2 hit rate | 98.21% | 98.71% | 两者都高 |
| DRAM throughput | 3.21% | 3.79% | 两者都远未饱和 |

两个 Tile 完成同一数学 Q×K score 与 BlockMax。GPU 证据支持：BK128 用更大 shared Tile
换取 Grid 减半，并执行更少物理指令；这与正常 Event 主场景 1.131×、N=2048 1.289×
加速方向一致。把指令减少进一步归因为“Q 重用与每 Program 固定开销减少”是基于 Grid 和
数据流的合理解释，但本轮没有做逐 source/SASS opcode attribution，不能写成唯一原因。

BK128 的 warp cycles / issued instruction 从 13.91 增至 16.44，MIO throttle 从 1.57
增至 3.76、barrier 从 2.26 增至 2.92；更大 Tile 的单指令等待更重。总指令数与 Program
数量下降仍占上风。该结果不是“所有更大 Tile 都更快”，也不支持继续无界增大 Tile。

## Selection：4-Warp 与 8-Warp

| 指标 | 4-Warp | 8-Warp | 观察 |
|---|---:|---:|---|
| Grid Programs | 256 | 256 | 相同 |
| Threads / Program | 128 | 256 | 8-Warp 翻倍 |
| NCU duration | 8.51 us | 11.36 us | 8-Warp 慢 33.5%；只作 replay 内对照 |
| Warp-level instructions | 285,696 | 563,712 | 8-Warp 增加 97.3% |
| Registers / Thread | 30 | 25 | 8-Warp 每线程更少 |
| Dynamic shared / Program | 0 B | 512 B | 8-Warp 需要额外片上协作空间 |
| Theoretical occupancy | 100% | 100% | 相同上限 |
| Achieved occupancy | 27.64% | 52.73% | 8-Warp 接近翻倍 |
| Warp cycles / issued inst | 8.45 | 11.64 | 8-Warp 每条 issued 指令等待更重 |
| Short scoreboard | 1.10 | 2.44 | 增加 |
| MIO throttle | 0.11 | 0.51 | 增加 |
| Barrier | 0 | 0.28 | 新增 |
| DRAM throughput | 8.41% | 5.52% | 都不饱和，8-Warp 更低 |

8-Warp 提高 active occupancy，却几乎把物理指令翻倍，并增加 scoreboard、MIO 与 barrier
等待。NCU 支持“额外物理工作/片上协作抵消并行性收益”。正常 Event 的 4/8-Warp
中位数接近且分布重叠，因此没有稳定收益；保持 4-Warp 是当前证据支持的选择。

NCU 还报告主场景 Selection 的 256-Program Grid 仅形成约 0.4 个（4-Warp）或 0.9 个
（8-Warp）设备满波次。这里的 wave 是按该配置可同时驻留的最大 Block 数定义；数值小说明
Kernel 很短且 Grid 不能长期填满设备。这与 launch/短 Kernel 边界一致，但不能解释成“增加
Warp 就一定能填满”：8-Warp 已提高 active occupancy，仍因额外指令而更慢。

## 瓶颈结论及边界

- Index 不是 DRAM 带宽饱和 Kernel：L2 hit 高、DRAM 峰值利用低。片上 Tile、Program
  数、指令和 reduction/协作成本更能解释 BK64/128 差异。
- Selection 的内部工作很短；正常路径更受 launch 边界影响。8-Warp 增加 occupancy 本身
  不会自动减少 launch，也没有减少算法轮数。
- Warp stall 数值是每 issued instruction 的平均等待机会，多个原因不能相加成总周期，也
  不能据此选一个“唯一瓶颈”。
- 本轮没有采集 source-level PC sampling、逐 opcode Tensor 指令计数或实际 DRAM bytes
  sum；因此不声称已证明某一条 SASS 或某个 cache 层是唯一根因。
