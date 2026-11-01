# P3-C01 A4000 连续 / stride32 读取实验

日期：2026-10-31

本报告当前整理自本机 raw run：

```text
runs/p3_c01_coalescing/20261031_215115_6701
```

该目录保存实际命令、环境、完整 stdout/stderr 和 exit code；它位于 Git 忽略的 `runs/`，尚未自动远程备份。

## 问题与实验边界

同一个 128 MiB `float32` 输入由两种 kernel 各读取一次，并连续写入同样大小的输出：

- `load_contiguous`：`y[row, col] = x[row, col]`；一个 warp 的 32 个 lane 读取连续地址。
- `load_stride32`：`y[row, col] = x[col, row]`；一个 warp 的 32 个 lane 相邻读地址相隔 32 个 `float32`，即 128 B。

两者的输出排列不同，分别对各自的 NumPy Reference 做 correctness 检查。实验只改变读地址映射；dtype、元素数、grid、block、连续写地址和读写有效字节数保持一致。

该证据只描述本机 RTX A4000 上这两个最小 kernel，不能直接外推完整 attention、端到端训练或其它 GPU。

## 环境

```text
GPU                 NVIDIA RTX A4000, 16,376 MiB, compute capability 8.6
Windows driver      572.16
CUDA driver API     12.8 (cuDriverGetVersion = 12080)
NVRTC               12.8
cuda.bindings       12.9.4
Nsight Compute      2025.1.1.0, build 35528883
OS boundary         WSL2
```

Nsight Compute 独立安装在：

```text
/home/ziang/.local/opt/nvidia/nsight-compute-2025.1.1
```

实验入口：[`benchmarks/gpu/coalescing_probe.py`](../benchmarks/gpu/coalescing_probe.py)。

## 配置

```text
tiles               32,768
elements            33,554,432 float32
bytes per array     134,217,728 B (128 MiB)
grid                131,072 blocks
block               256 threads
warmup              10 launches
timed samples       30 launches per kernel
timing boundary     CUDA Event，仅包围单次 kernel launch
```

命令：

```bash
.venv/bin/python benchmarks/gpu/coalescing_probe.py \
  --tiles 32768 --warmup 10 --samples 30
```

## Correctness 与 CUDA Event

两个 kernel 均通过各自 Reference：

```text
correctness contiguous = PASS
correctness stride32   = PASS
```

原始 CUDA Event 样本，单位 ms：

```text
contiguous:
0.686080, 0.685696, 0.687040, 0.687776, 0.691136, 0.691968,
0.688128, 0.688128, 0.686080, 0.694272, 0.688128, 0.688128,
0.690176, 0.688064, 0.688128, 0.687104, 0.691200, 0.690112,
0.692224, 0.688128, 0.690176, 0.688128, 0.688128, 0.697344,
0.688864, 0.688128, 0.692096, 0.689984, 0.691200, 0.688128

stride32:
0.696320, 0.696320, 0.697344, 0.696320, 0.697344, 0.697344,
0.697344, 0.697120, 0.696064, 0.696096, 0.696320, 0.697184,
0.698080, 0.696320, 0.696320, 0.696096, 0.697344, 0.695296,
0.697248, 0.696320, 0.696256, 0.697344, 0.699392, 0.697280,
0.697344, 0.700064, 0.697120, 0.696320, 0.699392, 0.696288
```

汇总：

| kernel | median | min | max |
|---|---:|---:|---:|
| contiguous | 0.688128 ms | 0.685696 ms | 0.697344 ms |
| stride32 | 0.697120 ms | 0.695296 ms | 0.700064 ms |

stride32 的 Event 中位数是连续版的约 `1.0131×`。这组 warm-run 时间没有显示 8× 延迟；sector 指标解释了为什么。

## Nsight Compute：Sector 与 Cache/DRAM

每个 kernel 单独启动进程，只 profile 第一个目标 launch；显式使用 `--cache-control all`。原始日志显示指标采集使用了 4 个 profiler passes，因此 profiler 内的 duration 不等同于上面的正常 warm-run Event 分布。

核心命令形式：

```bash
ncu \
  --kernel-name-base function \
  --kernel-name 'regex:^load_contiguous$' \
  --launch-count 1 \
  --cache-control all \
  --metrics <metrics> \
  .venv/bin/python benchmarks/gpu/coalescing_probe.py \
  --mode contiguous --tiles 32768 --warmup 0 --samples 1
```

`stride32` 使用同一命令，只替换 kernel 名与 mode。

### 请求、sector 与流量

| 指标 | contiguous | stride32 | stride / contiguous |
|---|---:|---:|---:|
| global-load requests | 1,048,576 | 1,048,576 | 1× |
| L1 global-load sectors | 4,194,304 | 33,554,432 | **8×** |
| L1 sectors / request | **4** | **32** | **8×** |
| L2 read sectors from TEX | 4,194,304 | 4,194,304 | 1× |
| DRAM bytes read | 134.22 MB | 134.26 MB | 约 1× |
| DRAM bytes written | 133.51 MB | 133.46 MB | 约 1× |
| ncu `gpu__time_duration` | 785.57 us | 约 1.06 ms | profiler/cold-cache 边界 |

### Load-specific hit / miss

| 指标 | contiguous | stride32 |
|---|---:|---:|
| L1 global-load lookup hit sectors | 0 | 29,360,128 |
| L1 global-load lookup miss sectors | 4,194,304 | 4,194,304 |
| L1 global-load hit fraction | 0% | **87.5%** |
| L2 TEX-read lookup hit sectors | 0 | 0 |
| L2 TEX-read lookup miss sectors | 4,194,304 | 4,194,304 |

## 解释

1. **warp 当下的合并效率确实相差 8×。** 连续版每个 global-load request 平均触及 4 个 32 B sector；stride32 触及 32 个。
2. **L1 sector 放大没有继续传到 L2/DRAM。** stride32 第一个 warp 拉入一个 tile 的分散 sector 后，后续 warp 会读取同一批 cache line 的其它元素；29,360,128 个 sector lookup 在 L1 命中，只留下与连续版相同的 4,194,304 个 L1 miss。
3. **有效数据量相同不代表 L1 请求组织相同；L1 请求组织更差也不保证 DRAM 流量或 latency 同比例放大。** Cache reuse、memory-level parallelism 与 sector 处理开销位于不同层级。
4. **CUDA Event 与 ncu duration 回答不同问题。** Event 是预热后的正常单次执行；ncu 使用 counter replay 和显式 cache control，适合解释硬件事件，不应与 Event 样本混成一个 latency 分布。

## 已证明 / 未证明

已证明：在该 A4000、该 tile 顺序和该 kernel 配置下，stride32 的 L1 load sectors/request 是连续版的 8×，但 L2 read sectors 与 DRAM read bytes 没有放大；正确性和 warm-run Event 时间均有独立实测。

未证明：所有 stride32 访问都会被 cache 掩盖；attention K/V 的布局具有相同复用顺序；其它完整 kernel 或端到端模型也只慢约 1.3%；其它 block 调度、数据规模、cache policy 或 GPU 会得到相同结果。
