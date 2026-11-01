# P3-C01 GPU 访存实验：运行与读数

## 你在比较什么

两个 kernel 都读取同一个 `float32` 数组并连续写输出。唯一变化是一个 warp 内 32 个 lane 的读地址：

- `contiguous`：相邻 lane 读取相邻的 4 B float。
- `stride32`：相邻 lane 的读地址相隔 32 个 float，也就是 128 B。

stride32 输出的是每个 32×32 tile 的转置，因此两个 kernel 分别检查自己的正确答案，不能直接比较两个输出数组是否相等。

## 正式运行：自动保存每次原始输出

在仓库根目录执行：

```bash
bash benchmarks/gpu/run_coalescing_probe.sh
```

脚本会打印本次目录，例如：

```text
raw_run_dir=/.../runs/p3_c01_coalescing/20261031_223000_12345
```

`runs/p3_c01_coalescing/latest` 总是指向最近一次运行。每次运行使用新的时间戳和进程号，不覆盖旧结果。

快速验证脚本和保存结构时，可以缩小规模：

```bash
TILES=8 WARMUP=1 SAMPLES=3 bash benchmarks/gpu/run_coalescing_probe.sh
```

小规模结果只用于检查流程和 correctness，不能替代默认 128 MiB 工作集的性能证据。

## 每个文件是什么

```text
runs/p3_c01_coalescing/<run_id>/
├── commands.sh          # 展开后的真实命令
├── environment.log      # Git、GPU、Driver、ncu、Python/CUDA 环境
├── event.log            # correctness + 正常 CUDA Event 原始样本
├── ncu_contiguous.log   # 连续读取的 ncu 原始输出
├── ncu_stride32.log     # stride32 读取的 ncu 原始输出
└── status.txt           # COMPLETE/FAILED、exit code、结束时间
```

先检查：

```bash
run_dir=runs/p3_c01_coalescing/latest
cat "$run_dir/status.txt"
cat "$run_dir/commands.sh"
```

只有 `state=COMPLETE` 和 `exit_code=0` 才表示整组命令完成。失败时仍应保留并阅读对应 log，而不是删除该 run。

## 怎么看 `event.log`

先找 correctness：

```bash
rg 'correctness' "$run_dir/event.log"
```

应该看到两个 `PASS`。再看时间汇总：

```bash
rg 'summary_ms' "$run_dir/event.log"
```

`median` 是 30 次正常 kernel 执行的中位数，单位是 ms；`min/max` 用于观察波动。需要检查分布时，再看 `samples_ms` 的全部原始样本。不要只拿一次最小值代表稳定性能。

## 怎么看 `ncu_*.log`

先提取最关键的行：

```bash
rg 'requests_pipe_lsu_mem_global_op_ld.sum|sectors_pipe_lsu_mem_global_op_ld.sum|lookup_hit.sum|lookup_miss.sum|lts__t_sectors_srcunit_tex_op_read.sum|dram__bytes_(read|write).sum|gpu__time_duration.sum' \
  "$run_dir"/ncu_*.log
```

按下面顺序解释：

1. `l1tex__t_requests...global_op_ld.sum`：warp 发出的 global-load request 数。
2. `l1tex__t_sectors...global_op_ld.sum`：这些 load request 在 L1/TEX 层触及多少个 32 B sector。
3. `sectors / requests`：每个 request 平均要处理多少 sector；本实验理论预测连续为 4、stride32 为 32。
4. load-specific `lookup_hit/miss`：这些 sector 请求有多少在 L1 命中、多少继续下行。
5. `lts__t_sectors_srcunit_tex_op_read.sum`：实际进入 L2 的读 sector 数。
6. `dram__bytes_read.sum`：最终到显存读取的字节数；不能从 L1 sector 放大直接猜这个值。
7. `gpu__time_duration.sum`：ncu replay/cache-control 边界中的 kernel duration，不与 `event.log` 的 warm-run 样本混成同一个统计。

## 原始输出与学习材料的关系

`runs/.../<run_id>/` 是本机原始事实层，默认被 Git 忽略，也尚未自动远程备份。值得长期引用的结论再整理到 `evidence/`，并写明它来自哪个 run id。整理表格和解释方便学习，但不能替代 raw logs。
