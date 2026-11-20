# P3-C01 GPU 实验 Findings

## 已确认事实

- 网页交接给出的实验是 32×32 float32 tile 的两种读地址映射；两者输出排列不同，必须分别对语义 Reference 验证。
- 连续 load 理论上约覆盖 4 个 32B sector，stride32 约 32 个；这是 request/sector 层预测。
- P1-C05 已有数据是历史 A4000 证据，不得当作本次新实测。

## 已收束的原始未决项

- 正式数据规模为 32,768 个 32×32 tile（128 MiB FP32 input/output）；kernel 由 NVRTC 编译。
- Driver 572.16 下使用独立 Nsight Compute 2025.1.1，不安装完整 CUDA Toolkit。
- Windows/WSL GPU Performance Counter 权限最终正确生效，真实 counter 采集完成。

## Learner 设计检查

- Learner 正确推导 `tid=0..3` 的读取：连续映射得到 `0,1,2,3`，转置/stride32 映射得到 `0,100,200,300`。
- 当前需要纠正的不是地址推导，而是 correctness contract：B 的语义本来就是 `y[row,col]=x[col,row]`，不应与 A 的数值输出直接比较。

## 环境预检

- `.venv`: PyTorch `2.11.0+cu128`，CUDA runtime `12.8`，CUDA available。
- GPU: NVIDIA RTX A4000，compute capability 8.6，16,376 MiB；预检时使用 1,136 MiB、GPU utilization 2%。
- Driver: `572.16`。
- `nvcc` / `ncu` / `nsys`: 均未安装或不在 PATH。
- `.venv` 存在 `cuda.bindings.driver/runtime/nvrtc`；可用 NVRTC 运行时编译最小 CUDA C kernel，不需要引入 C02 Triton 实现。
- 本地保留 P1-C05 三份 Chrome trace JSON；dense 约 70 KB，gathered 约 33 MB，masked 约 14 MB。

## Nsight Compute 兼容性核对（NVIDIA 官方资料）

- 当前环境是 Ubuntu 26.04 on WSL2，GPU 为 RTX A4000（Ampere GA10x），Windows display Driver 572.16。
- Nsight Compute 2025.1 对应 CUDA 12.8，支持 Ampere GA10x；官方页面列出的 Windows 推荐 Driver 是 572.61 或更新，但同时明确说明旧版本仍受支持。
- 官方 WSL 条件是 Windows 11 Driver >=525（或 Windows 10 指定版本 Driver >=545），Linux x86_64 独立包应直接装在 WSL2 内；572.16 满足 WSL 的最低 Driver 门槛。
- WSL 的 Performance Counter 权限不由 Linux `perf_event_paranoid` 或 Linux NVIDIA kernel module 控制，必须在 Windows 主机的 NVIDIA Control Panel / NVIDIA App 中允许 GPU Performance Counters；最终必须用一次真实 `ncu` 采集验证。
- 因本项目 `.venv` 使用 CUDA runtime 12.8，选择独立 Nsight Compute 2025.1，而不是要求 CUDA 13 驱动的当前最新版；这也避免完整 CUDA Toolkit 安装。
- Nsight Compute 2025.1.1 已装到 `/home/ziang/.local/opt/nvidia/nsight-compute-2025.1.1`，`/home/ziang/.local/bin/ncu` 指向其启动器；实测版本为 build 35528883。
- standalone 包内部附带供 Compute UI 集成使用的 `host/target-linux-x64/nsys`，但未把 `nsys` 暴露到 `PATH`，也未单独安装 Nsight Systems 产品。
- 真实权限探针：`ncu` 能连接 PyTorch 进程并识别 GPU kernel `spin_kernel`，随后驱动返回 `ERR_NVGPUCTRPERM`。这说明安装与基本注入链路工作，阻塞点是 GPU Performance Counter 权限，而不是 kernel 过滤、工具缺失或 GPU 不受支持。
- 当前是 WSL2；按 NVIDIA 官方规则，这项权限需要在 Windows 主机 NVIDIA Control Panel / NVIDIA App 以管理员权限允许，Linux 内的 `kernel.perf_event_paranoid` 不是本次阻塞的控制点。
- 因权限门禁失败，连续/stride32 的 Sector、L1/L2 Cache、DRAM 指标均尚未采集，不得写成实测。
- learner 修改 Windows 计数器设置后，在原 WSL 会话中原样重测仍得到 `ERR_NVGPUCTRPERM`；说明该会话尚未获得新权限，不能据此判断设置项本身无效。需重建 WSL GPU 会话后再做一次门禁验证。
- 执行 `wsl --shutdown` 并建立新 WSL 会话后，`ncu` 仍在同一 `spin_kernel`、同一 `sm__cycles_elapsed.avg` 指标上返回 `ERR_NVGPUCTRPERM`。这已构成稳定复现的主机侧权限阻塞，本机 A4000 不再继续环境排查。

## A6000 即用性预检

- `ssh -o BatchMode=yes admin01-gpu` 登录正常；Ubuntu 22.04、Driver 555.58.02、两张 RTX A6000 / SM86 均可识别。
- `ncu` 不在登录 shell 的 PATH，但已有 `/usr/local/cuda-12.5/bin/ncu`，版本 2024.2.0 build 34181891；不是工具缺失。
- `/home/admin01/miniconda3/envs/vllm/bin/python` 有 PyTorch 2.7.0+cu126，CUDA 可用且识别 2 卡；系统 Python 和 base conda 无 PyTorch。
- 未发现本项目 checkout；远端根卷剩约 103 GiB。双卡拓扑为跨 NUMA 的 `SYS`，没有显示 NVLink。
- 三个短时采样点上 GPU0/1 均为 100% SM；显存占用约 47,010 / 23,030 MiB。GPU 进程包括运行数天到 41 天的共享任务，以及运行中的 root AlphaFold 作业。不得终止或抢占。
- 因共享卡满负载，当前不能把 A6000 视为受控 Sector/Cache 与 latency 实验的即开即用后端；即使硬塞小 kernel，计时与 cache/DRAM 归因也会被并发负载污染。
- 当前选择应是继续修复空闲本地 A4000 的 Windows/WSL counter 权限；A6000 仅在至少一张卡空闲后重新做权限探针和部署。

## A4000 连续 / stride32 实测

- Windows 权限设置最终正确应用后，`spin_kernel` 的 `sm__cycles_elapsed.avg` 探针完成 1 pass 并返回 1,002,132.67 cycles；计数器链路恢复。
- 新实验保持 33,554,432 个 FP32 元素、131,072×256 launch、128 MiB 输入和连续 128 MiB 输出，只改变读地址映射；两个 kernel 分别通过自己的 NumPy Reference。
- raw run `20261031_215115_6701` 的 30 个 warm-run CUDA Event 样本：contiguous median 0.688128 ms，stride32 median 0.697120 ms，后者约 1.0131×。
- 两者 global-load requests 都是 1,048,576；L1 load sectors 分别 4,194,304 / 33,554,432，即 4 / 32 sectors per request，实测正好 8×。
- stride32 的 load-specific L1 hit/miss 为 29,360,128 / 4,194,304 sectors，即 87.5% 命中；contiguous 为 0 / 4,194,304。
- 两者 L2 TEX-read sectors 都是 4,194,304，cold-cache L2 lookup 均全 miss；DRAM read 为 134.22 / 134.26 MB，约为 1×。L1 sector 放大没有变成 L2/DRAM 8×放大。
- ncu counter replay + `--cache-control all` 下 duration 为 contiguous 785.89 us、stride32 约 1.06 ms；不能与正常 warm-run Event 分布混算。
- 持久证据：`evidence/p3_c01_coalescing_ncu.md`；实验入口：`benchmarks/gpu/coalescing_probe.py`。
- 新增 raw-output wrapper；默认正式 run `20261031_215115_6701` 完成，原始命令、环境、Event、两份 ncu log 与 exit code 保存在 `runs/p3_c01_coalescing/`。报告已改为从该 raw run 整理，而不是依赖终端转录。
