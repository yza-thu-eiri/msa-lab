# P3-C01 GPU 实验与 Gate 计划

## 目标

在 `learn/phase3` 上完成最小 coalesced / stride32 GPU load 对照，用真实 CUDA Event 与可用 Profiler 数据解释 sector、cache/DRAM 和 latency 的边界，再与 P1-C05 Reference trace 一起进行 C01 Gate review。不启动 C02。

## 当前 checkpoint

- 已安全同步到 `origin/learn/phase3@315a9c7`，工作树原始状态干净。
- S01–S09、本地 GPU 实验和 C01 Gate 已完成；C02 未激活。

## 阶段

1. [complete] 设备、PyTorch/CUDA、`nvcc`、`ncu` 与现有实验资产预检。
2. [complete] 核对 Driver 572.16 的 Nsight Compute 兼容范围，只安装独立 `ncu`。
3. [complete] 验证 GPU Performance Counter 权限；Windows 设置最终正确应用后，真实 `ncu` counter 探针通过。
4. [complete] 与 learner 已确认的 address mapping / correctness contract 对接，准备最小实验。
5. [complete] 运行 correctness 与 CUDA Event 多样本。
6. [complete] 采集连续/stride32 的 sector、L1/L2 cache 与 DRAM 指标并解释边界。
7. [complete] 将新数据与 P1-C05 trace 分层解释，完成 C01 Gate review。
8. [complete] learner 确认后归档、更新动态状态并关闭 C01。

关闭点：A4000 的 Performance Counter 权限最终恢复，Sector/Cache/DRAM 与 Event 证据均已采集并复核；章节于 2026-11-01 关闭。

2026-10-31 learner 已在 Windows 侧修改设置并执行 `wsl --shutdown`；新 WSL 会话中原样探针仍返回 `ERR_NVGPUCTRPERM`。本机 A4000 权限排查到此停止，等待 learner 决定是否切换已有 A6000 环境。

A6000 只读 preflight 结论：SSH 即时可用，远端已有 `/usr/local/cuda-12.5/bin/ncu` 2024.2 和可用的 PyTorch 2.7.0+cu126 环境；但两张 A6000 连续三个采样点均为 100% SM，GPU0/1 分别占用约 47/23 GiB，存在长期共享作业与 root AlphaFold 作业，且无本项目 checkout。因此当前不是可做受控 profiler 实验的即开即用后端。继续排查本地 A4000 的主机权限，成本和实验有效性均优于在繁忙 A6000 上部署/采集。

随后 learner 正确应用 Windows 权限设置；A4000 的 `ncu` counter 探针通过，最小连续/stride32 实验与 evidence 已完成。当前不再受环境阻塞。

## 边界

- 冻结 P1/P2 Reference 只读。
- 不把理论的 8× sectors 预测写成 DRAM bytes 或 latency 实测。
- 不 commit/push，除非 learner 后续明确授权。
- 只安装独立 Nsight Compute；不安装完整 CUDA Toolkit、不主动升级 Driver、不额外安装 Nsight Systems。
- `ncu 2025.1.1` 已安装；只把 raw run 中实际采集的 sector/cache/DRAM 指标写为实测。

## 错误记录

| 错误 | 尝试 | 处理 |
|---|---:|---|
| NVIDIA standalone `.run` 下载在 16.48 MiB 处 `SSL_read unexpected eof` | 1 | 保留部分文件；下一次改用 HTTP/1.1 断点续传，若重复则换 NVIDIA APT 独立包来源。 |
| `install-linux.pl` 从仓库目录运行，因相对路径找不到 `pkg/*`，但脚本误报完成 | 1 | 检查目标仅为空目录后删除；改为从解包目录内运行脚本。 |
| 权限探针过滤 `.*sleep.*`，实际 kernel 名为 `spin_kernel`，未采到 kernel | 1 | 按 ncu 输出的真实 kernel 名重跑；本次不计作权限失败。 |
| `spin_kernel` 真实计数器采集返回 `ERR_NVGPUCTRPERM` | 1 | 明确的 WSL 主机侧 Performance Counter 权限阻塞；停止环境变更，不尝试 sudo/驱动调整，等待环境选择。 |
| Windows 设置修改后、未重启的 WSL 会话仍返回 `ERR_NVGPUCTRPERM` | 2 | 停止重复探针；需要 Windows `wsl --shutdown` 后建立新 WSL/驱动会话再验证。 |
| `wsl --shutdown` 后的新会话仍返回 `ERR_NVGPUCTRPERM` | 3 | 已满足明确权限阻塞与三次失败停止条件；不再变更本机环境，等待是否切换 A6000。 |
| 新实验 `py_compile` 报 bytes literal 含非 ASCII 中文注释 | 1 | kernel 尚未运行；将 bytes 内的 CUDA 注释改成 ASCII 后重跑。 |
