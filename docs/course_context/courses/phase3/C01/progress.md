# P3-C01 GPU 实验 Progress

## 2026-10-31

- 观察：初始主工作树在 `knowledge/local-codex-extraction@1ddabdb`，干净；另一 detached worktree 也干净。
- 观察：`git fetch --prune origin` 发现 `origin/learn/phase3` 已前进到 `315a9c7`。
- 动作：切换至 `learn/phase3` 并用 `git merge --ff-only origin/learn/phase3` 安全快进 27 个提交。
- 观察：同步后分支与远端一致，S09 理论已交接，GPU 实验与 Gate 待完成。
- 观察：`.venv` 的 PyTorch CUDA 在 RTX A4000/SM86 上可用；驱动 572.16，预检时 GPU 负载低。
- 观察：本机缺少 `nvcc`、`ncu`、`nsys`；存在 Python NVRTC/Driver bindings，可以继续最小真实 CUDA 实验，但 Nsight hardware metrics 当前不可观测。
- 观察：P1-C05 的三份本地 Chrome trace JSON 仍存在，无需为 C01 全面重跑。
- 学习检查：learner 已正确追踪连续与 stride32 的前四个读地址/值；当前澄清两个 kernel 是不同的合法排列语义，应各自对照 Reference，不应直接比数值相等。
- 用户确认继续使用本地 RTX A4000，并授权检查、安装兼容 Driver 572.16 的独立 Nsight Compute；明确禁止安装完整 CUDA Toolkit、主动升级 Driver 或额外安装 Nsight Systems。
- 兼容性核对：官方资料支持在 WSL2 内安装 Linux x86_64 独立包；选定与当前 CUDA 12.8 runtime 对齐的 Nsight Compute 2025.1，待取得官方 standalone 安装包并验证真实计数器访问。
- 下载尝试 1：官方 413 MiB standalone `.run` 下载到 16.48 MiB 后 CDN 连接以 `curl: (56) SSL_read unexpected eof` 中断；未执行安装，部分文件保留用于断点续传。
- 用户提供的完整安装包大小 433,112,184 bytes；Makeself 内建 MD5 完整性检查通过，SHA-256 为 `1399b9ed0a5695016b74a855a465507ade5b1ebabbfb3d387a2c97e5fe82f195`，内嵌标识为 NVIDIA Nsight Compute。
- 安装尝试 1：从仓库目录调用内嵌脚本，脚本因相对路径找不到 `pkg/*`，但误报完成；目标无 `ncu`，下一次从解包目录运行。
- 安装完成：从解包目录将 standalone Nsight Compute 2025.1.1 安装到用户目录，并建立 `~/.local/bin/ncu` 链接；`ncu --version` 返回 2025.1.1.0 build 35528883。未安装 Toolkit、未修改 Driver，`nsys` 不在 PATH。
- 权限探针尝试 1：过滤名误写为 `.*sleep.*`，ncu 报告实际 kernel 为 `spin_kernel`，因此没有采集；这不是权限结论。
- 权限探针尝试 2：按 `spin_kernel` 重跑，ncu 成功连接目标进程后返回 `ERR_NVGPUCTRPERM`；已按用户预设停止环境折腾，未尝试 sudo、Driver 变更或继续指标采集。
- learner 报告 Windows 权限设置完成后，原样探针尝试 3 仍返回 `ERR_NVGPUCTRPERM`；当前 WSL 会话未获得新权限。按边界停止重复测试，等待 Windows `wsl --shutdown` 后重新进入环境。
- learner 执行 `wsl --shutdown` 后，原样权限探针尝试 4 在新会话仍返回 `ERR_NVGPUCTRPERM`。按预设边界停止本地 A4000 环境排查；没有 Sector/Cache/DRAM 实测数据。
- A6000 只读 preflight：SSH、双 A6000、远端 ncu 2024.2 和 vLLM PyTorch/CUDA 环境可用；但两卡连续采样均 100% SM，存在长期共享任务和 root AlphaFold，且无本项目 checkout。未提交 GPU workload、未终止任何进程。
- 决策：当前继续排查空闲 A4000 的 Windows/WSL Performance Counter 权限；不在满负载 A6000 上采集会被污染的 profiler/latency 证据。
- A4000 权限最终验证通过：同一 `spin_kernel` 探针完成 1 pass，实测 `sm__cycles_elapsed.avg=1,002,132.67 cycles`。
- 新建最小 NVRTC coalescing probe；首次 `py_compile` 因 bytes literal 内含中文 CUDA 注释失败，尚未执行 kernel，已定位为语法层问题。
- 修复 bytes literal 注释后，`py_compile` 和 8-tile 窄 correctness/timing probe 通过。
- 初次完整实验使用 32,768 tiles、128 MiB 输入/输出、block 256、10 次预热和每 kernel 30 个 Event 样本；两个 correctness 均 PASS。随后由 wrapper 保存的正式 raw run `20261031_215115_6701` Event median 为 0.688128 / 0.697120 ms。
- Nsight Compute 采集完成：contiguous/stride32 为 4/32 L1 load sectors per request；stride32 87.5% load sectors 在 L1 命中；两者 L2 read sectors 与 DRAM read bytes 相同。
- 新增 `evidence/p3_c01_coalescing_ncu.md`，记录环境、命令、原始 Event 样本、counter、解释与未证明边界。
- 2026-11-01 Gate 复核：从 raw run `20261031_215115_6701` 独立重算 30 个 Event 样本和 sectors/request、L1 hit、L2/DRAM 关键数值，与 evidence 主结论一致；`py_compile`、wrapper `bash -n` 和 `git diff --check` 通过。
- 修正 evidence 中两处机械文字：原始 ncu 日志显示 4 passes，Event 中位数比为约 1.3%；同步更新 S09 learner notes，不再错记 GPU 实验未运行。
- 将“先存 raw、再做 derived 学习整理”写入 `COACHING_PROTOCOL.md`；新增 `run_coalescing_probe.sh` 与 GPU README。
- wrapper 小规模验证 run `20261031_215052_6370` 完成，六个预期文件齐全；随后默认正式 run `20261031_215115_6701` 完成并成为 `latest`，报告已对齐该 raw run。
- 2026-11-01 learner 要求最终回顾，并授权在无 blocker 时结束；复核未发现新的 correctness 或性能归因 blocker。P3-C01 Gate 关闭，C02 保持 `planned_not_active`。
