# P3-C05-S03 · Gluon Reuse Benchmark

**状态：新机械脚手架已提交，GPU/Profiler 尚未由 learner 执行；不宣称时延、编译资源或加速已验证。** 教学合同见 [S03 Start Card](../../docs/course_context/courses/phase3/C05/S03_START_CARD.md)，C04 计量边界见 [isolated protocol](../p3_c04_s05_performance/ISOLATED_BENCHMARK_PROTOCOL.md)。

## 本地执行入口

从既有 checkout 根目录运行。确认分支、设备占用和工作树，不切换分支、不自动修改频率或安装依赖。共享设备禁止未经许可锁频。

```bash
git pull --ff-only origin learn/phase3
nvidia-smi

# CPU-only 参数检查（不 import torch、不创建 CUDA context）
.venv/bin/python runs/p3_c05_s03_reuse_performance/benchmark_reuse.py --plan-only --case n4096k8 --pair q

# 先小规模 smoke，验证实际 Kernel/Oracle/Graph；保存并显式上传本次 run
CUDA_VISIBLE_DEVICES=0 bash runs/p3_c05_s03_reuse_performance/run_s03.sh --push --case n256k2 --pair q --smoke-only

# smoke 输出审查通过后，进行第一次正式热时延对照
CUDA_VISIBLE_DEVICES=0 bash runs/p3_c05_s03_reuse_performance/run_s03.sh --push --case n256k2 --pair q
```

`--push` 必须放在 runner 的第一个参数位置；不加则只保留本地 raw run。只有在 learner 已确认相应 GPU 编号时才用 0，可用 GPU UUID 替换。runner 只检查当前分支和远端版本，拒绝受保护源码脏改，不自动 pull/merge、不清理本地改动。显式 push 只提交本次 run 目录（失败 run 也保留真实 stderr/exit code），Git 冲突、日志问题或凭据扫描异常时保留本地现场。先读原始日志，再解释结果。

后续候选配置按需要**一次只执行一组**，新配置先 smoke：

| case | N | Ksel | 用途 |
|---|---:|---:|---|
| n256k2 | 256 | 2 | S02 原 Fixture |
| n4096k2 | 4096 | 2 | 放大 CTA/工作集 |
| n4096k8 | 4096 | 8 | 放大循环及 Q reuse 深度 |

固定 B=1/Hq=32/Hkv=4/D=64/block=16；N4096 两组 Q/K/V 使用相同 seed 和生成顺序，K8 support 包含 K2 support。新增 metadata 选择 local + 从 C04 remote anchor 开始的互异历史块并升序，count=min(Ksel, local_block+1)。这是 synthetic fixed-support workload，不是实际 routing 分布。n256 直接使用冻结 C04 Fixture。Ksel 只是容量，实际循环次数看 valid_count histogram。

`--pair q` = Baseline / Q Hoisted；`--pair gqa` = Q Hoisted / Low-Reuse。第一轮只跑 q。GQA 对照保留 M16，CTA/名义 MMA/Cache 等混杂不可归因给单一 K/V sharing。无需自动扫矩阵。

## 计量合同

- 同一进程、同一物理 GPU、同一组预分配 Q/K/V/metadata/O/LSE 地址。两个 Graph 独立 capture，均直接调用原 JIT Kernel，不进入旧 forward() 的验证/分配/初始化。只保留 1 个实际 graph node，capture 后显式 instantiate；每个 graph 均检查 NaN sentinel overwrite。
- n256 双冻结 Oracle 全量交叉核对与 Kernel O/LSE；N4096 检查全部输出 finite、独立 FP32 selected-row spot（边界及多 query、所有 heads）、两个变体全量 O/LSE 互比。Spot 不是全量独立 Oracle。容差不放宽。所有检查、编译、输出分配、Graph capture 均在计时外。
- 默认 3 cycles，ABBA/BAAB 交替；每 block 单独 2s Graph prewarm（可用 --warmup-seconds 10 延长），20 samples，每 sample 10 次 single-call graph replay，Event elapsed/10，单位 us。每次 Event 同步；不是冷请求或 Host Wall，不测 Index/Selection/Joint/训练。
- 默认 hot same-address，不做 eviction。可加 `--evict` 在每 block 的 warmup 前进行 C04 eviction_attempt；不进入计时。无法自动探测 L2 时需 --l2-bytes 指定，默认 multiplier=4。即使开启，测量仍是 warmup 后 hot，不保证 cold L2。
- 设备频率默认不改。若 learner 在独占设备手动锁频，应检查实际支持值、功耗/温度限制并记录锁频命令，跑完恢复。记录 nvidia-smi 在各 block 前后状态；这是离散观测，不证明在 kernel 内始终无降频。状态查询失败不是性能 PASS。
- 各 cycle 比较两个 A block 与两个 B block 中位数的均值，保留 within-cycle drift 和 b/a。**脚本不自动判断优化成功**；先看重复性、设备状态和可辨识差异，再决定是否查 SASS/NCU。n256 若差异不可分辨，可按独立研究问题转向 n4096k2、n4096k8。
- 可加 `--dump-ir` 保存实际 TTGIR/PTX；未收集 SASS/NCU，不假定物理指令变化或真实性能收益。

## Raw artifacts

每次独立 run 目录：
- command.txt / execution.txt / source_sha256.txt / exit_code.txt / stdout_stderr.log：原始命令、源码身份、退出状态和输出。
- device_before.txt / device_after.txt：设备与进程信息。
- manifest.json：输入 SHA256、实际 valid_count 分布、GPU/软件/地址/测量合同、执行状态。
- correctness.json / resources.json：独立数值检查范围、全量变体互比、实际 Graph 节点和编译资源。
- samples.csv：逐样本 us/replay；blocks.json：每 block 分布和设备状态；paired_cycles.json：配对及 drift。Smoke 不生成计时文件。
- 可选 variant.ttgir / variant.ptx。

检查完成且退出码 0 仅代表执行完成、待人工性能审查；失败保留原始目录，不自动重试或补写数值。
