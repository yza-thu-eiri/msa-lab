# P3-C04 S05 · Codex Local Handoff — Stage A Benchmark 准备

> **READY FOR LOCAL PREPARATION ONLY**。用户批准 S05 方案固化与 Codex 工程准备；**尚未授权 Codex 运行 GPU/编译 CUDA/执行 Benchmark 或自动提交代码**。完整测量合同见 [S05_BENCHMARK_DESIGN.md](S05_BENCHMARK_DESIGN.md)。S04 GPU stdout 通过，但历史 raw-run 归档尚待本地核验，C04 Chapter Gate 未关闭。

## 0. 原 checkout、远端、冻结边界

1. 必须在 learner 已使用的原始 Codex **Local** checkout 工作；打印 pwd、git rev-parse --show-toplevel、git branch --show-current、git status --short --branch、git worktree list，并核对 branch=learn/phase3 和 docs/course_context/CURRENT_STATE.md。不可自行创建 worktree/clone/branch、checkout、reset/clean/stash；保留已有 .vscode/settings.json 与其他用户备份/未跟踪文件。发现同名待编辑文件已存在、与远端冲突或无法安全 fast-forward 时停止并报告，不覆盖。
2. 读 AGENTS.md、docs/learning/COACHING_PROTOCOL.md、当前 CURRENT_STATE.md、本 Handoff、S05_BENCHMARK_DESIGN.md、C04 TASK、C03 S05_TIMING_ROUND2.md。若远端新文档在当前 branch 上而本地滞后，只能在核实不损坏用户工作树后进行安全 fast-forward。项目 .venv/bin/python 只作存在性预检，不安装/升级。
3. 只在新目录 runs/p3_c04_s05_performance/ 中添加 Stage A Benchmark Host/Cache helpers 和 raw runner，尽可能复用旧 C03 benchmark 计时函数思想；允许添加必要 Stage A README/设计说明在该目录。**禁止修改** learner-owned C04 sparse_main_forward_kernel、C03 Index/Selection Kernel、C02 Dense FA2 Kernel、P2 frozen references/support、src/msa_lab/kernels/、旧 S03/S04 raw runs 与已有 C03 benchmark 脚本。不可将新调优伪装为“Benchmark plumbing”。
4. 不运行任何 CUDA GPU 计算（包括 Triton JIT compile、nvidia-smi 可以仅静态读取，但优先不查询 GPU）、不做 perf/NCU/Profiler、不触发 SDPA CUDA 执行；静态的 py_compile、bash -n、git diff --check 可以。完成后停在 Review；不擅自 git add/commit/push 本地代码、不自动改课程状态。

## 1. 先做静态接口调查，不猜测

- 从现有 C03 benchmark.py 复用 launch_index/launch_selection 的预分配风格，适配 **数学 block_size=16** 而非把过去 64 的参数硬编码；Index 初始 BLOCK_K=64、Index didx=32、Selection Ksel=8。
- C04 Host sparse_main_forward 每次分配 Output/LSE，而 GPU kernel-only Bench 需要**预分配 O/LSE 并直接调用已存在的 sparse_main_forward_kernel**；新 Host adapter 只处理 launch grid/strides/参数，不复制 Kernel 本体。检查 G=8<=BLOCK_M16、D=BLOCK_D64、block_size=BLOCK_N16；正向 spot-check 用独立 S04 Host/Oracle。
- Dense SDPA：在 BENCH 入口中转换 Q/K/V 从 BNHD 到 BHND 的 layout/view，禁用 Dropout、is_causal=True，使用 enable_gqa=True；必须通过 sdpa_kernel 显式请求高效 CUDA backend，**不要静默允许 Math fallback 或显式 K/V repeat**。实际 Torch 2.11/A4000 支持需由 learner 后续预检 GPU。若形状、strides 或 Graph capture 与 Flash backend 不匹配，程序应有可诊断失败，不可悄悄更换 Baseline。记录 Dense Public API 是否分配输出、是否含 LSE，Main vs Dense 的额外成本口径限制。
- 不在每个测量调用内部做 validate_fixed_block_ids（它包含 Python loops 与同步），也不把 Fixture 构造/Oracle/Graph capture 算进 Kernel-only 计时；这些应在独立预检阶段。

## 2. Stage A 只准备最小对象与测量功能

固定对象：Main-only、Dense SDPA、Index-only、Selection-only、Full Joint；共同 B1/N4096/Hq32/Hkv4/G8/D64/Didx32/block16/Ksel8，必要时提供 N1024 预检档。

输入：同一 main Q/K/V 供 Main 和 Dense；独立 Qidx/Kidx；seed 可复现。Main-only 的合法 metadata 用一次 C03 Producer 生成后缓存于已分配目标；Full Joint 每次确实 Index→Selection 生成当前 metadata，Main 使用它。加实际有效 token support 和 causal denominator 统计；注意没有资料表明某次固定 metadata 为稀疏率常数。

- **Normal**：单次和/或连续 K 次普通提交，GPU Event 及 Host Wall 两者分别标注，保存 raw samples 与样本顺序。采样顺序交错，不把一次事件的不可解释异常作为稳定结论。
- **Single Graph**：每张图一个逻辑对象；预热、capture、校验均计时外；重放时 GPU Event 和 Host Wall 两个口径。用 sentinel + 与静态 Reference spot-check 防止空图/旧输出误判。
- **Batched Graph**：先给可配置逻辑 calls（如 10 或 20，**不要固定 200**）捕获/复用，一次 replay；只做 Hot；记录 total 与摊销、Graph 内真实节点数/输入地址及相同输出复用是否存在。绝不把图外一次 eviction 假称图内每个调用都 Cold。
- **Triton cross-check**：对其中 Main-only 和 Dense 可用时，调用本地 triton.testing.do_bench / do_bench_cudagraph；先只读核对版本源码中是否 flush cache、rep/warmup 单位与同步；结果独立标签，不与自写 Event/Graph 误作同口径。
- **L2**：Hot 基线 + Normal/Single Graph 的 Eviction attempt（在 Event/Wall 计时**外**，且与目标顺序提交）；加一个 Normal Rotating pool（不同 GPU 地址，真实活跃工作集超过设备 L2，大小先做预算）。Eviction buffer 的实际大小以 A4000 L2 动态识别/合理探测为先；只读遍历避免 zero_ 的 Dirty Cache Line 回写污染。若没有可靠的 GPU 侧 Eviction 实现/可验证机制，允许保留未实现并报告 blocker，**不得标记 Cold PASS**。不可以清理 Joint 内部 Index→Selection→Main 的缓存。
- **可复现性与稳定性**：preallocated buffers / shapes / dtypes / strides / backend / input pool bytes / graph captures / cache label / logical_calls / include_copy / clock/temperature / GPU util，每轮 raw sample；用足够预热但不依赖“固定 1000 次一定稳定”；对明显分簇或漂移保留样本、不要静默滤掉。

## 3. 实际运行前的必需 correctness/stop Guards（Codex 只实现、不执行）

1. 先确保 N1024 可编译通过、单对象及联合链路正确，再进入 N4096。对 Midx 无 NaN、Selection 与相同 Midx 的 frozen select_topk_blocks 精确一致，metadata canonical/local/causal；对 Main O/LSE 选定 Query/Head 用冻结 Oracle Spot 对照；GPU Dense causal GQA 走**确证的高效 CUDA 后端**且 Output 与正确性 Reference 对齐。
2. 每种 Graph Replay 前 Sentinel 检查 Main/Dense/metadata 真正被重写；确认重放时不是 Python 只运行捕获代码、不是空图，严格保证 input buffer lifetime。若不支持对某一输出植入 sentinel，提供等价可审计证明。
3. Eviction buffer 内容实际被 GPU 读取、读有 side effect、操作位于 Event 之前的同一 stream；若 GPU 侧读时钟/NRU 状态未验证则结果只能写 attempted cache eviction，不得断言完全 Cold。
4. Auto skip：OOM、后端 fallback、graph capture fail、Selection NB256 compile/resource fail 都应形成明确的失败日志并停止当前对象；不可自行降低 N、Ksel、换算法或放宽 correctness tolerance。
5. Stage A 后不自动跑 Stage B 大规模全矩阵。特别 N8192→Nb512、Midx 64MiB（B1,Hkv4,FP32）的资源边界只需在方案中预检，不做 GPU 测试。

## 4. Raw Runner 与输出合同

准备单独 wrapper，如 runs/p3_c04_s05_performance/run_stage_a.sh，保留：
- 唯一且不可覆盖 run_dir、实际 command/cwd、branch/git SHA/status、nvidia-smi/torch/CUDA/Triton/Python/driver、输入几何、SDPA backend、clock/temp/GPU util（before/after）、源文件 snapshots + sha256；
- raw_samples.csv/json（至少 mode/object/cache/window/logical_calls/bytes/pool/round/sample_order/gpu_event_us/host_wall_us/exit）、summary（P10/median/P90）、correctness.json（与 Stage A 对应的 smoke/spot check）、stderr+stdout、exit_code.txt；
- 若发生错误，保留已产生的 evidence 和真实非零 exit；参考 C03 run_timing_round2.sh 的 PIPESTATUS/失败保留处理，不因 tee 或外围采集失败伪造 PASS；
- Host/Graph benchmark 的缓存/输入条件都在每条结果里明确记录，单位统一为 µs，不能将 ms 输出不加转换直接混入结果。

## 5. S04 证据归档 inventory（仅查看，不自动提交）

在原始本地 runs/p3_c04_sparse_main_learner/ 查找此前 E/F 各一次 raw-run 目录，核对两份 stdout_stderr.log、exit_code.txt、command/environment、source_snapshot 和 source_sha256；**只做文件存在性/内容一致性清单，不删改、重跑或未经授权推送**。若两份都齐，报告可供 learner 归档的目录；若缺失，明确哪些证据不足。不把本任务变成 S04 新一轮正确性测试。

## 6. Codex 停止与交付

只交付 Stage A 的非侵入性机械 Bench 准备，不运行 GPU、不提交：原目录+branch+dirty 状态；文件列表/diff；已复用的 launch/API、Dense 后端待验证点；缓存控制读执行及验证计划；预期 GPU/memory 预算；py_compile/bash -n/git diff --check 的**真实**结果；一条 N1024 预检命令与一条 N4096 Stage A 运行命令（以实际生成入口为准）；可核验 raw-run 目录格式和 S04 原始证据 inventory。停止等待网页 GPT Review 和 learner 实际运行授权。
