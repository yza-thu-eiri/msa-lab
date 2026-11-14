# P3-C04 S05 · Stage B2 Profiling Capture Preflight Report

## 结论

`READY_FOR_GPU_SMOKE`

G0 Static / Mock Preflight 已完成；本轮没有 import PyTorch/Triton、没有创建 CUDA Context、没有运行 Benchmark/JIT/NCU/NSYS target/Graph Replay。该结论只表示采集系统已具备进入一次受控 G1 的条件，不表示 profiler 功能已在当前 WSL/A4000 上实测通过，也不激活 Stage C 或关闭 C04 Gate。

## A. 环境与版本

- checkout：`/home/ziang/src/work/msa_lab_seed_v0.2/msa_lab_seed_v0_2`
- branch / HEAD：`learn/phase3` / `0ea1610479b7e9b6e97247b9683361ce06cb50fc`
- WSL2 Ubuntu 26.04，kernel `6.6.114.1-microsoft-standard-WSL2`
- RTX A4000 / SM86 / 16376 MiB；Windows driver 572.16；`nvidia-smi` CUDA 12.8
- Python 3.12.13；PyTorch package 2.11.0+cu128；Triton package 3.6.0（均用 package metadata/version file 查询，没有 import）
- NCU 2025.1.1；NSYS 2026.6.1.251
- NSYS process-tree CPU profiling自检OK；system-wide/LBR/高精度IP sampling不可用。
- Counter权限、NCU真实pass数、Graph profiling、NSYS node trace、GPU metrics、Dense实际kernel名、Triton实际IR/cache仍为 `NOT_VERIFIED`，等待G1。

同步前本地分支落后12 commits且有用户dirty state。经路径交集检查后执行唯一获准的`fetch + merge --ff-only`；远端9个变更路径与本地变更交集为空。同步前后用户文件路径集合、SHA-256和Git index entries完全相同。

## B. 工程交付

- `capture_matrix.json`：30 Timing、18 NCU、4 optional NCU、13 NSYS。
- `metrics_manifest.json`：编译资源、NCU sections/categories/风险、NSYS timeline/完整性。
- `tool_compatibility.json`：真实CLI静态能力与四态结论。
- `capture_lib.py` / `probe_driver.py`：stdlib-only plan、不可覆盖Run ID、命令生成、双重执行Gate、失败保留。
- `gpu_target.py`：G1+ 独立GPU target；producer/correctness/JIT在range外，目标eager kernel或短Graph replay在range内。
- `compile_index.py`：按真实cache artifact与源码SHA去重索引TTIR/TTGIR/LLIR/PTX/Cubin/metadata。
- `validate_capture.py`：命令、环境、退出码、成功报告、大小与SHA-256验证。
- `run_preflight.py` / `tests/`：纯CPU矩阵、dry-run、失败/损坏/覆盖/历史兼容测试。
- `run_capture.sh`：无Git副作用入口；与历史自动pull/commit/push runner隔离。
- `README.md`：G0/G1命令、原始文件阅读顺序和证据边界。

未触碰learner-owned Index/Selection/Main Kernel、Frozen References、历史 raw evidence或`CURRENT_STATE.md`。没有commit/push。

## C. 实验准备

- Timing：6配置×5对象=30；复用既有独立进程Harness、10s预热、3×20 samples、每sample 10 hot Graph replay，共1800 raw samples。Joint直接测量，不加总分段median。
- NCU：18个默认单Kernel任务；producer在Profiler API range外，单个匹配eager target在range内。`launch-count=1`只对匹配filter计数；实际kernel identity必须报告回读。Joint Graph/cache/source-SASS为optional。
- NSYS：13个任务；JIT/correctness/Graph capture在range外，只trace 3次Graph replay，`cudaProfilerApi`控制窗口，node trace + NVTX，导出`.nsys-rep`和SQLite。
- 编译身份：run spec + source SHA +实际cache artifact SHA；同SHA去重，不把文件名当variant。Dense只记录Flash-only policy和实际vendor kernel/binary证据，不假设TTGIR。
- 每个run不可覆盖，保存command/environment/source hashes/correctness/input seed+tensor hash/shape/stride/metadata snapshot/stdout+stderr/exit code/raw reports/derived exports/validation hashes。失败不重试、不清理。
- `/`当前约851GiB可用；G1容量无静态阻塞。NCU full静态估计5895 metrics，故G1只用basic验证权限/filter/export，Review后才决定full或定向Sections。

## D. 静态测试

以下命令均exit 0：

```text
PYTHONPYCACHEPREFIX=/tmp/... .venv/bin/python -m py_compile b2_capture/*.py b2_capture/tests/*.py
bash -n b2_capture/run_capture.sh
.venv/bin/python b2_capture/run_preflight.py
.venv/bin/python -m unittest discover -s b2_capture/tests -v
bash b2_capture/run_capture.sh gpu-smoke-plan
git diff --check
```

观测：preflight `PASS`，61个enabled plans；历史Timing `30/30`；`gpu_actions_executed=0`；`torch=false,triton=false`；10 tests `OK`。非法object exit2、无GPU ack execute exit1、shell无ack exit2，均未创建run目录。mock覆盖了Run ID不可覆盖、失败exit/log保留、缺报告、损坏manifest、compile artifact SHA去重和文件hash index。

`ruff`与`shellcheck`本机未安装，未自动安装；其缺失不是G1 blocker。Python/Bash自身语法检查已通过。

## E. G1唯一推荐命令

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh \
  gpu-smoke --acknowledge-gpu-smoke
```

它只运行N1024/K8 Main，依次执行：真实producer+correctness+JIT/compile cache；单Main eager kernel的NCU basic权限/filter/report smoke；3次Main Graph replay的短NSYS node trace。成功时产生三个独立`b2_evidence/<run_id>/`，包括compile artifact index、`.ncu-rep`+CSV/details、`.nsys-rep`+SQLite及完整身份/退出码/validation。

先人工查看每个run的`command.txt`、`stdout_stderr.log`、`exit_code.txt`、`validation/validation.json`；再打开compile index、NCU实际kernel/sections/pass/warnings和NSYS Graph node/kernel顺序/窗口/dropped-events。任一项不匹配即停在G1，不进入G2。

副作用：创建本地CUDA Context、执行少量Index/Selection/Main correctness/JIT、NCU kernel replay和3次Graph replay；生成本地报告并占用磁盘。不会执行Git操作，不会覆盖既有run，不会自动提交或上传大型报告。
