# P3-C04 S05 · Stage B2 Capture Driver

本目录把“采集计划”和“GPU target”强制分层：`capture_lib.py`、`probe_driver.py --plan-only`、`run_preflight.py`、validator 与 tests 都只使用 Python 标准库；只有下一轮明确批准后，`gpu_target.py` 才 import PyTorch/Triton/CUDA。

## 文件职责

- `capture_matrix.json`：Timing 30、NCU 18（另4个optional）、NSYS 13 的机器可读矩阵。
- `metrics_manifest.json`：编译资源、NCU Section/风险、NSYS timeline/完整性合同。
- `ncu_section_inventory.json`：本机 NCU 2025.1.1 `--list-sections` 的只读核验结果。
- `tool_compatibility.json`：本机 CLI 静态能力，严格区分 `SUPPORTED/UNSUPPORTED/NOT_VERIFIED/BLOCKED`。
- `probe_driver.py`：单对象 `compile|ncu|nsys|timing` 计划与获批后的不可覆盖执行入口。
- `gpu_target.py`：G1+ 真实 target；producer/correctness/JIT 在 profiler range 外，目标 eager kernel 或短 Graph replay 在 range 内。
- `compile_index.py`：按源码和实际 cache 文件 SHA-256 建立变体/IR索引；不把文件名当编译身份。
- `validate_capture.py`：检查命令、环境、退出码、模式产物合同和 hash/size；失败现场不自动重试或清理。`evidence_preserved=true` 只表示现场完整，非零退出码始终是采集 `FAIL`。
- `ncu_readback.py`：从 raw CSV/details 保存实际 Kernel、Replay Pass 与定向 section 完整性。
- `nsys_export.py`：以 SQLite read-only URI 导出 Kernel/Graph/NVTX/诊断 CSV/JSON；不修改原生报告。
- `run_capture.sh`：无 Git 操作的薄入口；与会 pull/commit/push 的历史一键 Benchmark 完全隔离。

## G0（本轮允许）

```bash
.venv/bin/python runs/p3_c04_s05_performance/b2_capture/run_preflight.py
.venv/bin/python -m unittest discover \
  -s runs/p3_c04_s05_performance/b2_capture/tests -v
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh gpu-smoke-plan
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-plan
```

以上命令不 import torch/triton，不创建 CUDA Context，也不创建 evidence run 目录。

## G1（已完成并通过独立复审）

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh \
  gpu-smoke --acknowledge-gpu-smoke
```

该命令只允许 N1024/K8 Main，顺序产生三个不可覆盖 run：JIT/compile cache、单 Main Kernel NCU **basic** 权限/filter/report smoke、3次 Main Graph replay 的短 NSYS node trace。G1 已证明权限、目标 filter、报告导出与 NSYS SQLite 可用；它不等于 G2 代表性长序列采集。

G1 的对象、N/Ksel、模式顺序、NCU `basic`、Profiler API capture range、kernel filter、launch count 和 NSYS replay 数均由 Shell/Driver 双层锁定；`gpu-smoke` 与 `gpu-smoke-plan` 拒绝任何附加参数。compile 模式不会导入 `cuda.bindings`，只有 NCU/NSYS 真正调用 Profiler API 时才延迟加载。

G1 原始证据与四层回读见章内 `S05_B2_G1_SMOKE_REVIEW.md`。

## G2 Preparation（本轮只生成计划，禁止执行）

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-plan
```

G2 NCU 固定使用八个经本机 `ncu --list-sections` 核实的 identifier：Launch、Occupancy、Scheduler、Warp State、Instruction、Compute、Memory、Speed of Light。命令不包含 `--set full`。每次实际调用只能执行一个 task，Driver 使用 checkout 级非阻塞文件锁拒绝并发；失败不重试、不清理、不继续其它 task。

六个独立命令如下；**它们是下一轮授权边界，本轮不要运行**：

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task main-n8192-k8 --acknowledge-g2
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task main-n8192-k32 --acknowledge-g2
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task selection-n8192-k32 --acknowledge-g2
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task index-n8192-k8 --acknowledge-g2
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task dense-n8192 --acknowledge-g2
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh g2-task joint-n8192-k32-nsys --acknowledge-g2
```

推荐首个实测对象为 `main-n8192-k8`：G1 已验证同一 Main Kernel 的 filter/资源身份，K8 又是理论与实测差距最值得调查的代表 case。它仍可能有大量 replay，必须先看实际 pass、报告大小和完整日志，再决定是否运行第二项。

## 关键边界

- NCU 默认单 Kernel 使用 eager launch；producer 在 Profiler API range 外。Joint NCU Graph 是 optional，不能用 `launch-count=1` 猜目标节点。
- G2 报告大小合同：运行前至少 8 GiB 可用空间；NCU `.ncu-rep` 允许 1 KiB–2 GiB，NSYS `.nsys-rep` 允许 1 KiB–1 GiB。越界时 validation FAIL，但原始现场保留。
- NSYS 只捕获3次已构造 Graph replay；JIT、correctness、warmup不进入 trace。
- Dense 由 Flash-only SDPA 上下文 fail-closed；实际 vendor kernel 名和二进制身份必须由G1报告回读，不能假设有Triton TTGIR。
- `capture_matrix.json` 中 Joint Graph、`cache_none`、`source_sass` 四个 Optional NCU 条目当前全部为 `NOT_READY`；G0 会证明它们不能生成可执行命令。它们不是 G1 blocker，但必须在 G3 前实现专属命令与回读合同，或从 G3 范围中明确移除。
- 原始 `.ncu-rep/.nsys-rep` 默认只在本地 `b2_evidence/<run_id>/` 保存，不自动进入普通Git。
