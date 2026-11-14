# P3-C04 S05 · Stage B2 Capture Driver

本目录把“采集计划”和“GPU target”强制分层：`capture_lib.py`、`probe_driver.py --plan-only`、`run_preflight.py`、validator 与 tests 都只使用 Python 标准库；只有下一轮明确批准后，`gpu_target.py` 才 import PyTorch/Triton/CUDA。

## 文件职责

- `capture_matrix.json`：Timing 30、NCU 18（另4个optional）、NSYS 13 的机器可读矩阵。
- `metrics_manifest.json`：编译资源、NCU Section/风险、NSYS timeline/完整性合同。
- `tool_compatibility.json`：本机 CLI 静态能力，严格区分 `SUPPORTED/UNSUPPORTED/NOT_VERIFIED/BLOCKED`。
- `probe_driver.py`：单对象 `compile|ncu|nsys|timing` 计划与获批后的不可覆盖执行入口。
- `gpu_target.py`：G1+ 真实 target；producer/correctness/JIT 在 profiler range 外，目标 eager kernel 或短 Graph replay 在 range 内。
- `compile_index.py`：按源码和实际 cache 文件 SHA-256 建立变体/IR索引；不把文件名当编译身份。
- `validate_capture.py`：检查命令、环境、退出码、模式产物合同和 hash/size；失败现场不自动重试或清理。`evidence_preserved=true` 只表示现场完整，非零退出码始终是采集 `FAIL`。
- `run_capture.sh`：无 Git 操作的薄入口；与会 pull/commit/push 的历史一键 Benchmark 完全隔离。

## G0（本轮允许）

```bash
.venv/bin/python runs/p3_c04_s05_performance/b2_capture/run_preflight.py
.venv/bin/python -m unittest discover \
  -s runs/p3_c04_s05_performance/b2_capture/tests -v
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh gpu-smoke-plan
```

以上命令不 import torch/triton，不创建 CUDA Context，也不创建 evidence run 目录。

## G1（本轮禁止，下一轮唯一推荐命令）

```bash
bash runs/p3_c04_s05_performance/b2_capture/run_capture.sh \
  gpu-smoke --acknowledge-gpu-smoke
```

该命令只允许 N1024/K8 Main，顺序产生三个不可覆盖 run：JIT/compile cache、单 Main Kernel NCU **basic** 权限/filter/report smoke、3次 Main Graph replay 的短 NSYS node trace。任何一步失败即停止，已经生成的现场保留。它不会 fetch、merge、add、commit 或 push。正式矩阵仍计划 `full`，但其 5895 estimated metrics 的 replay/pass/容量风险必须等 G1 basic Review 后再决定是否改成定向 Sections。

G1 的对象、N/Ksel、模式顺序、NCU `basic`、Profiler API capture range、kernel filter、launch count 和 NSYS replay 数均由 Shell/Driver 双层锁定；`gpu-smoke` 与 `gpu-smoke-plan` 拒绝任何附加参数。compile 模式不会导入 `cuda.bindings`，只有 NCU/NSYS 真正调用 Profiler API 时才延迟加载。

G1 后先人工打开：各 run 的 `stdout_stderr.log`/`exit_code.txt`/`validation/validation.json`。验证结果明确分四层：`file_exists`、`report_readable`、`target_identity_verified`、`key_metrics_verified`。G0 只能用 Mock 验证前两层合同；真实 Kernel/Graph 身份和关键指标均保持 `NOT_VERIFIED`，必须在 G1 回读 `.ncu-rep` 的实际 kernel/sections/pass/warnings，以及 `.nsys-rep`/SQLite 的 Graph node、kernel顺序、窗口和 dropped-event diagnostics。未完成这些回读前不得进入 G2。

## 关键边界

- NCU 默认单 Kernel 使用 eager launch；producer 在 Profiler API range 外。Joint NCU Graph 是 optional，不能用 `launch-count=1` 猜目标节点。
- NSYS 只捕获3次已构造 Graph replay；JIT、correctness、warmup不进入 trace。
- Dense 由 Flash-only SDPA 上下文 fail-closed；实际 vendor kernel 名和二进制身份必须由G1报告回读，不能假设有Triton TTGIR。
- `capture_matrix.json` 中 Joint Graph、`cache_none`、`source_sass` 四个 Optional NCU 条目当前全部为 `NOT_READY`；G0 会证明它们不能生成可执行命令。它们不是 G1 blocker，但必须在 G3 前实现专属命令与回读合同，或从 G3 范围中明确移除。
- 原始 `.ncu-rep/.nsys-rep` 默认只在本地 `b2_evidence/<run_id>/` 保存，不自动进入普通Git。
