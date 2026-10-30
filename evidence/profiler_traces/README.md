# C05 Profiler Traces

本目录保存 `benchmarks/reference/benchmark_forward.py` 生成的本地 Chrome
trace。JSON 文件体积较大且包含一次运行的易变计时数据，因此不会提交到
Git；运行 benchmark 可以重新生成。生成后的文件可直接用 Perfetto 打开。

当前学习实验会分别生成 Dense、masked-dense 和 gathered-sparse 三份 trace。
正式延迟结论仍以 CUDA Event benchmark 为准，trace 只用于解释 CPU/CUDA
调用关系、同步、内存事件和 kernel 时间线。
