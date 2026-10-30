# 为什么 Sparse Reference 少算却更慢

**核心命题（device-observation + model）**：减少逻辑 FLOPs 不自动减少端到端 latency。真实链路还包含 host 控制、动态 indexing、数据搬运、kernel launch、同步和设备资源利用。

**本项目证据**：Phase 1 的 RTX A4000、小型 FP32、Ksel=2 透明 Reference 中，gathered Main 理论 FLOPs 比 masked-dense 少约 2.65×，但 Reference 更慢。Profiler 显示 Python row control、DtoH/sync、tiny kernels 与空隙。该结论只对这份透明实现和输入条件成立。

**评估路线**：分开算法 FLOPs / bytes / arithmetic intensity、设备执行 latency 与 profiler 归因，确认实际版本、dtype、shape 和计时边界；不能把 profiler 某个汇总指标当完整端到端时间。

**跨页连接**：[GQA 共享](gqa-sharing.md)决定潜在数据复用，[Support](support.md)决定实际合法 token 集，[Scan](scan-cost.md)说明同步和算法 work 的取舍。

**来源**：[P1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md)（`device-observation`，有范围限制）；[P3 Teaching Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)（`teaching-example`）。