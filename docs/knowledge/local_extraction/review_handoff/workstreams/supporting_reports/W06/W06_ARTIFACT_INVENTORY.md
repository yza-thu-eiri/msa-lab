# W06 本地资产清单

- W09 W06 catalog：230 rows。
- dual-FF anchor bytes SHA `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8`，与 preparation manifest：MATCH。
- mode branch 与 sequential intervention checkpoint hash：6/6 matched；checkpoint 内容未加载。
- stage100 4-mode runs 的 config/metrics/manifest 均实存，manifest 统一报告 commit `a72ef44…`。
- `stage100_summary.json` 是时间性快照，其中 FS 尚标 `not_started`；实际 FS run、sequential manifest 和后续 schedule artifact 已完成。不得用旧快照覆盖后续状态。
- sequential/schedule/queue：manifest 实存，`sequential_queue_status=complete`，`postanalysis_queue_status=complete`。
- population：7 checkpoint 目录 ×4 JSON=28；每份 probe 为 CUDA BF16、8 sequences、768 sparse-active tokens。
- SIGILL：原失败 stdout/return-code log 未在 W09 catalog 找到；`c07_sigill_repro.../batch_0.json` 是成功重放产物，不是失败原文。
- Gate 77 tests：W09 catalog 未找到 pytest stdout/CI log；仅 tracked Gate progress 报告 `77 passed in 9.96s`，证据等级 `DOCUMENT_REPORTED`，本轮未运行测试。
