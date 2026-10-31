# W06 · C07 双层交互与 Gate

事实：anchor/mode/intervention hash、SF/FS schedule、FP32/BF16 路径和 7×4 population 已分别审计；28 份 batch JSON 均交付。

证据：[schedule/population audit](supporting_reports/W06/W06_SCHEDULE_AND_POPULATION_AUDIT.csv)、[raw JSON/manifest](../runs/W06/)。

反证与限制：`c07_sigill_repro.../batch_0.json` 是成功重放，不是 SIGILL 失败原日志；Gate `77 passed` 没有可恢复 stdout，因此仍是 DOCUMENT_REPORTED。
