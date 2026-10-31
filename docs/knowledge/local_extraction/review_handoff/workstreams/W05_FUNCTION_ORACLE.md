# W05 · 功能损失、Oracle 与 C06-D

事实：S1/S2/S3 的分母、cohort、odd flip、Coverage、forced-local 和两类训练 run 已分开核对。大表保留完整 source hash/index，并交付 aggregate JSON、完整小表和 head/tail 审查切片。

证据：[source audit](supporting_reports/W05/W05_LOCAL_SOURCE_AUDIT.md)、[aggregate checks](supporting_reports/W05/W05_AGGREGATE_CHECKS.csv)、[raw/aggregate files](../runs/W05/)。

不能证明：mass-Oracle 不是 NTP-loss 上界；forced/unforced 当前均值不外推为普遍定理；历史 dirty state 未恢复。
