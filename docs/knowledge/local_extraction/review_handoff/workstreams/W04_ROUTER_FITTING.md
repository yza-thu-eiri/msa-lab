# W04 · Router fitting R0–R8

事实：10 组 run 的 config/manifest/log 已审计；R4/R5/R8 的末窗聚合分别保留原始 JSONL window。R3 config seed 是 2026，源码规则导出 data seed 2027；R8 普通 train KL 与 full-pool KL 不混用。

证据：[完整数值表](supporting_reports/W04/W04_LOCAL_EVIDENCE.csv)、[seed/fairness audit](supporting_reports/W04/W04_R3_SEED_AND_FAIRNESS_AUDIT.md)、[raw windows](../runs/W04/)。

不能证明：R3 checkpoint generator state 本轮未加载；R5 退出原因未知；算法聚合不构成硬件性能结论。
