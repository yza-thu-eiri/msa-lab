# W04 Codex 私有交接

- 状态：`DONE_WITH_GAPS`
- R0–R8 与 R4-pre 的 config、manifest、metrics 均实存并已读取；所有 10 个 manifest 报告 commit `b8164e5…`。
- R4 last-20k train KL：0.2047992634（n=1000）。
- R5 last-20k train KL：0.2047722404（n=1000）；无 final checkpoint。
- R8 last-20k full-pool KL：0.2047953264（n=200），不能使用 D 组 train KL 替代。
- R6 last point train KL 0.1133800298 只属于 8 条子集。
- R8 文档 config hash 对应 source config，run snapshot hash 不同；已登记冲突。
- R3 generator-state byte equality 未在本轮复验，因为 checkpoint 禁止加载；保留 `DOCUMENT_REPORTED`。
