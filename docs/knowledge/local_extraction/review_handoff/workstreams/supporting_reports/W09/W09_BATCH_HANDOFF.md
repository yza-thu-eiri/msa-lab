# W09 批次交接

- Stage A 状态：`DONE_WITH_GAPS`
- catalog rows：1501（每个 source observation 仅一行）
- session sources：61；Stage F 后可读项目 session：52；已读但非项目：9
- 重点 hash：4/4 与历史 expected 值一致
- 后续消费者：W04/W05/W06 按 `workstream` 和 `actual_alias` 选源；W01/W03/W08 已复用 recovery/session 索引完成再审计。
- 禁止事项保持：不重扫整个 runs/session 根，不加载 checkpoint，不把 raw 文件写进 Git。
