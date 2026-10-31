# W09 溯源缺口

1. 未提供额外 runs/archive root；`NOT_PROVIDED` 不等于永久不存在。
2. Stage F 已通过系统 `libzstd` 恢复 53/53 个 `.zst`；44 个命中项目，9 个不相关。两个文件各含一行 NUL-only padding，排除后其余 JSONL 全部有效。
3. 最终 52 个项目 session 可读；仍只代表授权 roots 中的 61 个 source，不代表所有历史会话。
4. run manifest 的 commit 字段只能证明 manifest 报告值，不能证明当时 worktree clean，也不能恢复 dirty patch。
5. Stage A 不重算 KL/NLL/population 指标；这些由 B1–B3 从本 catalog 选源后按各自口径处理。
6. ChatGPT 导出未提供，未扫描任何网页聊天数据。
