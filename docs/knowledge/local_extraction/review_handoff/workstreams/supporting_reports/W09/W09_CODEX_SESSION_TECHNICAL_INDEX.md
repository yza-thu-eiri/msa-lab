# W09 Codex session 技术索引说明

逐文件索引见 `W09_CODEX_SESSION_TECHNICAL_INDEX.md.csv`，解码完整性见 `W09_CODEX_SESSION_RECOVERY.csv`。Stage F 使用系统 `libzstd` 在内存中恢复全部 53 个压缩 session，不安装依赖、不保存明文。最终状态为 44 个 `READABLE_DECODED_INDEXED`、9 个 `READABLE_DECODED_NOT_PROJECT_MATCHED`，加原 8 个 `READABLE_INDEXED`。两个 source 各有一行 NUL-only padding；异常已登记，原文件未修改。
