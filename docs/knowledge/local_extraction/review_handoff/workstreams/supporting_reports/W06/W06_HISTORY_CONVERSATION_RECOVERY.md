# W06 历史/会话恢复边界

W09 session 索引中有 4 个可读 JSONL 含 C07 locator，其中 2026-10-22 的项目会话包含大量 C07 技术事件；其余较早历史候选多为本轮不可解压 `.zst`。本文件不复制原话，只确认可复查 locator 存在。

可由 tracked progress 与实存 artifact 对齐的时间线：dual-FF 准备与 mode-only intervention → 四态 stage100 → SF 在 20010 切 SS → FS 在 20100 endpoint fallback 切 SS → 同步 SS 补 20100→20200 tail → 首个 population audit 曾报告 exit -4/SIGILL → 同参数重放成功 → 7×4 population 全部产出。原 SIGILL 的直接 stdout 不存在于当前 catalog，因此失败本身是 `DOCUMENT_REPORTED`；成功重放和 28 JSON 是 `OBSERVED_LOCAL/HASH_VERIFIED`。

作者归属仍不能从 commit author 自动推出。会话级 learner/Codex 行为由 Stage C3 统一抽取，本阶段只建立技术事件可对齐性。
