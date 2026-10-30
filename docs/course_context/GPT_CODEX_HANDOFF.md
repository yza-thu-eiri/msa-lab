# GPT ↔ Codex 课程交接操作合同

> 双端共享协议。使用现有 `AGENTS.md` 和 `COACHING_PROTOCOL.md`，本文件只补充**同步动作与完整性边界**，不建立第二套课程状态。

## 交接包只有五个字段

```yaml
branch: learn/phase3                 # 本例为正常学习分支；整改期仅在 chore/... 工作
commit: <已 push 的完整 Git commit SHA>
owner: GPT | Codex | learner
entry: <当前相关文件路径>
evidence_boundary: <已完成 / 未完成 / 假设 / 未同步>
next_consumer: <另一端要先看什么、做什么>
```

不必每次把这五个字段机械输出给 learner；它们用于保存**可验证的跨端交接事实**。如果没有新的持久化内容，通常不需要产生交接提交。

## GPT → Codex

1. 查 GitHub 分支 head、`CURRENT_STATE.md`、章节 `TASK.md`，从 Review 找出实际讨论过的机制和个人难点。
2. 若任务是纯概念教学，不动源码；在单元结束时整理 Review，并在跨端需要时提交。
3. Codex 将 **学习结论当作理解线索，而非代码已通过或 GPU 已测的证据**。算法正确性仍由对应的独立 Oracle、测试和实际实验验证。
4. 移交时注明目标文件、理论条件、已知不可假定的硬件成本；最小任务不一次性列全章 TODO。

## Codex → GPT

1. 在本地执行 `git status --short`、`git branch --show-current`，确认无意外脏文件/冲突；不因读取到 GPT 文档自动覆盖本地未提交修改。
2. 对被允许修改的 learner-owned 源码严格遵循 `AGENTS.md` 权限。将实际运行命令、输出与硬件/输入条件写入既有 `progress.md`；将解释结论、竞争假设和重要设计取舍写入 `findings.md`。
3. 提交并 push 之后，给 GPT 可查的 branch/commit、证据路径与尚未验证项；不要只说“好了”。
4. GPT 在收到交接时重新读取该 commit 对应材料，先区分运行事实、模型解释和未完成项，再讲下一步。

## 单元 / 章节 / 阶段切换

- **Study Unit**：先按 `COACHING_PROTOCOL` 收束该单元 Review；允许缺少正式实现，只需标明学习证据等级。
- **Chapter**：必须真实通过 Gate 且经 learner 明确确认，才生成章节 Closure/Handoff 并改 `CURRENT_STATE`。
- **Phase**：技术成果总结 + Learner Retrospective + 少量知识保持矩阵更新；不自动把已学习升级为长期间隔记忆成功。

## 一致性和冲突处理

- **并行写同一文件**：每次写前读取当前 blob SHA，SHA 不符则停止覆盖、对比双方版本；必要时在独立整理分支解决，不允许 force push。
- **未提交/未 push**：明确标注 `local_only` 或 `conversation_only`；未落盘就不声称另一端可见。
- **不同学习分支**：查明 `CURRENT_STATE` 指向的 authority，不把 `chore` 整理分支头误报为真实课程进度，也不根据整理成果自动推进 P3-C01。
- **来源追踪**：关键知识页保留来源 Markdown 路径与必要时冻结 Git commit；代码事实注明提交，假设例子显式标明非实测。
- **本地检查限制**：GitHub 可验证远端文件与 commit，但不能证明 Codex 机器上 `.venv`、GPU、`runs/`、trace 存在。需要真实本地终端证据时不得模拟。

## 交接成功的判定

让另一端只看 `CURRENT_STATE` → 当前 `TASK` → 对应 Review → 所引用的证据文件，就能正确回答：**本章在学什么、学到哪、用户真卡过什么、哪些证据已做、下一步由谁完成**。如有疑义能回到 Archive/commit 而无需重问 learner。
