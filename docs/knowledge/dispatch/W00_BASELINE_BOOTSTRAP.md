# W00：唯一并行派工基线

固定原始来源：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；新分支：knowledge/dispatch-base。本分支只增加 docs/knowledge/dispatch/ 与 AGENTS.md 的窄权限例外。不可修改 CURRENT_STATE、课程 TASK、技术 Gate、原始 Findings/Progress、src/tests。

## 退出检查

1. 十个 WID、分支名和写目录全部唯一，所有必读路径在固定源版本存在。
2. W01–W10 必须从**本基线最终的完整提交 SHA** 分支；不要从其它 worker、旧试点或动态 learn/phase3 HEAD 分支。
3. AGENTS 仅豁免文档整理时的 branch!=CURRENT_STATE.learning_branch，仍须读取当前状态、任务卡和授权约束；错误 WID/权限越界必须停止。
4. W08/W09 源访问不足时允许 PARTIAL 交付，W10 按可执行 lint/fixture 而非学习主张抽检验收。
5. W90 必须串行逐支验收/接受；最终用户再决定是否向课程分支发起 PR。

此文件不硬编码 W00 自身 commit SHA（自引用不可能稳定）；请从 GitHub 实际 HEAD 锁定。