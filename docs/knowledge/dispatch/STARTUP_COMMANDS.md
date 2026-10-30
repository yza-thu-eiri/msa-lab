# 并行启动与交接

统一 BASE 必须是 GitHub 上 knowledge/dispatch-base **同一个完整提交 SHA**：

~~~bash
git fetch origin knowledge/dispatch-base
BASE=$(git rev-parse origin/knowledge/dispatch-base)
git worktree add -b knowledge/w01-phase1 ../msa-knowledge-w01 "$BASE"
git worktree add -b knowledge/w02-p2-index ../msa-knowledge-w02 "$BASE"
# 后续分支按 README 的精确名称逐个创建
~~~

每个 worker 读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、自己的 task card，检查 git status 和 merge-base。必须独立工作树/会话，不能同时在同一目录修改文件。

完成时必须报告 WID、branch、BASE SHA、已读/不可读源、主张数/抽检数、QA、全部变更路径、最终 commit SHA；然后 **STOP / not merged**。

不能访问 GPT 项目原始聊天或本地 Codex runs 时，应记录真实访问缺口，不要求用户提供所有历史截图。不能把实验输出上传到公开仓库作为默认工作方式。