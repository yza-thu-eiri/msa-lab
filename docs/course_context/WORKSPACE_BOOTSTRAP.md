# Reproduce the MSA Learning Workspace

本文件只负责在新机器上恢复仓库、Python/CUDA 环境与当前课程入口；它不保存任何可变 chapter 状态。

## 1. Clone / restore learning branch

Fresh clone：

```bash
git clone git@github.com:yza-thu-eiri/msa-lab.git
cd msa-lab
git fetch --prune origin
git switch --track -c learn/phase2 origin/learn/phase2
git branch --show-current
```

Existing checkout：

```bash
git fetch --prune origin
git switch learn/phase2
git pull --ff-only origin learn/phase2
```

当前学习分支与 chapter 状态一律以：

```text
docs/course_context/CURRENT_STATE.md
```

为准。

## 2. Reconstruct Python environment

Tracked environment inputs：

```text
.python-version
pyproject.toml
uv.lock
```

当前记录的 reference environment：

```text
uv              0.11.23
Python          3.12.13
PyTorch         2.11.0+cu128
CUDA runtime    12.8
pytest          9.1.1
NumPy           2.5.1
GPU             NVIDIA RTX A4000 / SM86
```

恢复：

```bash
uv python install 3.12.13
uv sync --extra dev --locked
```

不要在机器之间复制 `.venv`。

验证软件身份：

```bash
.venv/bin/python -c "import torch, pytest, numpy; print(torch.__version__, torch.version.cuda, pytest.__version__, numpy.__version__)"
```

## 3. Verify CUDA / repository health

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); print(torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest -q
```

历史 latency / profiler evidence 与记录时的 A4000/SM86 绑定；相同 Python/PyTorch 版本不代表不同 GPU 上的 timing 可直接比较。

## 4. Restore Codex learning context

Repository-scoped skills 位于：

```text
.agents/skills/
```

正常恢复课程只读取：

```text
AGENTS.md
-> docs/course_context/CURRENT_STATE.md
-> docs/learning/COACHING_PROTOCOL.md
-> CURRENT_STATE.active_task
-> 当前 task 明确需要的 source / compact handoff / API notes
```

若当前工作是复杂多步任务并使用 `planning-with-files`，再读取：

```text
CURRENT_STATE.active_planning/
  task_plan.md
  findings.md
  progress.md
```

不要默认加载历史 routing/startup/transition 文档、已完成 chapter task、Foundation 资料、future chapter 或 acceptance assertions。

`planning-with-files` 会优先解析 `CURRENT_STATE.md` 中的 `active_planning`；只有项目未声明 planning workspace 时才退回 project root。

## 5. External / intentionally untracked state

不要提交或跨机器复制：

- `.venv/`；
- credentials、SSH keys、connector authorization、user-level Codex config；
- 大型 profiler trace JSON；
- `runs/`、checkpoints、model weights 与 `.gitignore` 排除的 runtime evidence。

## 6. Fast recovery check

Workspace ready 的最低条件：

1. 当前 branch 与 `CURRENT_STATE.learning_branch` 一致；
2. `uv sync --extra dev --locked --dry-run` 不提出意外依赖变化；
3. core version command 输出预期版本；
4. CUDA/device 检查符合当前机器；
5. compileall / stable pytest suite 通过；
6. repo-scoped skills 可被 Codex 发现；
7. `CURRENT_STATE.active_task` 存在；
8. 若使用 planning，`active_planning` 下三文件能恢复当前 chapter 的目标、发现与进度。
