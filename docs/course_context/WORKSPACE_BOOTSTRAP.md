# Reproduce the MSA Learning Workspace

本文件只负责在新机器上恢复仓库、Python/CUDA 环境与当前课程入口；它不保存任何可变 chapter 状态。

## 1. Clone / restore learning branch

Fresh clone：

```bash
git clone git@github.com:yza-thu-eiri/msa-lab.git
cd msa-lab
git fetch --prune origin
# 先读 origin/learn/phase3 的 CURRENT_STATE，核实当前学习分支
# 经 learner 确认后才选择对应分支；以下为当前分支的示例
git switch --track -c learn/phase3 origin/learn/phase3
git branch --show-current
```

Existing checkout：

```bash
git fetch --prune origin
git branch --show-current
git status --short --branch
# 核实工作目录、当前状态与 learner 授权，禁止自动切换分支
# 以下仅在已位于所确认的 learn/phase3 且允许同步时执行
git pull --ff-only origin learn/phase3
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

### 3.1 Remote shared A6000 test backend

2026-10-20 已实际验证以下共享测试后端：

```text
OS              Ubuntu 22.04
Kernel          6.8.0-104-generic
Architecture    x86_64
CPU             Intel Xeon Platinum 8163 @ 2.50 GHz
Logical CPUs    96
System memory   125.5 GiB
GPU 0           NVIDIA RTX A6000, 49140 MiB, compute capability 8.6
GPU 1           NVIDIA RTX A6000, 49140 MiB, compute capability 8.6
NVIDIA driver   555.58.02
Base Python     3.10.12
```

连接地址、用户名、别名与私钥路径只保存在用户级 SSH 配置，不属于仓库状态。
密码、私钥、host key 和内网地址不得写入 tracked files。下列命令中的
`<gpu-ssh-alias>` 指本机已配置的别名：

```bash
ssh -o BatchMode=yes <gpu-ssh-alias>
```

每次提交 GPU 测试前先做只读 preflight：

```bash
ssh -o BatchMode=yes <gpu-ssh-alias> \
  'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free,temperature.gpu,pstate --format=csv,noheader'
ssh -o BatchMode=yes <gpu-ssh-alias> \
  'nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader'
```

该机器是共享后端；验证当时已有其他 Python 任务占用 GPU，因此文档不固化“空闲 GPU”或可用
显存的瞬时读数，也不允许为了本项目自动终止他人进程。选定 GPU 前必须重新执行 preflight。

基础登录 shell 中 `uv` 和 `nvcc` 当前不在 `PATH`；这不能用来推断 PyTorch CUDA runtime
是否可用。实际项目测试必须先按本文第 2 节恢复锁定的 `.venv`，再用第 3 节的
PyTorch device probe 验证软件栈。

该 A6000 后端用于新的 correctness、CUDA smoke 和受控性能实验，不会追溯性地替换
`CURRENT_STATE.hardware_target` 或已有 A4000 evidence 的测量边界。A4000 与 A6000 虽同为
compute capability 8.6，但显存容量、带宽、功耗限制和共享负载不同；两台机器的 timing
不得直接混合比较。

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

### ChatGPT 项目入口与历史附件

ChatGPT 项目只保留轻量启动说明和按需技术参考；实时教学合同由 `yza-thu-eiri/msa-lab` 当前学习分支的 Git 文件维护。新对话先核对最新分支和 CURRENT_STATE（不得把 main 当学习进度），再按 AGENTS、COACHING_PROTOCOL、active TASK/Start Card 和真实学习记录恢复，直接开始必要教学。路线以 AI_INFRA_CURRICULUM 为准，章间只准备不自动激活。无法访问 Git 时说明缺少的文件，请 learner 提供当前版本；不得回退到旧课表推定状态。

2026-07-26 的项目 ZIP（00_SETUP、01_ALWAYS_ACTIVE、旧 P1–P5 packets、04_LOCAL_CODEX、05_COVERAGE_AUDIT、06_FULL_COURSE_ARCHIVE 等）及旧 manifest/README 是历史课程快照，不是当前课程、教学、权限或状态来源。原始数学、论文、历史资料可按需查阅，旧路径、任务、Gate、Codex 代跑/代写、合并/tag 与编号均不得覆盖当前合同。建议从项目主动知识中移出这些旧课程控制包，离线保存，不删除历史证据；论文可单独保留。新项目说明只指向上述 Git 真源，不复制完整课表和动态进度。 现用可复制入口：[PROJECT_INSTRUCTIONS](PROJECT_INSTRUCTIONS.md)；旧项目归档及校验入口：[2026-07-26 历史资料](../archive/chatgpt-project/2026-07-26/README.md)。

## 5. External / intentionally untracked state

不要提交或跨机器复制：

- `.venv/`；
- credentials、SSH keys、connector authorization、user-level Codex config；
- 大型 profiler trace JSON；
- checkpoints、model weights 与 `.gitignore` 明确排除的 runtime evidence；已跟踪的 `runs/` 原始证据按现有归档合同保留，不将整个目录视为 untracked。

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
