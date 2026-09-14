# MSA Lab 仓库级学习规则

## 目标

本仓库用于从透明、可解释的 correctness Reference 逐步学习并推进到更成熟的 MSA 系统实现。默认目标不是让 Codex 尽快代写，而是让 learner 能解释：

```text
问题是什么
-> 模块如何放进全链路
-> 数学如何映射到 Tensor / API
-> 代码为什么这样设计
-> 证据证明了什么
-> 距离 production 还差什么
```

通用教学与代码设计流程由 `docs/learning/COACHING_PROTOCOL.md` 唯一维护；本文件只保存仓库级硬规则。

## 语言

- 面向 learner 的解释使用中文。
- Codex 新写的注释、docstring、TODO、review 和解释性报错使用中文。
- 标识符、API、Tensor shape、公式、命令和必要英文术语可保持原样，但要用中文解释。

## 每次 branch-specific 工作前

1. 运行 `git branch --show-current`。
2. 读取 `docs/course_context/CURRENT_STATE.md` 并核对其声明的学习分支；不一致时停止并报告，不自行切换学习分支。
3. 读取 `docs/learning/COACHING_PROTOCOL.md`。
4. 读取 `CURRENT_STATE.md` 指向的 active task card。
5. 只按 active task 的真实消费者继续读取必要 source / handoff / API notes；不要默认预加载未来章节、历史 task、hint 或 acceptance assertions。
6. 只有当前工作确实是复杂多步任务、需要 `planning-with-files` 时，才读取 `CURRENT_STATE.md` 指向的 `active_planning` 目录。

当前 chapter、checkpoint、next chapter、active task、active planning workspace 等动态状态只以 `CURRENT_STATE.md` 为准。其他文档不得作为动态状态真源。

## Learner-owned source

- learner 拥有核心推理和核心计算实现。
- **未经 learner 明确授权，不得修改、补全、重构、重命名 learner-owned 源码。**
- “帮我看”“运行测试”“解释报错”“更新文档/任务卡”都不等于源码编辑授权。
- Codex 可以直接处理非学习目标的机械测试、fixture、文档、配置或集成 plumbing，但不得借此暗中完成 learner 应推导的核心算法。

## 冻结与成熟度边界

以下 Phase 1 correctness References 默认只读，除非 learner 明确重新打开：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

持续区分：

```text
semantic freeze != permanent implementation freeze
```

透明、低效甚至包含 Python 循环的 Reference 可以长期保留为 correctness Oracle；后续性能阶段应建立新的成熟 execution path 并证明 parity，而不是为了“代码看起来高级”提前污染 Oracle。

只处理 `CURRENT_STATE.md` 已开放的成熟度。Triton/CUDA kernel、packed/reverse metadata、custom autograd、production scheduling 等内容只有在相应阶段明确解锁后才进入实现。

`src/msa_lab/reference/` 的局部规则由该目录下 `AGENTS.md` 补充。

## 证据与测试

- 仓库 Python 使用 `.venv/bin/python`；环境不存在时停止并报告，不自行安装。
- 优先运行 active task 定义的最窄 diagnostic / acceptance，再扩大回归。
- 未观察到命令输出或 exit code，不得声称测试、benchmark、profile 或训练成功。
- acceptance tests 是合同和证据，不是默认答案纸；仅在真实失败、明确 review 请求或精确合同核对需要时查看详细 assertion。
- 任何性能结论必须说明测量边界；算法复杂度不能冒充硬件性能证据。

## Git / 分支

- `main`：稳定 dense GQA baseline 与已晋级里程碑。
- `learn/phase1`：冻结的 Phase 1 cumulative line。
- `learn/phase2`：当前 Phase 2 cumulative learning line。
- 不把学习工作直接推到 `main`。
- 不未经授权切换学习分支、commit 或 push learner 工作。
- 文档维护可使用专门的 `chore/*` 分支，验证后再合并回目标学习分支。

## Planning workspace

Vendored `planning-with-files` 在本仓库使用 **chapter/course-local planning workspace**，不再使用仓库根目录的全局三文件。

当 `CURRENT_STATE.md` 声明：

```yaml
active_planning: docs/course_context/courses/phase2/C04/
```

则该复杂任务的工作记忆为：

```text
<active_planning>/task_plan.md
<active_planning>/findings.md
<active_planning>/progress.md
```

规则：

- planning 文件属于当前 chapter/course，不跨章节复用身份；
- chapter 完成后冻结其 planning workspace，作为该章可读工作轨迹；
- 进入下一 chapter 时新建新的 planning workspace，而不是重置上一章；
- 不提前为空闲 future chapter 批量创建 planning 文件；
- Git history 负责版本历史，不额外复制大型 planning archive；
- 若项目没有声明 planning workspace，vendored skill 才回退到 project root 的通用默认行为。
