# Transparent Reference Local Instructions

本目录中的代码主要是学习型、透明的 correctness References。除非具体 chapter 或 learner 明确要求更高成熟度，本目录默认遵循：

```text
docs/course_context/REFERENCE_VALIDATION_POLICY.md
```

## Validation budget

- 不把 defensive input validation 当成学习目标；
- 不重复直接上游已经冻结并保证的 tensor contract；
- 只保留会影响算法定义、可能静默改变数学语义、或当前函数确实承担 trust boundary 的检查；
- 每增加一个 validator 前先说明：删掉它会导致什么具体的静默错误；无法说明则默认不加；
- acceptance/debug evidence 优先覆盖核心数学、不变量、边界与上下游兼容性，不要主要枚举 malformed inputs。

## Learner ownership

本文件不会放宽根目录 `AGENTS.md` 的 learner-owned source edit 规则。未经 learner 明确授权，不得替 learner 填充核心计算、重构其实现或根据测试答案代写逻辑。
