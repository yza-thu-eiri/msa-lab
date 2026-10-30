# Transparent Reference Local Instructions

本目录主要保存学习型、透明的 correctness References。默认目标是：

- 暴露数学 / Tensor 语义；
- 提供可读、可验证的 correctness baseline；
- 作为后续成熟实现的受控 Oracle；
- 避免 defensive API boilerplate 淹没核心算法。

根目录 `AGENTS.md` 的 learner-owned source 授权规则在这里继续生效。

## Validation budget

内部 Reference **不默认追求公共库 API 级 exhaustive validation**。

只保留至少满足以下一项的检查：

1. 不满足时算法本身未定义，例如非法 `block_size` / selection budget；
2. 不满足时会静默改变数学语义，例如独立 geometry 与 tensor shape 不一致；
3. 上游 contract 未保证，且错误可能产生难定位的 silent failure；
4. 当前函数确实承担 public / untrusted trust boundary。

不要默认重复：

- 已由冻结上游保证的 rank / dtype / device / shape 事实；
- 每个维度逐个 `> 0`；
- 与算法无关的 bool/int 细粒度防御；
- 为了测试 validator 而反向发明 validator requirement；
- 大量 malformed-input case / error-message matrix。

每新增一个 validator 前先回答：

> 如果删掉这个检查，当前受控调用链会出现什么具体的静默错误或数学语义错误？

无法给出明确答案时，默认不加。

## Evidence priority

Reference acceptance/debug evidence 优先覆盖：

- 核心数学结果；
- shape / axis semantics；
- causal / grouping / padding / canonicalization 等 invariant；
- 关键边界；
- 与 independent Oracle 或冻结上下游 contract 的兼容性。

不要让测试主要变成 malformed-input 枚举。

## When stronger validation is appropriate

以下场景可以提高 validation 强度：

- 对未知外部调用方公开的 API；
- config / file / CLI / network 等不可信边界；
- production maturity 要求明确错误定位；
- 已观察到某类输入错误会造成高成本 silent failure。

此时应明确这是新的成熟度 / trust-boundary 要求，而不是 transparent Reference 的默认教学要求。

## Learner ownership

未经 learner 明确授权，不得替 learner 填充核心计算、重构其实现、根据 acceptance Oracle 代写逻辑，或仅为了性能/美观把透明 Reference 改成 production 风格。