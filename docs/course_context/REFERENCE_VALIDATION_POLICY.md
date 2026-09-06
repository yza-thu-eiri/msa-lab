# Learning Reference Validation Policy

## Purpose

本文件定义 MSA 学习仓库中 **内部 transparent Reference** 的默认输入校验预算。

这些 Reference 的主要目标是：

- 暴露数学/张量语义；
- 提供可读、可验证的 correctness baseline；
- 作为后续章节的受控上游/下游接口；
- 支持 learner 理解核心算法，而不是训练 defensive API boilerplate。

因此，内部学习 Reference **不默认追求公共库 API 级别的 exhaustive validation**。

## Relation to the coaching protocol

本政策是对 `docs/learning/COACHING_PROTOCOL.md` 中 **Gate C — Contract robustness** 的细化解释，而不是降低 correctness 标准。

对内部学习 Reference，`malformed inputs rejected appropriately` 应理解为：

> 只拒绝那些会使算法未定义、会静默改变数学语义、或位于真实 trust boundary 的输入。

它**不**意味着每个 Reference 都要建立完整 defensive API validator、错误消息矩阵和对应 malformed-input test matrix。

Gate C 的核心仍然是：当前接口的关键语义边界明确、输出合同可靠、真实 failure mode 可定位；而不是 validator 数量越多越成熟。

## Default rule

只保留会满足下列至少一项的检查：

1. **算法本身未定义**：例如 `block_size <= 0`、selection budget 不在允许范围；
2. **可能静默改变数学语义**：例如独立传入的 geometry 与 tensor shape 不一致，导致 local block 计算错误；
3. **可能产生难以定位的静默错误，而上游合同并未保证**；
4. **当前函数确实是外部/public trust boundary**，而不是课程内部受控调用链。

如果一个检查只是在重复已经由冻结上游 Reference/contract 保证的事实，默认不要再次实现。

## What not to do by default

不要为了“完整”而自动加入：

- 对每个 shape 维度逐个 `> 0`；
- `bool` 与 `int` 的细粒度类型分支；
- 已由直接上游保证的 dtype/device/rank 重复检查；
- 为每一种 malformed input 单独设计 acceptance case；
- 为了测试某个 validator 而反向发明新的 validator requirement；
- 与当前算法核心无关的长错误消息矩阵。

这些检查只有在它们解决一个真实、可解释的问题时才加入。

## Validation question

每增加一个检查前，先回答：

> 如果删掉这个检查，当前受控调用链中会出现什么具体的静默错误或数学语义错误？

如果无法给出明确答案，默认省略。

## Test design consequence

内部 Reference 的测试优先验证：

- 核心数学结果；
- shape/axis 语义；
- causal/grouping/padding/canonicalization 等算法不变量；
- 关键边界；
- 与独立 Oracle 或冻结上游/下游 contract 的兼容性。

不要让 acceptance suite 主要变成“输入错误枚举”。

## When stronger validation is appropriate

以下场景可以提高 validation 强度：

- 真正暴露给未知外部调用方的 API；
- 配置/文件/网络/CLI 等不可信边界；
- 进入 production maturity 后需要明确错误定位；
- 历史上已观察到某类输入错误会造成高成本或危险的静默失败。

此时应明确说明：这是当前成熟度/接口边界的新要求，而不是内部 Reference 的默认教学要求。

## Phase 2 application

P2-C02 `selection.py` 的 `Midx` 来自已冻结的 P2-C01 Reference，因此默认信任其基本 tensor contract。C02 只需要保留会直接影响 selection 语义的最小检查，例如：

- `block_size > 0`；
- `1 <= k <= Nb`；
- 若 `block_size` 独立传入，则 `Nb == ceil(N / block_size)`，以防 local geometry 与 C01 block geometry 静默不一致。

其余 dtype/device/rank/每维正数/`bool` 特判等，不作为 C02 的默认学习目标。
