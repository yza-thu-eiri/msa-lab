# P2-C02 Design Preparation — Selection Contract

## 状态边界

P2-C02 已准备设计讨论，但**尚未激活**。本文件只固定输入、输出、必要不变量与
下游边界；没有预先决定 public function、semantic intermediates、checkpoint、
tests、debugger 或 scaffold。

下一次开始时，coach 必须先让 learner 参与从输入到输出的步骤分解。双方确认
设计后，才创建完整 learner scaffold。不得提前实现 Top-k。

## 给定输入

来自已完成 P2-C01 的 block relevance：

```text
Midx [B,N,Hkv,Nb]
Nb = ceil(N / block_size)
```

还需要一个总 selection budget `k`，以及能够从 query 位置确定 current local
block 的 block geometry。它们最终采用独立参数还是配置对象，留到共同设计时决定。

## 要求输出

交给 frozen Phase 1 support/Main 语义的 canonical metadata：

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

## 必须保持的不变量

- 只选择当前 query causally visible 的 block；
- current local block 必须恰好出现一次；
- local 占总预算 `k` 内的一个位置，不产生 `k+1`；
- valid block ID 不重复；
- canonical valid prefix 按 block ID 升序；
- 无效尾部使用 `-1` padding；
- `valid_count` 与 valid prefix 长度一致；
- tie 行为必须确定且可说明；
- 不改变 Phase 1 selection metadata 的既有语义。

## 下一次由 learner 参与回答的设计问题

在写任何函数或 scaffold 前，先共同讨论：

1. 对一个给定 `[b,q,hkv]` row，输入里哪些信息是 relevance，哪些信息表达可见性？
2. 为了从 `Midx` 到 canonical metadata，哪些中间状态确实有独立语义？
3. ranking 结果与最终交给 Main 的存储顺序为什么可能不同？
4. current local 已在高分候选中和不在候选中时，预算约束分别意味着什么？
5. 早期 query 的 visible block 少于 `k` 时，输出如何表达真实数量与 padding？
6. 哪些规则应由算法保证，哪些规则应由公开输入校验保证？

这些问题用于共同得到步骤边界，不是预先指定答案或固定实现层数。

## 当前禁止范围

- 不创建 P2-C02 Python source/scaffold；
- 不准备依赖未确认接口的 acceptance/debug 文件；
- 不实现 Top-k、local insertion、canonicalization 或 padding；
- 不进入 P2-C03 integration；
- 不进入 KL、warmup、training、Triton/CUDA/kernel/scheduler。

## 激活条件

learner 明确开始 P2-C02 后：

1. 先读取本设计卡的输入、输出和不变量；
2. learner 与 coach 共同推导 semantic intermediates 与步骤边界；
3. 再共同确认 public function、checkpoint 与 evidence；
4. 最后一次性建立双方同意的完整 scaffold，learner 自主选择实现粒度。
