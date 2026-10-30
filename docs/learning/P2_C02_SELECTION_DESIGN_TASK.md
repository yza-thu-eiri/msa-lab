# P2-C02 Complete — Selection Contract

## 状态边界

P2-C02 已由 learner 完成。输入、输出、必要不变量以及从输入到输出的 semantic decomposition 由 learner 与 coach 共同确认；learner-owned Reference 已通过本章 narrow evidence、上游 regression 与仓库 stable regression。

## 给定输入

来自已完成 P2-C01 的 block relevance：

```text
Midx [B,N,Hkv,Nb]
Nb = ceil(N / block_size)
```

还需要：

```text
block_size
k
```

其中 `k` 是总 selection budget，current local block 也占 `k` 内的一个位置。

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
- relevance tie 时较小 block ID 优先；
- 不改变 Phase 1 selection metadata 的既有语义。

## 已共同确认的 semantic decomposition

对于每个 `[b,q,hkv]` row：

```text
Midx relevance row
-> current local block
-> ranking-only local score = +inf
-> stable descending relevance sort
-> take first k values / block indices
-> selected value == -inf marks invalid slot
-> valid_count
-> invalid block ID -> Nb sentinel
-> ascending block-ID canonical sort
-> Nb sentinel -> -1 padding
-> canonical block_ids + valid_count
```

### 为什么 local 在 ranking 前改成 +inf

这样 local 必然进入 selection，同时自动占总预算 `k` 中的一个位置；后续不需要额外插入 local，也不会产生重复或 `k+1`。

### 为什么固定取 k 个位置仍然成立

不同 query 的 visible block 数可以不同。C01 已将 future-only block score 设为 `-inf`，因此统一取前 `k` 后，可通过 selected value 是否为 `-inf` 识别真实 valid selection；不需要 ragged tensor 或 per-row dynamic `k`。

### 为什么 ranking order 与 canonical order 分离

第一次排序按 relevance 决定“选谁”；最终 metadata 必须按 block ID 升序存储，供 Phase 1 canonical support contract 消费。因此需要独立的 canonicalization 步骤。

## Validation budget

本章是课程内部 transparent Reference，`Midx` 来自已完成并冻结的 P2-C01，不把 defensive input validation 当成学习目标。Reference validation 的持续规则统一维护在：

```text
src/msa_lab/reference/AGENTS.md
```

C02 只保留会直接影响 selection 数学语义的最小检查：

- `block_size > 0`；
- `1 <= k <= Nb`；
- `Nb == ceil(N / block_size)`，因为 `block_size` 独立传入，geometry 不一致会静默算错 current local block。

默认不要求为以下项目单独写 validator 或 acceptance matrix：

- 每个 tensor 维度逐个 `> 0`；
- `bool` 与 `int` 的特殊区分；
- 已由 C01 保证的 dtype/device/rank 重复检查；
- 为 malformed input 枚举大量错误消息；
- 仅为了让测试有内容而新增的 validation requirement。

如果 learner/Codex 认为还需要一个检查，先说明删掉它会造成什么具体的静默数学错误；没有明确理由则不加入。

## Public Reference contract

当前共同确认：

```python
def select_topk_blocks(
    midx: torch.Tensor,
    *,
    block_size: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

Learner-owned Reference：

```text
src/msa_lab/reference/selection.py
```

## 已完成的 learner 实现区域

### C02-A — local-aware relevance ranking

实现：

- query position -> current local block ID；
- local mask；
- ranking-only local `+inf`；
- stable descending relevance sort；
- 前 `k` 个 values / block indices。

### C02-B — real validity / valid_count

实现：

- selected `-inf` value -> invalid slot；
- `valid_mask [B,N,Hkv,k]`；
- `valid_count [B,N,Hkv]`。

注意：local ranking value 是人为设置的 `+inf`，但 local 本身合法，所以不能简单把所有非 finite 值都视为 invalid。

### C02-C — canonical metadata

实现：

- invalid top ID 临时替换为 `Nb`；
- block ID 升序排序；
- `Nb -> -1`；
- 返回 `block_ids [B,N,Hkv,k]` 与 `valid_count [B,N,Hkv]`。

## Gate evidence

本章实现期间遵守了以下边界：

- 不创建以 malformed-input 枚举为主体的 acceptance 设计；
- evidence 优先覆盖 local invariant、budget、tie、early query、`-1` padding、`valid_count` 与 Phase 1 compatibility；
- 不读取或泄露隐藏 acceptance assertions；
- 不进入 C03 integration；
- 不进入 KL、warmup、training；
- 不进入 Triton/CUDA/kernel/scheduler。

完成第一版后，已按实际边界建立并运行 narrow debugger / acceptance evidence：

```text
focused debug: 3/3 passed
P2-C02 acceptance: 19/19 passed
P2-C01 debug regression: 3/3 passed
P2-C01 acceptance regression: 16/16 passed
compileall src: passed
stable regression: 14/14 passed
frozen source/evidence audit: passed
```

P2-C02 现已关闭；该状态不自动激活 P2-C03。
