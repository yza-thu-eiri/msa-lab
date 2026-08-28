# Phase 1 PyTorch Notes

这份清单记录 P1-C01 至 P1-C04 中实际出现、且值得反复复习的 PyTorch 行为。它不是 API 百科；重点是 shape、axis、indexing、broadcast、reduction 与 scatter/gather 这些最容易在 Attention 实现中写错的部分。

## 使用方式

- 第一次出现时看完整说明；后续章节只复习该 API 在当前计算图中的新语义。
- 复习一个算子时，优先回答三件事：输入 shape 是什么、哪个轴被保留/收缩/新增、结果是否是 view / gather result / 原地写入。
- 代码内注释统一使用 `Math / Shape / Why / PyTorch note` 四类标签；并非每行都需要四类。

## A. Shape 与轴变换

### PT-01 `reshape`

典型位置：C01 metadata rows；C02/C03/C04 的 `Hq -> Hkv,G`。

要点：
- 只要求元素总数一致；语义上的轴拆分必须由调用者自己保证。
- 可能返回 view，也可能需要复制；不要把 `reshape` 等同于“必然零拷贝”。
- GQA 中 `q.reshape(B,N,Hkv,G,D)` 依赖原 head 顺序 `h = hkv * G + g`。

检查问题：`reshape` 前后哪个轴只是被重新解释？元素逻辑顺序是否仍满足模型语义？

### PT-02 `flatten(start_dim, end_dim)`

典型位置：C01 `Ksel * block_size -> T`；C02/C03/C04 `Hkv,G -> Hq`。

要点：
- 合并一段相邻逻辑轴，不重新排列元素。
- `flatten(2,3)` 只有在 Hkv、G 已经相邻且顺序正确时，才能恢复模型侧 Hq。

### PT-03 `permute`

典型位置：C02 dense GQA score / support / output layout。

要点：
- 参数表示“旧轴按什么顺序出现在新 tensor 中”。
- 主要改变 axis order / stride，不改变元素数学值。
- `permute` 之后的轴顺序必须与后续 matmul 或 broadcast 的语义一致。

例：`[B,Nq,Hkv,G,D] -> permute(0,2,3,1,4) -> [B,Hkv,G,Nq,D]`。

### PT-04 `transpose(-2, -1)`

典型位置：C03/C04 的 `K.T`、`dS.T`。

要点：
- 只交换最后两个轴。
- 对二维 tensor 就是普通矩阵转置；对高维 tensor，前导 batch axes 不变。

### PT-05 `None` / `unsqueeze`

典型位置：C01 block token expansion、query broadcast；C02 GQA sharing；C04 `grad_lse_row[:,None]`。

要点：
- 插入一个 size=1 的新轴，不改变元素值。
- 这个 singleton axis 的主要作用通常是为后续 broadcasting 提供对齐位置。

## B. Broadcasting 与矩阵乘法

### PT-06 Broadcasting

典型位置：C01 token offsets / causal query；C02 GQA K/V/support sharing；C04 LSE gradient。

要点：
- PyTorch 从右向左匹配 shape。
- 对齐轴相等或其中一个为 1 时可广播。
- broadcasting 不代表语义自动正确；必须先确认 size=1 的轴正好对应“共享”的那一维。

例：`[B,Hkv,1,D,Nk]` 中的 1 broadcast 到 G，表示同一 KV head 被 G 个 query heads 共享。

### PT-07 `@` / `matmul`

典型位置：C02 batched dense score/output；C03/C04 row-level attention/backward。

要点：
- rank > 2 时，最后两个轴作为 matrix axes；前导轴作为 batch axes，并允许 broadcasting。
- 先写 shape，再确定矩阵顺序：保留哪个轴、收缩哪个轴。

核心 Phase 1 例子：
- `Q [G,D] @ K.T [D,M] -> S [G,M]`：收缩 D。
- `P [G,M] @ V [M,D] -> O [G,D]`：收缩 M。
- `dO [G,D] @ V.T [D,M] -> dP [G,M]`：收缩 D。
- `P.T [M,G] @ dO [G,D] -> dV [M,D]`：收缩 G。
- `dS [G,M] @ K [M,D] -> dQ [G,D]`：收缩 M。
- `dS.T [M,G] @ Q [G,D] -> dK [M,D]`：收缩 G。

## C. Indexing / Gather

### PT-08 Integer indexing

典型位置：C03/C04 固定 `[b, query, hkv]` row。

要点：
- integer index 会删除对应轴。
- `support[b, query, hkv, :]` 从 `[B,N,Hkv,Nk]` 得到 `[Nk]`。

### PT-09 Boolean indexing

典型位置：C01 过滤 padding block IDs。

要点：
- `x[bool_mask]` 收集所有 True 位置，通常得到 packed 一维结果。
- 结果长度由 True 的数量决定。

### PT-10 `torch.where(condition)[0]`

典型位置：C03/C04 从 bool support row 得到 selected token indices。

要点：
- 单参数 `torch.where` 返回坐标 tuple。
- 一维 condition 只有一个坐标 tensor，因此 `[0]` 得到所有 True 位置的一维索引 `[M]`。

### PT-11 Tensor advanced indexing

典型位置：`k[b, selected_indices, hkv, :]`。

要点：
- `b/hkv` 是 integer indices，会删除对应轴。
- `selected_indices [M]` 在 Nk 轴选 M 个位置，并把 M 保留为结果轴。
- `:` 保留 D。
- 因而 `[B,Nk,Hkv,D] -> [M,D]`。
- advanced indexing 得到的是 gathered result，不应简单理解为连续 slice view。

## D. Reduction / Softmax / LSE

### PT-12 `sum(dim=...)` / `any(dim=...)`

典型位置：C01 empty support；C04 softmax backward。

要点：
- reduction 默认删除指定轴。
- 每次都先问：哪个轴被求和/逻辑归约？剩下哪些轴？

### PT-13 `keepdim=True`

典型位置：C04 softmax backward 的 `softmax_dot_row`。

要点：
- reduction 后不删除轴，而是把该轴保留为 size=1。
- `[G,M] --sum M, keepdim--> [G,1]`，这样可以再 broadcast 回 `[G,M]`。

### PT-14 `softmax(dim=-1)`

典型位置：C02/C03/C04 replay。

要点：
- `dim` 指定概率归一化轴。
- C02 是完整 key-token 轴 Nk；C03/C04 是 selected-key 轴 M。
- 每个固定 query head 的该轴概率和为 1。

### PT-15 `logsumexp(dim=-1)`

典型位置：C02/C03 LSE。

要点：
- 稳定计算 `log(sum(exp(x)))`。
- reduction 指定轴会消失：`[G,M] -> [G]`。
- LSE 既可能只是 backward reconstruction 的 saved state，也可能作为 differentiable output 接收上游 `grad_lse`；这两个角色要区分。

## E. Mask / Scatter / Writeback

### PT-16 `masked_fill`

典型位置：C02 dense score mask。

要点：
- `mask=True` 的位置会被填值。
- support=True 表示有效，因此填无效位置时要用 `~support`。
- 填 `-inf` 后 `exp(-inf)=0`，softmax 概率严格为 0。

### PT-17 `~bool_tensor`

典型位置：C01 empty rows；C02 support inversion。

要点：逐元素逻辑非，不是数值负号。

### PT-18 `clamp`

典型位置：C01 scatter 前的 `safe_token_ids`。

要点：
- 这里的作用只是满足 scatter index 必须合法的 API contract。
- 不是在修复非法 metadata；数学有效性仍由 `visible` 控制。

### PT-19 `scatter_add_`

典型位置：C01 candidate slots -> original token axis。

要点：
- 可以理解为 `target[..., index[...,t]] += src[...,t]`。
- `_` 表示原地修改。
- 重复 index 会累加，而不是覆盖。
- 适合表达“多个来源映射到同一目标位置”的数学语义。

### PT-20 Slice assignment

典型位置：C03 output/LSE writeback；C04 dQ writeback。

要点：
- 当前 row 唯一拥有目标位置时，可以直接覆盖赋值。
- 是否应该 `=` 还是 `+=` 取决于 ownership，而不是语法偏好。

### PT-21 Advanced-index `+=`

典型位置：C04 `grad_k[b, selected_indices, hkv, :] += grad_k_selected`。

要点：
- 当前 C01 effective support 保证一个 row 内 selected token index 唯一。
- 不同 query rows 可以选择同一原始 token，因此循环跨 row 的贡献必须继续累加。
- 这与 dQ 的唯一 row ownership 不同：dQ 直接写回，dK/dV 需要 accumulation。

## F. Allocation / dtype / device

### PT-22 `torch.arange(..., device=...)`

临时索引 tensor 要显式跟随输入 device，避免 CPU/GPU mismatch。

### PT-23 `.to(dtype)`

典型位置：C01 `visible.to(torch.int32)`。

bool False/True 转为 0/1，供计数 scatter 使用。

### PT-24 `new_empty`

典型位置：C03 output/LSE storage。

要点：
- 从 source tensor 继承 dtype/device。
- 初始内存内容未定义。
- 只有在能证明所有位置最终都会被完整覆盖时才安全。

### PT-25 `zeros_like`

典型位置：C04 dQ/dK/dV storage。

要点：
- 继承 shape/dtype/device 并初始化为 0。
- 特别适合后续需要 accumulation 的 dK/dV；未被任何 support 命中的位置自然保持 exact zero。

### PT-26 `unique().numel()`

典型位置：C01 duplicate metadata check。

去重前后元素数不同，即存在重复 ID。

## 章节索引

### P1-C01
重点：PT-01, PT-02, PT-05, PT-06, PT-09, PT-17, PT-18, PT-19, PT-22, PT-23, PT-26。

### P1-C02
重点：PT-01, PT-03, PT-05, PT-06, PT-07, PT-14, PT-15, PT-16。

### P1-C03
重点：PT-01, PT-02, PT-04, PT-08, PT-10, PT-11, PT-14, PT-15, PT-20, PT-24。

### P1-C04
重点：PT-04, PT-07, PT-08, PT-11, PT-12, PT-13, PT-20, PT-21, PT-25。

## 最值得反复记忆的 8 项

1. PT-03 `permute`
2. PT-05 `None` / `unsqueeze`
3. PT-06 broadcasting
4. PT-07 batched `@`
5. PT-11 tensor advanced indexing
6. PT-13 `keepdim=True`
7. PT-19 `scatter_add_`
8. PT-21 advanced-index `+=`
