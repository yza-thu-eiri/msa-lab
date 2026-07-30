# MSA LAB 调试方式｜pytest + 断点

## 核心原则

学习阶段直接调试真实实现：

```text
pytest 准备诊断输入
→ 调用 src/msa_lab/ 下的真实函数
→ 在真实函数中命中断点
→ F10 逐行执行
→ 在 Variables / Watch / Debug Console 中观察 Tensor
```

不再复制 `support.py` 的实现到独立 Tensor 实验台。Notebook 只作为临时 API 草稿纸，不作为正式调试入口。

## 两类测试必须区分

### 1. 诊断测试

位置：

```text
learning_debug/phase1/test_p1_c01_debug_cases.py
```

用途：

- 为 debugger 准备充分暴露问题的确定性输入；
- 同时覆盖多个 batch、query、GQA group 和 Ksel slot；
- 暴露广播轴错误、跨 group 污染、跨 batch 污染、partial block 越界、padding 处理、future-only block、block order 和 empty-support reduction 问题；
- 允许当前实现尚未完成、测试暂时失败。

这些测试是调试驱动器，不替代正式验收。

### 2. 正式验收测试

位置：

```text
learning_tasks/phase1/test_p1_c01_support.py
```

用途：

- 固化 P1-C01 合同；
- 完成 checkpoint 后判断是否通过；
- 学习过程中保持只读。

## 当前主诊断输入

`test_debug_mixed_support_matrix` 使用：

```text
B=2
N=11
Hkv=3
Ksel=4
block_size=4
n_blocks=3
```

Block 对应关系：

```text
block 0 -> tokens 0,1,2,3
block 1 -> tokens 4,5,6,7
block 2 -> tokens 8,9,10   # partial final block
```

同一个输入中包含：

- 默认 tail padding `[0,-1,-1,-1]`；
- `[1,2,-1,-1]` 的 causal prefix；
- `[2,0,-1,-1]` 的乱序 block；
- `[2,1,0,-1]` 的三个 selected blocks；
- future-only block 与有效 block 共存；
- 两个 batch；
- 三个 GQA groups；
- 最后一个 partial block。

## VS Code 使用

1. 打开：

```text
src/msa_lab/contracts/support.py
```

2. 在准备观察的真实代码行左侧设置断点。

3. 打开 **Run and Debug**，选择：

```text
P1-C01 pytest debug: mixed support matrix
```

4. 按 `F5`。pytest 会构造输入并调用真实 `support.py`。

5. 命中断点后使用：

```text
F10        执行当前行
F11        进入函数
Shift+F11  跳出函数
F5         继续到下一个断点
```

## 推荐 Watch 表达式

函数入口：

```python
block_ids.shape
block_ids.dtype
block_ids.device
block_ids[0, 5, 0]
block_ids[0, 9, 1]
block_ids[1, 3, 0]
block_ids[1, 10, 2]
```

根据自己的实现逐步增加：

```python
tuple(token_ids.shape)
token_ids[0, 5, 0]
tuple(query_positions.shape)
tuple(key_positions.shape)
tuple(selected_token_mask.shape)
torch.where(selected_token_mask[0, 5, 0])[0]
tuple(group_mask.shape)
torch.where(group_mask[0, 5, 0])[0]
```

变量名可以不同，但必须能够回答每一步的语义和 shape。

## 调试顺序

### 主流程

```text
P1-C01 pytest debug: mixed support matrix
```

首先定位 shape、broadcast、padding、partial block 和 causal intersection。

### 顺序不变性

```text
P1-C01 pytest debug: block order invariance
```

检查实现是否错误依赖 Ksel 存储顺序。

### Empty support

```text
P1-C01 pytest debug: all-future empty row
```

检查是否能在 `B=2, Hkv=3` 的矩阵中准确找到唯一的空 support 行，而不是沿错误维度归约。

### 诊断套件

```text
P1-C01 pytest debug: diagnostic suite
```

用于阶段性检查所有诊断输入。

### 正式验收

```text
P1-C01 pytest debug: formal acceptance suite
```

代码接近完成后运行；正式测试仍保持只读。

## 命令行等价入口

主诊断用例：

```bash
python -m pytest -q -s \
  learning_debug/phase1/test_p1_c01_debug_cases.py::test_debug_mixed_support_matrix
```

全部诊断用例：

```bash
python -m pytest -q -s learning_debug/phase1/test_p1_c01_debug_cases.py
```

正式 C01：

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

## 每次代码练习的固定交付

以后每个实现任务配套提供：

1. 诊断输入及其覆盖的 bug 类型；
2. 直接调用真实实现的 pytest case；
3. VS Code debug 配置；
4. 建议断点位置；
5. 推荐 Watch 表达式；
6. 正式只读验收测试。

输入规模不追求最小，而追求能明确区分正确实现与常见错误实现。
