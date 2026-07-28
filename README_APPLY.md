# P1 C01/C02 学习分支｜从这里开始

当前文件已经位于远端分支：

```text
learn/p1-c01-c02
```

它不再是“复制到仓库的覆盖包”。不要再次创建同名分支，也不要把这些文件复制一遍。

## 0. 先确认工作目录和分支

在 VSCode 终端中，从仓库根目录运行：

```bash
pwd
git branch --show-current
ls
```

你应当看到：

```text
learn/p1-c01-c02
```

并且根目录中至少有：

```text
pyproject.toml
src/
tests/
learning_tasks/
docs/
```

如果本地分支需要和远端对齐：

```bash
git fetch origin
git switch learn/p1-c01-c02
git pull --ff-only origin learn/p1-c01-c02
```

## 1. Python 命令约定

如果终端提示符已经显示 `(.venv)`，统一使用：

```bash
python -m pytest ...
```

不要在 `docs/` 等子目录里执行相对路径 `.venv/bin/python`。所有课程命令默认从仓库根目录运行。

## 2. 当前只看两个文件

| 文件 | 作用 | 当前动作 |
|---|---|---|
| `src/msa_lab/contracts/support.py` | C01 待实现源码 | 修改 |
| `learning_tasks/phase1/test_p1_c01_support.py` | C01 行为合同 | 只读 |

暂时忽略：

```text
src/msa_lab/reference/masked_dense.py
learning_tasks/phase1/test_p1_c02_masked_dense.py
```

C01 全部通过后才进入 C02。

## 3. 初始验证

正式基线应继续通过：

```bash
python -m pytest -q
```

C01 练习测试初始预期因 `NotImplementedError` 失败：

```bash
python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
```

这表示任务框架已生效，不表示仓库损坏。

## 4. C01 的三个 checkpoint

```text
C01-A  validate_fixed_block_ids：输入合同
C01-B  block ID → selected token mask
C01-C  causal intersection + empty-support reject
```

每次只完成一个 checkpoint：

```text
读任务卡
→ 修改一个 TODO 段
→ 跑窄测试
→ 在 debugger 观察 shape
→ 修复第一个真实错误
→ 再跑完整 C01
```

详细任务卡：

```text
docs/learning/P1_C01_SUPPORT_TASK.md
```

## 5. C02 的位置

C01 通过后，再实现：

```text
src/msa_lab/reference/masked_dense.py
```

C02 会反复练习：

- `[B,N,Hq,D] ↔ [B,N,Hkv,G,D]`；
- `einsum` 的对齐、广播与收缩；
- support mask 与 score layout 对齐；
- softmax、LSE、`P @ V`；
- `permute` 与 `reshape` 恢复模型布局。

## 6. 当前禁止提前实现

- Gathered sparse Reference；
- Index Branch / Top-k / KL；
- Triton；
- manual backward；
- benchmark / profiler；
- backend registry 与训练路径接入。
