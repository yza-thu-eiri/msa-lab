# MSA Phase 1 C01/C02 代码任务框架

这是一个覆盖包，不包含完成答案。它提供：

- Phase 1 正确性实践包总任务板；
- C01 Support Contract 任务卡；
- C02 Masked-dense Oracle 任务卡；
- 两个待实现源码骨架；
- 独立练习测试；
- VSCode Tasks 示例；
- 实验回报模板。

## 使用方法

把本目录中的内容复制到 `msa-lab` 仓库根目录，保持相对路径不变。

建议先创建本地学习分支：

```bash
git switch -c learn/p1-c01-c02
```

本覆盖包不会替换现有 `AGENTS.md`、backend、模型或正式测试。

## 初始状态

两个源码骨架会抛出 `NotImplementedError`。正式测试目录 `tests/` 不受影响；练习测试位于：

```text
learning_tasks/phase1/
```

因此：

```bash
.venv/bin/python -m pytest -q
```

应继续保持现有基线；而下面的任务测试初始预期失败：

```bash
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c01_support.py
.venv/bin/python -m pytest -q learning_tasks/phase1/test_p1_c02_masked_dense.py
```

先完成 C01，再进入 C02。

## 当前禁止提前实现

- Gathered sparse Reference；
- Index Branch / Top-k / KL；
- Triton；
- backward 手写；
- benchmark / profiler；
- backend registry 与模型训练路径接入。
