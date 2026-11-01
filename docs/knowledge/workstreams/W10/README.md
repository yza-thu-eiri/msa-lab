# W10｜MSA 可追溯 Wiki 工具包

这不是另建一套同义课程。现有 **Archive** 保存完整事实，**Review** 服务复习；Wiki 是跨章节的索引与可撤销知识结论层。不能取代 `CURRENT_STATE` 的课程状态。

- [SCHEMA](SCHEMA.md)：页面字段、引用版本、冲突、替换与撤回规则。
- [SOURCES](SOURCES.md)：实际阅读材料及版本。
- [lint.py](lint.py)：Python 标准库的可执行静态检查。
- [fixtures](fixtures/)：人工构造的合法与非法样例。
- [EVALUATION](EVALUATION.md)：Wiki 与当前 Archive+Review 的公平对照方案。
- [QA](QA.md)：已运行验证、未测边界。

执行 `python lint.py --root fixtures/good` 或 `python fixtures/run_cases.py`。当前仅为 W10 独立候选，未部署 Wiki、未改课程，也未获得 W90 的独立验收。
