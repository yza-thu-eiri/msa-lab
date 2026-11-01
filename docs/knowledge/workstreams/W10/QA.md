# W10｜实际运行记录与限制

已在本次审查的 Python 3 容器真实执行（不是 GPU/训练实验）：

```bash
python lint.py --root fixtures/good --json
# exit 0, status=PASS, pages=2, claims=2, errors=[]
python fixtures/run_cases.py
# exit 0, SUMMARY 14/14
```

**14 个 fixture**：1 个合法的两页双向引用场景 + 13 个有意造错的负例，预期错误码和退出码均命中。

| 负例 | 预期错误码 |
|---|---|
| 来源文件被删 | SOURCE_MISSING |
| claim 指向不存在的 source | UNKNOWN_SOURCE_ID |
| 两页共享 page_id | DUPLICATE_PAGE_ID |
| 链接到不存在的页面 | BROKEN_WIKILINK |
| 正文缺 claim 锚点 | CLAIM_ANCHOR |
| index 缺有效页 | INDEX_COVERAGE |
| 不合法 log 格式 | BAD_LOG_ENTRY |
| private 原始数据错误标公开来源 | PRIVATE_OR_BAD_SOURCE |
| 源路径越界 | SOURCE_ESCAPE |
| 仅写 main 而未固定版本 | UNPINNED_SOURCE |
| claim 无负面边界 | MISSING_LIMITS |
| 非法日期 | INVALID_DATE |
| 替换不存在的旧 claim | UNKNOWN_SUPERSEDED |

**真实边界**：只验证 JSON/文件结构、来源链接、证据字段和记录时间格式。不能自动判断技术说法是否正确、语义冲突是否存在，不能验证历史 Git SHA 对应内容，也没有对照 Obsidian、真实 Wiki 检索质量或 learner 延迟记忆。

`material_quality=PASS_WITH_SCOPE`、`source_coverage=PARTIAL`（真实 Wiki 尚未发布）、`fixture_QA=14/14`、`A_B=NOT_RUN`、`user_acceptance=PENDING`。W90 仍需单独用户许可。
