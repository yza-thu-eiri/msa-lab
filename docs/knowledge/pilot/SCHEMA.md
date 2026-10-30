# Wiki Schema v0.1

## 每个概念页的固定字段

**核心命题**：可解释的因果关系，而不只是术语定义。
**推理与限制**：包含成立条件、反例或未验证处。
**连接**：只链接确实有逻辑关系的其他页面。
**来源**：每个重要主张来自固定 Git SHA/来源路径，并标注证据类型。

证据类型：`math`、`code-contract`、`verified-test`、`device-observation`、`teaching-example`、`hypothesis`。

**验证状态是另一个独立维度**：`source-reported` = 固定历史文档报告过的测试/观察，本次整理只复核文档叙述；`reproduced` = 本次已取得实际命令/输出并复现；`proposed` = 未实测的教学/工程假设。不得因 Wiki 编写完成就把 `source-reported` 自动升级成 `reproduced`。本目录当前的 C06/C07 数字均为 `source-reported`，非新一轮 GPU 实验。

## ingest → query → lint

- Ingest 新结果前先检查旧页；只有增加可验证的理解才修改。保留旧结论被新证据推翻的条件及原因。
- Query 必须区分理论结论、项目中的真实观测和个人学习状态，不能把三者当同一事实。
- Lint 查 Markdown 内链、固定来源、未被错误升级的证据、陈旧代码版本、同一主张在多页中的矛盾。
- 不把动态课程 checkpoint 或 learner 的记忆表现复制进 Wiki；它们由 CURRENT_STATE / Learner Notes 管理。
- 研究结果若缺设备、dtype、shape、计时边界、源码版本，不能标记为普遍的实测性能定律。
- 未获授权的私密对话、企业资料、密钥、私有实验原文不得写入公共 GitHub。