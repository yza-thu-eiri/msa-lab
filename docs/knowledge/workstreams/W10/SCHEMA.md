# W10｜MSA Wiki 约定 v0.1

## 用普通话解释用途

假如同一个问题在 P1、P2 和 P3 都学过，我们希望有一个地方可以直接找到：**现在知道什么、从哪里知道、哪些仍然没有证明**。出现新实验时，应能明确修改的是哪一句旧结论，而不是再写一篇几乎相同的总结。

**三层不混用**：Raw Sources 是只读事实原件；Archive/Review 是现有课程的归档和复习材料；Wiki 只负责跨章节链接与受来源约束的可更新结论。它**不拥有**课程状态和 Gate，也不自动写进 `CURRENT_STATE`。

## 每页字段

页面是 Markdown，首行中文标题后跟 JSON 格式隐藏元数据，格式参见 [正例](fixtures/good/wiki/pages/r02.md)。

```text
# R02 · 中文标题

<!-- msa-wiki-meta
{"page_id":"R02","kind":"mechanism","status":"active",
 "summary":"用人话说明具体对象和动作","updated":"2026-11-01",
 "sources":[{"id":"SRC1","kind":"repo","path":"raw/selection.md",
             "revision":"40字符的Git SHA","locator":"具体章节/行号"}],
 "claims":[{"id":"C-R02-01","text":"受条件约束的技术结论",
            "sources":["SRC1"],"level":"DOCUMENT_REPORTED",
            "limits":"不能证明什么","status":"active","supersedes":[]}]}
-->

具体算法或解释。<!-- claim:C-R02-01 --> 参见 [[F02]]。
```

- `page_id`：稳定且唯一，不随页名改变。
- `kind`：concept / mechanism / experiment / decision / failure / source_index。
- `status`：proposed / active / disputed / superseded。**只有 active 页面必须进入 `wiki/index.md`**。
- `summary`：首先解释对象、动作、为什么；不能用黑话解释黑话。
- `sources`：源文件 ID、源种类、可定位文件/HTTPS、固定 40 位版本与章节/行。公开 Wiki 禁止直接引用 private 原始聊天，先生成去隐私审核报告。
- `claims`：每条结论的全局唯一 ID、关联来源、证据等级、必须明确写出的负面边界；正文用 `<!-- claim:ID -->` 定位。
- `[[PAGE_ID]]`：正文跨页引用。主目录必须覆盖所有 active 页；`wiki/log.md` 记录每次摄入、修改、撤回。

## 不混淆的证据等级

`DOCUMENT_REPORTED` = 文档自述；`GIT_VERIFIED` = 真正读到了 Git 来源；`HASH_VERIFIED` = 对文件实际重算 hash；`RECOMPUTED_FROM_LOG` = 以真实日志重算统计；`REPRODUCED_RUN` = 真的重跑；`LEARNER_INDEPENDENT` = 学习者无提示正确推导；`PROMPTED_RECONSTRUCTION` = 提示后正确恢复；`UNTESTED` = 未验证。

这些证据是**不同问题的标签，不是同一个优劣排名**。例如原始 ChatGPT 对话可以证明当时用户说过什么，但不等于下周仍能独立推导。

## 新来源进入、冲突与撤销

1. 固定来源版本与真实已读范围，先形成 proposed claim。
2. 检查旧 claim：新结论与旧结论是同口径矛盾、不同测量池、条件变化，还是来源自身错误？不要自动“选最新”。
3. 需要撤回时，保留旧 claim 和原始来源，将其标为 superseded，由新 claim 的 `supersedes` 指向它。无法判清时标 disputed；不要悄悄覆盖。
4. 更新 `index.md`、按时间**追加** `log.md`，运行 lint；重要实验主张再做人工源文核对。完成后才允许用户抽样并推进 Wiki。
5. 同样的内容已在 Archive/Review 很清楚时，链接原材料，不新建冗余正文。

## 自动检查的能力边界

`lint.py` 用标准库检查元数据、日期、ID 唯一性、本地路径存在及越界、来源版本格式、claim 引用、supersede 关联、跨页链接、主目录覆盖、日志格式/顺序和 private 来源错误类型。

它**不会**自动理解自然语言矛盾、核实 40 位 SHA 是否真的指向那个 Git blob、核验网址仍可访问、确认 claim 真正被原文支持、证明日志只追加不重写（要比较 Git 历史）、检测个人隐私全文、检查 learner 的长期记忆。测试 fixture 是人工构造样本，不是对真实 MSA 实验的独立复算。

**W10 不是正式 Wiki 部署**，仅提供平台候选与可执行静态 QA。
