# W10｜来源与读过的范围（2026-11-01）

| 真源 | 固定版本与实际核对范围 | 使用之处 |
|---|---|---|
| [Karpathy 原始 LLM Wiki Gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) | 2026-11-01 访问；`llm-wiki.md` §core idea/architecture/operations/indexing and logging/why this works，网页 63–117 行；网页显示 1 revision，**未读取对象级 Git SHA** | 不变原始来源、可变 wiki 层、schema、增量 ingest/query/lint、index/log |
| [COACHING_PROTOCOL](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/COACHING_PROTOCOL.md) | `learn/phase3@be0f2c8`；40–64 行 Archive/Review 与触发点；333–355 行延迟提取 | Wiki 不替代旧事实真源，不从 Gate 推断长期记忆 |
| [KNOWLEDGE_RETENTION_MATRIX](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/KNOWLEDGE_RETENTION_MATRIX.md) | 同 commit，1–89 行 | A/B/C 检索/复习分级，保持状态不能凭代码通过升级 |
| [PHASE1_SUMMARY](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md) | 同 commit，1–145 行 | Block→token support、GQA、Event/Profiler、低效 Reference 限制 |
| [MSA_ROUTER_REVIEW_GUIDE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/MSA_ROUTER_REVIEW_GUIDE.md) | 同 commit，1–98 行；并核对章节标题 | Index/Main 角色、Routing-KL 平台与模型边界 |
| [W10 task](https://github.com/yza-thu-eiri/msa-lab/blob/f533c6411a0b5c4b16f5eac7087618a733769321/docs/knowledge/dispatch/tasks/W10_wiki-platform.md) | W00 `f533c641...`；全文 | W10 独占目录与禁止自动合并 |

Karpathy Gist 提供的是概念模式，**不是** MSA Wiki 的实证收益。W10 的具体字段、Python lint、停止阈值来自本工作包设计，必须另外实验验证。2026-11-01 的 ChatGPT 导出属于私人原始资料，只能引用经过审查的脱敏 W08 结果，不将私人 transcript 放入 Wiki。
