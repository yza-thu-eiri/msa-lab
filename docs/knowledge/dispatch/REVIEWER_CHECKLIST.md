# 每个分支的整合质量验收单

验收内容是**整理后的文档是否忠于旧文**，而不是重新验证历史 GPU 实验。

## A. 独立写入与覆盖
- [ ] 当前分支与 WID、共同祖先 W00 一致，diff 只触及 docs/knowledge/workstreams/Wxx/。
- [ ] SOURCES 列实际读过段落，未读/仅摘要/无法访问单独列出；所有来源版本固定。

## B. 原文一致性
- [ ] CLAIMS 至少抽检 8 条有代表性的主张（不足则全查），逐条记录：原文具体位置→核心措辞→提炼表述→结果。
- [ ] 数字/单位/shape、反例/失败、否定性结论、适用范围、概率性措辞均忠实保留。
- [ ] 不从代码通过、AI 讲解或讲义安排推断 learner 已掌握；不能混淆 source-reported 与本轮 reproduced。
- [ ] 遇到源材料互相矛盾，应并列保存并标 unresolved，不得静默修正。

## C. 整合价值
- [ ] 与 P1 Summary、C03 Closure、Router Review、P3 Learner Notes 去重；已有成熟正文以引用为主。
- [ ] Review 候选可以快速恢复心智模型，非按时间线机械压缩。
- [ ] Wiki 链接建立的是可说明的机制关系，不以页面数作为质量。

## D. 结果与退出
- [ ] 文档/来源链接有效，缺口明确，未写入其它分支文件。
- [ ] 明确 material_quality=PASS/REVISE/INCOMPLETE，source_coverage=COMPLETE/PARTIAL。
- [ ] W10 使用真实 lint/fixture 运行记录，不强制8条学员知识。
- [ ] 自审之后停在该分支，等待用户独立验收；只有用户接受才进入 W90。