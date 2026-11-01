# W90｜全十包最终用户验收（2026-11-01）

**当前：AWAITING_FINAL_USER_DECISION。** W01–W10 已全部按各自约定进入 `knowledge/integration-staging`，不是合并到正式课程。技术正文没有因 W08–W10 补证而重写。

## 只需要验收三件事

### 1. 这是不是你愿意以后用的入口？

阅读 [LEARNING_ENTRY](LEARNING_ENTRY.md)，重点检查最初的几句话能否让**隔了几个月回来复习的人**理解每篇要解决什么，而不必先记起代码变量和内部术语。

重点提醒：W01–W07 的此前阅读抽样用户已经接受过，**不用重新逐篇审核 85 份文件**。现在更需要看后面 W08–W10 的新入口是否清晰、是否抢占了原有学习主线。

### 2. 三个新包边界是否合理？

| Work | 我们此次真正得到的内容 | 应该坚持的限制 |
|---|---|---|
| [W08](../workstreams/W08/README.md) | 可定位的 GPT 历史学习行为、AI 提示前后比较、教学表达问题 | 完整私人对话不上 GitHub，不能用旧聊天算跨周记忆 |
| [W09](../workstreams/W09/README.md) | 从原件恢复证据，区分“文件有吗、是不是那份、指标可复算吗、训练能重演吗” | 日志重算≠实验重跑，保留 dirty patch 未知 |
| [W10](../workstreams/W10/README.md) | Wiki 的知识来源、更新/撤销规则和可执行格式检查 | Wiki 真实学习收益/检索成本未比较，**不启用自动扩写整库** |

完整交叉去重依据见 [OWNERSHIP_AND_DEDUP](OWNERSHIP_AND_DEDUP.md)。技术证据与检查结论见 [INTEGRATION_QA](INTEGRATION_QA.md)。

### 3. 你最终想采用哪个动作？

- **A｜确认 W90 全十包在 staging 的最终验收；授权开始准备一个单独的 `learn/phase3` PR 方案**。此选项**不等于**直接 merge `learn/phase3`，后续还要决定哪些文件真正进入正式课程。
- **B｜只确认 W90 staging 的内容与结构，暂时不制作向课程分支的 PR**。保留 staged 资料，现有课程不动。
- **C｜指明具体文件/内容需要修订**。仅处理不合格段落，不为了整齐重写其它通过部分。

## 这次审查通过的技术事实与边界

- W01–W10 共 **124 个** Work 源文件，逐个对照 worker Git tree 无缺失；W01–W07 仅保留 11 处以前获准的修订，W08–W10 的全部文件与源分支 blob 一致。
- 此次对 staging 的最小变更范围：`docs/knowledge/workstreams/W01..W10/` 与 `docs/knowledge/integration/`；`src/`、`tests/`、`CURRENT_STATE.md` 不变。
- 24 份关键文档的本地 Markdown 链接静态检查无文件目标缺失。
- W10 本地原工作目录 lint 与 1 正 + 13 负 fixture 真正执行通过；GitHub staged 版本已做结构核对，**并未将 staged 字节重新下载执行**。真实 Wiki vs Archive+Review 受控 A/B **未做**。
- 没有用户新闭卷训练结果，也没有重新跑 GPU。过往个人学习记录与工程证据级别不互相替代。

**到此为止，不自动创建 PR、不自动合并。** 等用户给出 A/B/C 决定后再执行与之对应的下一步。
