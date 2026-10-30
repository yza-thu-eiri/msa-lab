# W09 · REVIEW_CANDIDATES：让工程结果真正可追溯，而不是背运行表

> W09 不再复述 Router fitting 或 C07 传播机制；这些属于 W04/W05/W06 的知识正文。W09 长期知识价值是**如何辨认工程证据的可靠程度和不可复原风险**。日常读 [EVIDENCE_RECOVERY_GUIDE.md](EVIDENCE_RECOVERY_GUIDE.md) 的四层地图，历史资产查 [ARTIFACT_INVENTORY.md](ARTIFACT_INVENTORY.md)。

## 候选卡一：Git 已保存 ≠ 实验可复现

**从哪里出发**：课程源码、测试、config、script 全部存在，甚至 `2371cda` 已远端可读，但某次历史训练仍不一定能按同样源码、数据与优化状态重现。

**最小推导**：
```text
source commit  +  runtime dirty patch  + run config / dataset provenance
       + model/optimizer/scheduler/RNG/data cursor state
       + hardware/runtime / precision / evaluation definition
       = 具有复现身份的单次历史实验
```

**本项目反例**：已有 `run_manifest.py` 只保存 commit/command/环境摘要；Playbook 附录明确写 `b8164e5...` 基础上存在未提交源码，而完整 patch 未保存。即便 `metrics.jsonl` 完整，仍可能只能达到 `recomputed-from-log` 而非 `replayed-identical-run`。

**未来消费者**：P3 GPU baseline、P4 kernel parity、P5 runtime 每次对比都会遇到“同一代码/不同执行”的版本归因问题。未来新 run 应在用户授权的工程阶段单独改进 manifest/保存补丁，而**W09 只记录建议，不改当前源码**。

## 候选卡二：实验产物与指标的证据等级

| 等级 | 能诚实说什么 | 不能说什么 |
|---|---|---|
| DOCUMENT_REPORTED | Findings/Playbook 记录训练和指标 | 我这次重新读取并算过日志 |
| TRACKED_SOURCE | GitHub 有代码、测试、配置模板 | 当时 GPU 是此 clean tree 执行 |
| OBSERVED_LOCAL | 真正找到某个 JSON/CSV/pt 并登记大小/哈希 | 其数值已核对且与原文匹配 |
| VERIFIED_HASH | 实际计算 hash 与原档一致 | 数据统计或模型行为也已复验 |
| RECOMPUTED_FROM_LOG | 从原始日志依同 window/denominator/dtype 计算 | 训练/Kernel 已重新跑通 |
| REPRODUCED_RUN | 相同预定义条件下实际重新执行并对照 | 默认逐位 bitwise 同一 CUDA 轨迹 |

**重要例子**：C07 `28/28` 有完整历史报告和 hash；W09 在 GitHub 只能看到 summary 来源，但本地 JSON 未取得，因此只能标 `DOCUMENT_REPORTED`。有 raw JSON 后才可能升级为 `OBSERVED_LOCAL / VERIFIED_HASH / RECOMPUTED_FROM_LOG`。

## 候选卡三：版本状态要带时间戳

同一问题不能把“10月29日尚未 push”当成永恒风险：当日 Gate handoff 记 local closure，10月30日 CURRENT_STATE 记录已 push，而**本轮 GitHub API 确实解析了历史提交**。对应两个不同疑问：
1. **是否已有远端 source snapshot？** 对已确认提交回答是。
2. **是否已备份当时 runs/checkpoint/dirty patch？** 仍为 unknown，不能沿用第一个肯定替代第二个。

同理，R5 已看到 step 291740，不等于成功产生 final checkpoint；C07 SIGILL 中断不等于最终 28/28 失败。时间/阶段是来源事实的一部分。

## 候选卡四：日志能否成为未来证据，取决于设计时是否保存身份

`metrics.jsonl` 可以重算一组 loss，但缺少 config、run SHA、checkpoint、data cursor 或 precision 定义，就无法公平连接到“哪一个模型、哪一条训练轨迹”。**只保留平均指标是统计汇总，不是完整因果证据**。

用户未来需要的并不是无限增长的日志，而是“每项主张能在几步内找到唯一源、运行条件和不能证明的边界”。所以推荐一次性在 W09 本地任务中恢复索引，避免 W04/W05/W06 分别重新扫一轮原始日志。

## 不做的事情

- 不评判 W04 的 Router 是否真的学会、W05 的 odd flips 根因、W06 的最优 schedule；证据 owner 与科学结论 owner 分开。
- 不删除已有详细进度/失败日志以追求简洁，不把早期课程归档误写成 2026-10 实测。
- 不把 Codex patch 出现次数当 learner 的认知成绩，也不从单次 Gate success 推断长期保持。
