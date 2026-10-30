# W09 主阅读版：从 Git 源码到可复查的实验结论

> **这不是 C06/C07 技术结论的另一份综述。** W09 只回答：“某条历史指标到底可追溯到哪里？现在有多少材料真正可读取？缺失的原始证据如何一次性从本地 Codex 补提？”阅读时请同时参考 [证据来源清单](SOURCES.md)、[资产索引](ARTIFACT_INVENTORY.md) 和 [20 条经核对的命题](CLAIMS.md)。

## 1. 五种证据不能偷换

| 类别 | 例子 | 当前是否真正拥有 |
|---|---|---|
| **远端源码** | `src/` 49、`tests/` 13、`scripts/` 34、`configs/` 29 | 已通过 GitHub Tree 检查 |
| **历史报告** | Gate 77 passed、C07 28/28、R4 fixed batch KL | 已读取对应原文 |
| **本地原始工件** | `runs/.../config.json`、`metrics.jsonl`、checkpoint、TensorBoard events | 此环境未取得 |
| **原日志重算** | 从指定 JSONL/CSV 重算末窗均值、行分母、accuracy | 没有执行，等本地 Codex |
| **重新运行实验** | 恢复 checkpoint、按相同环境再训练或 GPU 测量 | 本任务禁止执行 |

最重要的是：**`source-reported` 不等于 `reproduced`；`tracked` 不等于 `backed-up-run`。**

## 2. 这次实际核实到了什么

在固定 `learn/phase3@be0f2c8` 的 Git Tree，合计 **257** 个 tracked files，其中 `runs/` 为 **0**，且 `.gitignore` 明确排除 `runs/`、`*.pt`、`*.pth` 和 profiler trace JSON。用户之前上传的 P2 课程包、v1.5 全课程骨架、Local Codex 初始规则也没有 2026-10 的实验 JSONL/checkpoint。

**但源码闭合确实已远端化**：2026-10-29 Gate Handoff 当时说 `2371cda` 尚未推；较新 CURRENT_STATE 指向 2026-10-30 已 push。此次实际通过 GitHub API 读取到 `2371cda` 与 `2f4f205`，也读到更早的 `be81a97`、`4e4858e`。

所以 W09 不需要再把“是否 push 源码”作为未解决主风险。剩余主风险是 **忽略规则下的 runs 是否有备份、历史运行当时的 dirty source 是否完整可恢复**。

## 3. 为什么同一个 Git commit 仍不足以复现旧运行

![Source-run-provenance evidence graph](figures/provenance.svg)

现有 `run_manifest.py` 记录 `command`、Python/平台/torch/CUDA 与 `git_commit`；它**不记录运行时 `git diff` 或完整 untracked patch**。而历史 Router Playbook 附录 C 明确指出多组运行报告共同 base commit `b8164e5...`，实际存在未提交修改，且完整 patch 当时没有保存。

即使未来在原机找到同一个 `run_manifest.json`、`metrics.jsonl` 和 `config.json`，最多可以确定“这批日志来自某个运行身份”，仍不能直接证明在当前 clean Git checkout 下**可逐位复演**。更重要的是 GPU BF16 非 bitwise deterministic，不能把严格逐位一致设为通用正确性条件。

对于 P3 以后新的 baseline，工程建议是事前保存 run identity：**Git commit + dirty diff/hash + config/hash + data provenance + runtime + checkpoint/state + eval contract**。这是未来增量工作建议，W09 **不修改**旧 `run_manifest.py` 或任何 `src/` 文件。

## 4. W04/W05/W06 为什么要共享一个提取任务

三支都有技术解释，但缺失的是同一台本地设备上的不同数据目录：

| 接收工作包 | 要补的原始资料 | W09 集成职责 |
|---|---|---|
| W04 | R0–R8、R4-pre、config SHA、KL metrics、非安全 R5 | 统一索引路径、源 commit/dirty patch、数据指标可重算程度 |
| W05 | C06-C token/cohort/oracle/forced-local、C06-D switch | 清点原始 CSV/JSON 及来源/分母，不解释 token 机制 |
| W06 | dual-FF checkpoint、四路径、schedule、population、SIGILL | 统一索引 28 batch 资产、hash、精度/评价口径与时序，不替代策略研究 |
| P1 | profiler trace JSON、CUDA Event 相关材料 | 记录 trace 的版本和测量身份，不重跑设备基线 |

分别让三个 Codex 任务反复扫描 `runs/` 并不划算。**W09 做一遍 inventory → 输出 catalog → W04/W05/W06 分别消费同一 catalog 并做自身的科学证据核对**。本轮 [本地 Codex 统一只读任务](LOCAL_CODEX_EXTRACTION.md) 已明确这个分工，不需要现在执行。

## 5. 什么才算补提完成？

一个好的 `W09_ARTIFACT_CATALOG.csv` 对每个文件至少能回答：

- 它到底在哪里、哪个源文曾引用、当前是否实际找到？
- 大小和 SHA256 是真的读取后算的，还是历史报告里的 expected value？
- `run_manifest.git_commit`、实际 `config.json` 与源码补丁对应到什么程度？
- `metrics.jsonl` 可以在什么评价精度、数据集合与聚合口径下重算？
- 哪些信息仍不可用或尚需授权？是否有明确的下一消费者？

**恢复工件的完成≠所有旧实验本轮复现。** Codex 的退出条件是对每个检查过的根目录报告 `observed`、`only-reported`、`not-found-in-scanned-roots` 或 `inaccessible`，并交付脱敏索引。不做 GPU、不把 raw checkpoint 上传到 GitHub。

## 6. 最终结论与 Gate 边界

W09 可以断言：**课程的源码/配置/测试/脚本在 GitHub 上有固定版本，部分关键历史 commit 远端可解析，实验产物和 dirty patch 的完备性尚未本地核验。** 这与 Gate P2 通过并不冲突：Gate 证明 declared tiny-model correctness/training semantics 在当时的证据下通过，不等于旧运行产物已完成跨机器备份。

如果本地补提后发现某 run 无法恢复完整 patch，需标记为 `log-recalculable/source-snapshot-incomplete`，而不是删除它的历史结论或编造完整复现。

**不在 W09 作出的判断**：不把 C06/C07 所有实验重跑、不修正科学假设、不接管 W04–W06 的技术主结论、不评判 learner 记忆、不修改 CURRENT_STATE 或旧 Gate。
