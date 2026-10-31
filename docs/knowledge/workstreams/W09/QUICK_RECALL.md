# W09 · 90 秒复习卡：一条实验结论的证据来自哪里？

> 主入口：[W09 五章整合深读](INTEGRATED_STUDY_GUIDE.md)。本卡不背 C06/C07 实验数字，专门练习工程证据的可靠性判断。**历史实验结果尚未由 W09 重算**。

## 五个对象（先说清彼此不是一回事）

**Source**（Git 代码/脚本）→ **Run**（某次运行的真实 config/source/data/optimizer 身份）→ **Artifact**（JSONL/CSV/checkpoint）→ **Measurement**（按口径提取的值）→ **Claim**（在某份报告中作出的结论）。

![四维证据合同](figures/evidence_axes.svg)

## 四个正交问题

| 问题 | 判断要点 |
|---|---|
| 文件在哪里？ | `tracked_remote` / `observed_local` / `reported_only` / `inaccessible` / `not_found_in_examined_roots` |
| 文件是否对版？ | actual vs expected SHA256；**expected 不是 verified** |
| 指标是否算过？ | `window + denominator + dtype + horizon`；原文报告≠本轮重算 |
| 历史运行能否重演？ | `source commit + dirty patch + config + data/seed/cursor + optimizer/RNG + runtime` |

## 本仓库三个高价值提醒

- 冻结 Git Tree 有 257 个 tracked 文件，`runs/0`；**远端没跟踪，不等于本地不存在**。
- Gate 10月29日曾说 `2371cda` 未推；后来已远端可解析。**历史状态必须带日期**，但 runs 远程备份仍未确认。
- `run_manifest.py` 只记录 Git commit/环境摘要，历史部分 run 的 dirty patch 没有完整保存。**同一 commit 不是充分的运行身份证明**。

## Codex 批处理记忆法

`一次授权只读扫描 → W09 canonical catalog → W04/W06 各自专项材料 → 用户验收`。

**不能**以统一 catalog 取代已承诺的 W04/W06 四份专项交付；不能把 Codex 未经授权可访问的目录写成“没有”。

## 三道冷启动题

1. Git 不跟踪某 checkpoint，但原文给出 SHA256，你能判断文件遗失了吗？能说 hash 已核验吗？
2. 一份 `metrics.jsonl` 的 KL 可重算，但原 dirty patch 没了。还能说什么，不能说什么？
3. W04 的 KL 与 W06 的 28/28 为何需要同一 catalog，却又必须分别做领域 QA？

**当前自验收**：仅文档与远端资产层 PASS；local-only runs/Codex 原件仍为 PARTIAL。原始入口：[SOURCES](SOURCES.md) · [CLAIMS](CLAIMS.md) · [本地 Codex 任务](LOCAL_CODEX_EXTRACTION.md)。
