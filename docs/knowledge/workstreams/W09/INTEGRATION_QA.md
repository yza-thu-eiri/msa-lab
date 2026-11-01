# W09 · 第二阶段整合 QA：机制深度、去重、来源与 Codex 可执行性

> 这是**整合文档质量核查**，不是对历史 GPU 运行进行复现。对照源版本 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；共同派工基线 `f533c6411a0b5c4b16f5eac7087618a733769321`。本次新增的主阅读稿、四维合同与两张 SVG 均仅属于 W09。

## 1. 第一阶段 → 第二阶段：有没有补价值、丢事实、重复写？

| 第一阶段 | 新材料做了什么 | 是否保留 |
|---|---|---|
| Git 257/49/13/34/29/0 分类 | 第一章保留为 **OBSERVED_REMOTE**，不把文件数当 run | PASS |
| Git commits `2371cda` 等与 old Handoff 时态差 | 第三章完整解释 10月29日/30日先后，不延续“仍未 push” | PASS |
| `runs/`/checkpoint 被 Git 排除 | 第一章+第二章把 repo absence 和 local absence 分开 | PASS |
| run manifest + dirty patch | 第三章通过一条可 Join 的运行身份证据链深化，而非只列风险 | PASS |
| R0–R8 / C06-C/D / C07/P1 artifacts | 第四章以工作包消费者解释，详细文件路径留 ARTIFACT_INVENTORY | PASS |
| W09 Codex 六份输出 | 明确为总账；W04/W06 四份专项从同一 catalog 派生，避免承诺冲突 | PASS |
| source-reported / local / recomputed | 从单链条改为四个独立维度，保留旧版列表作为历史入口 | PASS |
| Gate tiny/Reference 限制 | 第五章仍注明 Gate PASS 不等于长上下文/性能复现 | PASS |

## 2. 原文与新材料 12 项关键对照

| 核查 | 可核源文件/位置 | 新版必须限定的主张 | 结论 |
|---|---|---|---|
| 01 基线 Git Tree | 本轮真实 GitHub tree@be0f2c8 | tracked 257，src49/tests13/scripts34/configs29，runs0；仅说明远端 tracked files | PASS |
| 02 ignore ≠ lost | `.gitignore` 1–14 | runs、pt/pth、profiler json 不跟踪 ≠ 本地不存在 | PASS |
| 03 本地资料与历史报告 | C06 HANDOFF L20–70 | 训练步骤由历史文档报告，W09 不重算旧曲线 | PASS |
| 04 C07/测试 | Gate P2 Progress L21–59 | 77 passed 是历史测试，28/28 是历史 population 终局 | PASS |
| 05 旧新 push 时态 | Gate Progress L51–59；CURRENT_STATE L113–125；本轮 GitHub GET | 旧“未推”不作为现在事实；两 closure commit 远端可读 | PASS |
| 06 Gate 证明范围 | Gate Handoff L1–44、L68–92 | tiny/two-layer/Reference，不暗示 production GPU kernel | PASS |
| 07 Manifest 实际能力 | `src/msa_lab/utils/run_manifest.py` L15–34 | 当前函数不保存 git diff/untracked patch；不是所有历史 run 已证没有 patch | PASS |
| 08 旧 run dirty-source 风险 | Router Playbook 附录 C L1198–1206 | b8164e5 是 reported base，运行时未提交更改且完整 patch 未存；不能声称已找回 | PASS |
| 09 config/run 分离 | Router Playbook 附录 B/C L1085–1128 | `configs/*.json` tracked ≠ 运行目录 `config.json` 已实测哈希 | PASS |
| 10 checkpoint 源码合同 | `src/msa_lab/training/checkpoint.py` L13–80 | full-state resume vs model-only init 区分，但未实际加载旧 checkpoint | PASS |
| 11 精度/比较口径 | C07 Findings L344–378；Playbook 附录 B | 指标 join 必须包含 dtype/window/denominator/horizon，不同口径不可混合 | PASS |
| 12 老师/学生证据 | COACHING_PROTOCOL：learner-first/evidence；W08 分工 | Codex 工程动作不证明 learner 延迟保持；W09 不搜全量私人 GPT | PASS |

注：`Join Keys`、四维独立 evidence contract、局部输出字段表是**为未来 Codex 提取设计的建议**，不是上述源文件已经实现的 Schema；源文事实和设计建议在主稿中分开。

## 3. 图片语义检查

- `figures/provenance.svg` 沿用第一阶段：直观看 source → report → local artifacts 的证据边界；图中的关系是**可检验依赖**，不是本轮执行日志。
- `figures/evidence_axes.svg` 强调四个判别维度互不替代，不误写成 `hash match ⇒ model reproduced`。
- `figures/join_keys.svg` 将 claim、measurement、run、artifact、source/data/evaluator 明确成可连接对象；旧系统**并没有**自动保存全部字段。
- 图仅用于概念表达，不添加虚构数据图表和历史实验曲线。

## 4. Codex 提取是否按 W04/W06 既有任务闭环？

- W09 总账六份，W04 专项四份，W06 专项四份在 `LOCAL_CODEX_EXTRACTION.md §7` 分别指名。该设计是**统一一次扫描 + 不同消费者**，不删专项任务要求。
- 只读范围、`not_found_in_examined_roots` 绑定扫描范围、实际 hash vs expected、dirty patch 状态、原 run config 与模板的区别均明确。
- 不能访问时交 partial/unknown，不依赖无授权的全盘搜索或 GPU 重算。W05 暂保留索引，不能伪称其补提已经完成。
- 仍然没有真正执行本地 Codex；**本轮的 Codex QA 只针对任务可执行性和字段合同**，不是其运行结果。

## 5. 自验收与保留风险

- `material_quality=PASS_WITH_SCOPE`：新材料与现有原文对照、自身层级一致性/分工去重基本通过。
- `source_coverage=PARTIAL`：C06/C07 本地 runs、checkpoint、原 runtime dirty patch、完整 Codex 会话仍未直接获得。
- `artifacts_reproduced=NO`；`user_acceptance=PENDING`，不重开 Gate，不修改 src/tests、历史原稿或其它 worker 目录。
- 需要后续 W90 确认的唯一定义问题：若其它工作包已形成同类 provenance 概念页，保留 W09 为唯一 owner，其余只放链接，避免重复 Wiki。
- **STOP**：完成 W09 追加材料、Git diff/Markdown link/可下载 PDF 检查后停机，不合并。

