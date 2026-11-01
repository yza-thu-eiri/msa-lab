# W09 · 深化机制：证据是多维合同，不是单一成熟度进度条

> 本专题补足第一阶段的源文件清单与等级表：学习者需要能独立判断一条实验结论的证据缺在哪一环，以及如何设计可复查的 run identity。它不重新评价 C06/C07 的算法结论，不重新执行旧实验。事实从冻结 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的文档、源代码、Git Tree 和本轮真实远端 GET 得到；涉及未来最佳实践的部分明确标注为**工程建议**。

## 1. 先分开四个互不替代的问题

`某文件有吗？`、`它是正确的那份吗？`、`可以据它重算指标吗？`、`历史计算可以重演吗？` **不能简单排序成一个 enum**：

| 维度 | 最小问题 | 可以观察到的证据 | 绝不自动推断 |
|---|---|---|---|
| **Availability** | 目标字节在哪里？能不能读？ | `tracked_remote / observed_local / reported_only / not_found_in_examined_roots / inaccessible` | Git 没跟踪 ≠ 本机不存在 |
| **Identity / Integrity** | 读到的是否原报告所指版本？ | 实际 size、SHA256；expected 与 actual 分字段；config/run ID | 看到同名文件 ≠ 原实验那份 |
| **Metric validity** | 输出能否在相同统计条件下复算？ | JSONL/CSV schema、window、denominator、dtype、horizon、row/filter | 数字相同 ≠ 计算口径一致 |
| **Execution reproducibility** | 能否在有来源的代码/状态下重新执行？ | Git base、dirty patch、依赖/设备、数据流、checkpoint/optimizer/RNG | 配置和日志完整 ≠ 历史运行逐位复现 |

**这四者不一定单调升级**：例如一个 checkpoint 可以获得 `actual_hash_match`，但因为没有安全的反序列化授权，模型行为仍不可审；一个 CSV 能依据日志重算出平均值，但最初执行的 dirty source 永久缺失，则仍不是可重演的原 run。

当前 W09 已实际核查的只是远端 tree、提交存在性及文档记录：固定树 **257** 个 tracked blobs，其中 `src=49`、`tests=13`、`scripts=34`、`configs=29`，`runs=0`。这属于**代码与存储可见性事实**，不是任何 local run 的 hash 验证。[[源：`.gitignore`](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/.gitignore) · [Gate Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L83)]

## 2. 一条 claim 必须能够 join 回它的运行身份

真正的任务不在于堆叠更多文件，而是让任何被保存的数值都能沿一条明确、可审查的关系链返回真实输入：

```text
claim_id + reporting_source@commit
                  |
          measured metric
  (name/unit/window/denominator/eval precision/horizon)
                  |
               run_id
                  |
        actual config + SHA256
                  |
       source snapshot identity
       (commit + runtime dirty state)
                  |
    input data / seed / cursor / checkpoint
                  |
      produced artifact + actual SHA
```

**本项目的例子：** “C07 28/28 population audit”由 Gate Handoff 与 C07 Progress 报告；未来本地 Codex 要分别找到 `population_interaction_summary.json`、7×4 batch 明细、真实目录与对应 hash，再确认 token 分母和 BF16 评价口径。不能仅用 `schedule_analysis.json` 的存在推导 population 已重算。[[源：Gate Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L12) · [历史 SHA](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L51)]

**另一个例子：** R0–R8 的图由各 run 的 `metrics.jsonl` 汇总；固定训练池和 held-out 的 KL 不是同一个观测集合。同一张图上的 config SHA、source、训练数据身份与统计 window 必须一起保留；单个 `0.205` 并不形成独立可审计证据。[[源：Router Playbook 附录 B–C](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085)]

### 建议的最小 Join-Key（工程设计建议，尚未实现）

| 实体 | 最小 key | 注意 |
|---|---|---|
| claim | `claim_id + source_doc@sha + source_line` | 同一 claim 可能有不同历史版本 |
| run | `logical_run_id + actual_config_sha + observed_run_path_alias` | R4-pre 和 R4 formal 必须分开 |
| artifact | `run_id + relative_path + actual_sha256` | 未找到时 `actual_sha256` 必须为空 |
| measurement | `artifact_id + metric + window + denominator + precision + horizon` | 避免跨数据池/跨精度比较 |
| source snapshot | `git_commit + dirty_patch_hash_or_unknown` | `git_commit` 单独不是执行时源码指纹 |

此 schema 是为**后续 Codex 提取结果**拟订的消费合同，不反称旧训练系统早就按照它实现。

## 3. 为什么 source closure 已推送，但历史 run 仍可能不完整？

要分三个时间点：2026-10-29 Gate Progress/Handoff 写入 `2371cda` 当时仍 local-only；较新的 `CURRENT_STATE` 记录 2026-10-30 已推送。W09 直接通过 GitHub GET 验证 `2371cda`、`2f4f205` 可解析。于是“源码 closure 是否上远端”**不再是本轮未证主风险**。[[源：Gate Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L51) · [CURRENT_STATE](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L113)]

但是 `.gitignore` 排除了 `runs/`、`*.pt`、`*.pth`。更深的问题是当前 [run_manifest.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/utils/run_manifest.py#L15) 记录的是 command/环境摘要和一个 `git_commit`，**不自动附加 dirty diff 或未跟踪源文件的快照**。Playbook 另记录，旧实验使用同一 base `b8164e5...` 却有 runtime uncommitted source，完整 patch 没保存。[[Playbook 证据边界](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198)]

这应保留为一个**可审计缺口**，不应扩张为“所有旧 run 都不可复现”；未来仍可能从授权的 local worktree/reflog/Codex session 找到片段，或者只能做到日志重算。没有证据前状态保持 `source_snapshot=unknown/partial`。

## 4. 把“检索不存在”写成可反驳的结论

以下五个状态语义不同，不能全部归入 `missing`：

- `reported_only`：已有源文定位，但没有直接读取字节。
- `not_found_in_examined_roots`：**给定了检查根目录与搜索方法**，这些根目录中没有找到；允许其他设备/目录仍存在。
- `inaccessible`：权限、离线设备、加密存储、未授权会话导致无法检查。
- `observed_local`：实际读取到文件的元数据/内容，记录 path alias、size、mtime 和 actual SHA。
- `verified_against_expected_hash`：需要 `observed_local` 且真实计算的 hash 匹配已报告的 expected hash；没有 expected hash 时可保存 actual，但不声称“匹配”。

至少为一次检索留下 `scope_root`（脱敏别名）、`command_or_method`、`time`、`readability`、`result`。只有这样，未来才有可能说清“哪些地方找过、哪些地方还没找”。

## 5. 一次 inventory，不等于把所有科学 QA 合并成一个任务

W09 统一回收**文件身份、来源、hash 和目录**。W04 仍然判断 fixed32/held-out KL 和 R3/R4/R5 历史实验证据；W05 判断 token/cohort/Oracle 与 support 的分析口径；W06 判断 schedule、FP32/BF16 evaluator 和 28/28 的分母、时点。W08 负责 GPT 原始学习对话，W09 只索引本地 Codex 的授权技术会话。

因此未来操作顺序应是：

```text
一次授权扫描 → canonical catalog / provenance gaps
                         |
                per-workstream filtered views
              W04          W05         W06
              |             |            |
        各自按原合同复核指标与实验限制
              |             |            |
             最终交由用户逐包验收，W90 再集成
```

**不能**把“扫描一次”理解成“只交六份 W09 文件就自动满足 W04/W06 已承诺的独立四份补提报告”。应由同一 catalog **派生**所需专项成果，而不是每个任务重复扫磁盘。见 [LOCAL_CODEX_EXTRACTION.md](LOCAL_CODEX_EXTRACTION.md)。

## 6. 三个无提示恢复问题

1. 某工件 Git 中不存在，但文档给出 SHA256；能否说它丢失、被验证或者实验不可重现？每一种说法还缺哪一项事实？
2. 两条 run 的 `manifest.git_commit` 完全相同，实际指标不同。这能证明它们只是 CUDA nondeterminism 吗？还需要什么 runtime provenance？
3. `metrics.jsonl` 与 expected SHA 对上，但原 dirty source 永远找不到。此时哪些**结论可以升级为已重算**，哪些还不能声称是 reproduced run？

**验收边界**：本专题是可迁移的证据审计心智模型。原始 C06/C07 技术结论仍由 W04/W05/W06 拥有；local-only 原材料未取得时，`source_coverage=PARTIAL`，不改 Gate PASS、不补写新实验。
