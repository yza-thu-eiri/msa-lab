# W09 · ARTIFACT_INVENTORY：可追溯工程证据和恢复优先级

> 本表所列 “local-only” 仅说明**原文报告过且固定 Git Tree 没有跟踪**，并非当前真正观察到文件，更不意味着文件永久不存在。列出的目录名称只用于原机只读搜索。历史指标/运行次数由文档报告，不是 W09 新实验。

## 1. 工程资产分层

| 类型 | 冻结 Git 中 | 本轮实际访问 | 证据级别 / 下一消费者 |
|---|---:|---|---|
| `src/msa_lab` | 49 tracked files | Git Tree + checkpoint/run_manifest/engine 关键代码 | **OBSERVED_REMOTE**：可检查当前 source contract，不能倒推旧 dirty patch |
| `tests/` | 13 tracked files | Git Tree；未运行 pytest | **TRACKED_CODE**：77 passed 是 Gate 文档历史报告 |
| `learning_tasks/` / `learning_debug/` | 6 / 7 tracked | Git Tree | **TRACKED_CONTRACTS**：历史断言存在，不等于新通过 |
| `scripts/` | 34 tracked | Git Tree；读取分析入口/Playbook 映射 | **TRACKED_PRODUCERS**：不等于原始数据或已重新执行 |
| `configs/` | 29 tracked | Git Tree | **TRACKED_TEMPLATES**：不能将配置模板 SHA 与 run 实际 config SHA 视为同一 |
| `benchmarks/` / `evidence/` | 1 / 4 tracked | Tree，profiler README | 少量文档/表格可用；JSON profiler trace 被排除 |
| `runs/` | **0** tracked | 本轮远端不存在可读取 bytes | **REPORTED_LOCAL / UNVERIFIED_LOCAL** |
| `*.pt` / `*.pth` | `.gitignore` 排除 | 未获取历史 checkpoint bytes | **REPORTED_LOCAL / UNVERIFIED_LOCAL** |
| Codex terminal/session/reflog | 无标准公开目录合同 | 未访问原机器 | **UNKNOWN_LOCAL**，受隐私权限限制 |

## 2. 按原有研究阶段的资产线索

| 范围 | 原档指向的入口/具体产物 | 源依据 | 当前观察状态 | 是否可单靠 Git 复现原 run |
|---|---|---|---|---|
| P1 | `evidence/profiler_traces/*.json`、Dense/masked-dense/gathered-sparse trace | `evidence/profiler_traces/README.md` | JSON 未跟踪、文档可读 | **不能**重放原测量；可重新生成但非同一次 |
| P2-C01–C05 | `reference/...`、`training/checkpoint.py`、`learning_tasks/`、`tests/` | Gate Findings completion matrix | 原始代码/测试均 tracked，旧失败/修复轨迹未恢复 | 语义代码可检查；不可当历史测试新运行 |
| C06-A | `runs/c06_a_dense_until_stopped/`（若真实存在以原机为准）、Dense metrics/checkpoint | C06 Findings/Progress、Handoff | 运行成果 **source-reported** | 否；终点 320,716 为历史报告 |
| C06-B R0 | `runs/c06_b2_msa_layer1_full_until_stopped/`、`checkpoint_step_20000.pt` | Playbook 附录 B/C | `config` hash 报告、源目录未跟踪 | 否；run-time dirty 状态未完整保存 |
| C06-B R1–R4 | `runs/c06_b25_frozen_main_lr_sweep/{smoke_1x,index_lr_1x,fixed_batch_index_lr_10x,fixed_batch_index_lr_1x_formal}/` | Playbook 附录 B/C | 路径和部分 config hash 是历史记载 | 否；需实际 logs、checkpoint、配置 |
| C06-B R4-pre/R5–R8 | `fixed_batch_index_lr_1x/`（pre）及 decay/batch8/seed3101/rotating microbatch | Playbook 附录 B/C、C06 progress | R5 历史明确**非安全停止**；路径仅列已知/部分由原机搜索 | 否；不能把 pre 当正式对照、也不能补写 final |
| C06-B 函数审计 | `runs/.../fixed_batch_function_audit.json`（文档记 SHA256 `c04b1940...`） | Playbook 附录 C | 单项 hash 文档报告、未重算 | 否 |
| C06-C token | `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.{csv,summary.json}`、cohort、odd-flip、oracle | Playbook 附录 C §15–18 | 原档列出 producer 脚本与 outputs，当前未见 bytes | 否；恢复需 raw CSV/JSON |
| C06-C support policy | 同目录 `*morphology*`、`*recency_ranking*`、`*forced_local_counterfactual*` | Playbook 附录 C §19–21 | source-reported，未看到 raw | 否 |
| C06-D | `runs/c06_d_review_stage100/{full_checkpoint_audit.json,sparse_checkpoint_audit.json}` 和 `runs/c06_d_review_trajectory5/support_trajectory.json` | Playbook 附录 C §23 | local-only 路径仅文档可查 | 否 |
| C07 anchor/intervention | `runs/c07_prepared/checkpoint_step_20000_dual_ff.pt`、FF/FS/SF/SS mode interventions | Gate Handoff/C07 Progress | checkpoint 历史 hash 可对，未在此打开 | 否 |
| C07 schedule | `runs/c07_prepared/schedule_analysis.json`、stage100 logs、queue manifest | Playbook 附录 C §24、Gate Handoff | 历史 SHA256 可对，未在此打开 | 否 |
| C07 population | `runs/c07_prepared/population_interaction_summary.json`、7×4 batch，以及 `runs/c07_population_interaction/` | Gate Handoff/C07 Progress | 28/28 是文档报告，不是本次统计 | 否 |
| C07 SIGILL 诊断 | `runs/c07_sigill_repro.7LDgyT/batch_0.json` | Playbook 附录 C | 中间失败与恢复应同存，未看到此文件 | 否 |
| Gate P2 | `2371cda`、`2f4f205` commits + 77-test 日志 | Gate Handoff/Progress、CURRENT_STATE | 两个 commit 远端**已实际 GET 成功**；77 是旧报告 | 完整已保存源码可检查，不能由 commit 重建 ignored runs |

**本地工作优先级**：首先保住“原 run config/metrics/checkpoint 与对应源版本”；其次审计缺少的 dirty patch 可恢复程度；随后才补高体量 token/四态明细的可检索摘要。保留证据不意味着必须把原始巨型训练数据复制回公共 Git 仓库。

## 3. 四份关键历史 SHA256（仅预期值）

| 文件 | 历史文档报告的 SHA256 | 当前状态 |
|---|---|---|
| `checkpoint_step_20000_dual_ff.pt` | `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8` | 未实测 |
| `population_interaction_summary.json` | `50db4dccd9c7a39e49c0d60f3719a46ac60072b10237366772d4843bf556fdae` | 未实测 |
| `schedule_analysis.json` | `f79ba82945be7221103d411ad07d0e873142aea506fca286a7a99d8b9d6b9ddd` | 未实测 |
| C06 `token_effects_summary.json` | `2ed3e42b80a294212d49d788df6f680718664c98fbc7e640ec0cd2545d2489bc` | 未实测 |

这四条来自 [Gate P2 Handoff](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L51)；不要误用为本轮 hash 验证结果。

## 4. 需要特别标注的复现风险

1. **`run_manifest.py` 当前只记录 `git_commit` 和运行环境摘要，不记录 `git diff`/untracked code 快照**。Playbook 附录 C 明确表示历史 run 的 base commit `b8164e5...` 相同，但运行时有未提交源码改变且完整 patch 未保存。因此原 run/source 的逐位恢复程度**尚未知**。
2. **配置模板≠最终运行配置**。Git 上 `configs/*.json` 是可重用配置版本，Playbook 的 config SHA256 只是原历史报告；需要原机 `runs/.../config.json` 比对，不能默认匹配。
3. **historical source pushed≠remote experiment backup**。2026-10-29 Gate Handoff 的“closure 本地未推”被 10-30 `CURRENT_STATE` 的远端确认更新；runs 仍未验证备份。
4. **报告成功≠可重放成功**。 `77 passed in 9.96s`、C07 `28/28`、R5 非安全停止是原历史结论；本轮没有运行 pytest/GPU 或统计日志。
5. **完整 checkpoint 不应被不可信反序列化**。`checkpoint.py` 的 `torch.load(..., weights_only=False)` 对任意外部输入不安全；本地 Codex 只需文件大小、SHA、run manifest 元信息及来源映射，不直接执行非可信 checkpoint。

## 5. W04/W05/W06 的消费方式（去重）

- W04/Router fitting 的训练数值原文归 W04；W09 只给其 R0–R8 **数据真实可访问等级、config/commit provenance 与缺口**。
- W05 的 token/support 反事实原解释归 W05；W09 只提供 raw CSV/JSON 是否仍存在、在哪个报告中可复查。
- W06 的两层执行/时间成本逻辑归 W06；W09 只负责 dual-FF anchor、intervention、logs、population 和 scheduler artifact 的可靠来源。
- 对所有 Wxx，**已 push 的源文/代码** 与 **原始运行可恢复** 是两个独立维度；只要 W09 未得到本地 run，就坚持 `source_coverage=PARTIAL`。

下一步详见 [LOCAL_CODEX_EXTRACTION.md](LOCAL_CODEX_EXTRACTION.md)；它用于最后批量执行本地证据补提，不代表当前已访问本地工作树。
