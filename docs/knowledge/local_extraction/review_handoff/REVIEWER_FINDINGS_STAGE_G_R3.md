# Stage G · Reviewer R3：W04 R2 新 P0 关闭（2026-10-31）

**结论：`W04_LAST20K_REMOTE_NUMERIC_ACCEPTED / R2_NEW_P0_CLOSED`。**

基于远端 `knowledge/local-codex-extraction@1ddabdba9bdb765357e0baeb38fcc289141a6697`，直接读取三个已提交 Git blob 的**完整原文 JSONL**，由 ChatGPT reviewer 在独立分析代码中解析所有 JSON 行，重新计算步数、训练 KL、全候选池 KL 的样本数/均值/**总体标准差**，再与 [W04_LOCAL_EVIDENCE.csv](workstreams/supporting_reports/W04/W04_LOCAL_EVIDENCE.csv) 和 Codex 的 [00_INDEPENDENT_QA.md](00_INDEPENDENT_QA.md) 分别对照。**不是仅引用 Codex 自检通过的结论。**

## 1. 完整文件存在、可读且原文数据可复算

| Run | Git blob | Bytes | Records | step min–max | cadence | train KL n | train mean | train population std |
|---|---|---:|---:|---|---|---:|---:|---:|
| R4 | `8700b2390eb6a0da380570d5b081fb311544d1c3` | 1119685 | 1000 | 198120–218100 | 20 | 1000 | 0.20479926340281962 | 0.00004173431463153982 |
| R5 | `213459c3dda05265b8c4ffb089256e2705044772` | 1240041 | 1000 | 271760–291740 | 20 | 1000 | 0.20477224043011666 | 0.00003751937105804064 |
| R8 | `e9bde3d3337f4466a6ec32bcb68dd82bb36fc16b` | 1196547 | 1000 | 358020–378000 | 20 | 1000 | 0.20153986836969853 | 0.00006939102964214013 |

R8 同文件 `extras.fixed_train_pool_routing_kl`：**n=200、mean=0.2047953263670206、population std=0.0000339963661396793**。R4/R5 的该字段 n=0，未虚构 full-pool 读数。

**远端实读 QC**：
- 每个文件完整读取并分别解析 1000/1000/1000 行，JSON parse 错误 **0**。
- 所有 `global_step` 都位于各自末窗 `(max_step - 20000, max_step]`；严格以 20 递增，没有断档。
- 样本数、mean 和 population std 与 Codex 报告原始 64-bit 结果在 `1e-12` 内一致；与 `W04_LOCAL_EVIDENCE.csv` 的 10 位小数历史汇总一致。
- 复算脚本只在 reviewer 的调用环境运算读取到的 Git blob；**没有运行训练/GPU/pytest，没有修改实验数据**。

## 2. R2 缺陷的闭环

- **旧症状**：三份 `metrics_last20k.jsonl` 在先前远端交付中各仅一个 `\n`；原因是读取了不存在的 `step` 而不是 `global_step`。
- **修复**：Codex payload `f4b8485867f54f692560abb66595d0596dedabfe` 提交三份非空数据并修正 builder/QA；本次最新状态 `1ddabdba9bdb765357e0baeb38fcc289141a6697`。
- **独立结果**：远端三份原始末窗**可读、数据行数与窗口正确、数值可重算，历史报告可支持**。
- **状态**：`R2_NEW_P0=CLOSED`；`W04_REMOTE_RAW_WINDOW=ACCEPTED`，不要求本地 Codex再重做导出。

## 3. 尚未证明什么

- 只针对远端交付的三个时间窗核算；**没有读到本地源 `metrics.jsonl` 全文来逐字节核对 excerpt 是否与原文件完全一致**。Codex 报告它已做本地 byte-equivalence；这属于其本地 QA 证据，不等于本 reviewer 独立读原源完成比对。
- 没有重跑 R4/R5/R8 训练，也没有证明 KL 平台的因果归因全部正确。R8 `train` 的平均值 `0.2015398684` 和 `full-pool` 的 `0.2047953264` 是**不同测量集合**，不可混用。
- W05/W06 的先前 [R2 审查](REVIEWER_FINDINGS_STAGE_G_R2.md) 范围不变；W08 GPT 网页会话、缺失实验 stdout 与整体 learner 掌握程度仍未因此得到证明。
- **关闭 P0 不等于 Stage G 全 Work/长期知识管理整体已完全验收，不自动触发 W90 或修改课程。**

对应历史发现： [R2：初次发现空白原文](REVIEWER_FINDINGS_STAGE_G_R2.md) · [远端 QA](00_INDEPENDENT_QA.md) · [W04 历史数据表](workstreams/supporting_reports/W04/W04_LOCAL_EVIDENCE.csv)。
