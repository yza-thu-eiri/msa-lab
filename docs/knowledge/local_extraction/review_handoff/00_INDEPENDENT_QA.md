# Stage G 独立 QA

状态：**PASS**。

## 结构与来源

- source manifest：`1577` 行，唯一 source ID `1577`。
- publication status：`{'INDEX_ONLY': 1362, 'FULL_TEXT': 141, 'EXCERPT': 74}`。
- sessions：Stage F marker match `52`，Stage G 排除其他项目 cwd 假阳性 `5`，实际发布 `47` 个 source、`126` 个 chunks；chunk hash mismatch `0`，无效 JSONL 行 `0`。
- claim matrix：`12` 条；未知 source ID 引用 `0`。
- runs 可读文件数：`168`。

## 安全与可读性

- 扫描交付文件数：`342`；UTF-8 失败：`0`。
- 已在组装阶段替换 credential-like 字段：`2` 个匹配，分布于 `1` 个 session chunks；manifest 逐 chunk 登记。
- QA 后残留高风险凭据模式：`无`。
- 未上传 9 个 non-project sessions；checkpoint/权重/trace 与无必要大表保持 INDEX_ONLY。

## 最大文件（bytes）

- `965442` `00_SOURCE_MANIFEST.csv`
- `674314` `workstreams/supporting_reports/W09/W09_ARTIFACT_CATALOG.csv`
- `477700` `runs/W06/c07_prepared/population_audit_queue.log`
- `431370` `runs/W05/c06_c_historical_paired_audit/layer1_step50000_forced_local_counterfactual_changed_group_rows.csv`
- `408937` `runs/W05/c06_c_historical_paired_audit/layer1_step50000_forced_local_counterfactual_smoke_by_group_row.csv`
- `408937` `runs/W05/c06_c_historical_paired_audit/layer1_step50000_forced_local_counterfactual_masked_smoke_by_group_row.csv`
- `400000` `sessions/SRC-01529_rollout-2026-10-22T09-17-38-01a1612f-649e-7731-8ad0-6bae0e8a03ee_part018.txt`
- `400000` `sessions/SRC-01529_rollout-2026-10-22T09-17-38-01a1612f-649e-7731-8ad0-6bae0e8a03ee_part017.txt`
- `400000` `sessions/SRC-01529_rollout-2026-10-22T09-17-38-01a1612f-649e-7731-8ad0-6bae0e8a03ee_part016.txt`
- `400000` `sessions/SRC-01507_rollout-2026-08-28T14-09-07-01a046fc-7eee-7630-bb7e-e583f637a8e5_part008.txt`

## 结论边界

此 PASS 只证明交付结构、来源分母、文本/哈希一致性与所列高风险秘密模式检查通过；不证明历史实验已重现、学习结论已验收或缺失证据不存在。
