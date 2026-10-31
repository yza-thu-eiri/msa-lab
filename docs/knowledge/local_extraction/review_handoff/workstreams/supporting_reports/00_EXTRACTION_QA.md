# Stage A Extraction QA

- roots checked：4/4（2 artifact roots、2 session roots）
- artifact files read and SHA256 verified：1501/1501
- session files checked：61/61
- session contents readable：8/61
- checkpoint deserialized：0
- training/GPU/pytest：0/0/0
- raw source uploaded：0

## 独立抽查

- artifact catalog 的 `source_id` 与 `actual_alias`：均为 1501/1501 唯一。
- 使用系统 `sha256sum` 独立重算 11 个高价值样本：11/11 与 catalog 一致。
- 样本覆盖 2 个 profiler trace、W04 config/manifest、W05 token/cohort/stage100、W06 population/schedule/sequential manifest/dual-FF checkpoint。
- 4 个历史 expected hash：4/4 与 actual bytes hash 一致。
- catalog 中 1383 行可关联最近的 `run_manifest.json` commit 字段与 `config.json` bytes hash；缺失行主要是无该相邻结构的审计输出/evidence，不以猜测补齐。
- 当前 Git 工作树在生成私有输出后仍无未提交改动。

## Errors encountered

| Stage | Error | Attempt | Resolution |
|---|---|---:|---|
| B2 | `top1_changed` CSV 字段为 `True/False`，整数解析失败 | 1 | 改为显式布尔字符串解析；原始文件未修改 |
| B2 | raw outcome 使用 0–3 code，summary 使用类别名，初次 QA 误标 mismatch | 2 | 使用 summary 内 `category_codes` 映射后比较；四类计数实际一致 |
## Stage C1 / W01 QA (2026-10-31)

1. `608464a:src/msa_lab/reference/masked_dense.py` blob equals `3c73b0f^` exactly (`e5c6147...`): broad C02 patch was fully restored; Stage F session evidence requires narrower mixed-authorization wording.
2. C04 intermediate and completed blobs differ (`823e8b8...` vs `d311907...`); diff directly contains optional LSE path and final layout/return.
3. All three retained profiler traces parsed as JSON: event counts 255 / 46,455 / 102,849.
4. Five required W01 private outputs exist and have mode 0600.
5. Session coverage cross-check found eight P1-window compressed candidates and zero readable contemporaneous P1 sessions; October readable sessions were not promoted to P1 verbatim evidence.
6. Attribution QA: commit author metadata was excluded as person-level code authorship evidence; explicit `Codex edit/refinement` and restore history were retained.

## Stage C2 / W03 QA (2026-10-31)

1. C04 code at `74c2dc0` contains both detach boundaries and the documented token-sum/valid-row-mean reduction.
2. C05 code at `e26f62e` derives mode strictly from `global_step < warmup_steps`; checkpoint schema has no mode field.
3. Exact-resume test source covers split points 1/2/3 and compares model/optimizer/scheduler/trainer/RNG/data-generator state recursively.
4. Six C04/C05-window session candidates were independently counted and all were decoded/validated in Stage F.
5. Historical C04/C05 pytest tool outputs were recovered from sessions; tests were not rerun during extraction.
6. Four W03 private deliverables exist at mode 0600.

## Stage C3 / W08 QA (2026-10-31)

1. Readable session denominator reconciles to 8 = 1 long + 2 short transition/continuation + 1 current extraction + 4 archived short sessions.
2. Four October event chains have user-message and tool-call ordinal locators; raw conversation text was not copied into reports.
3. W01 and W03 overlapping events are cross-referenced rather than duplicated.
4. W02 C01/C02/C03 claims are limited to Git/planning evidence because matching sessions are compressed.
5. Phase-3 transition is separated from S08 Git/docs; no S09/GPU-C01 completion is claimed.
6. Two required W08 private outputs exist; all private files remain mode 0600.

## Stage E / Final Cross-Workstream QA (2026-10-31)

1. Unified index contains 1577 rows; `source_id` and `actual_alias` are each 1577/1577 unique.
2. Stage-E denominator was superseded by Stage F; the final denominator is recorded below.
3. Cross-workstream reuse is represented without duplicate observations: 81 rows have multiple consumers; five profiler sources have joint W01/W09 ownership.
4. Required output matrix exists for W09, W04, W05, W06, W01, W03 and W08; every private file has mode 0600 and the private root has mode 0700.
5. Per-workstream high-value checks meet the minimum: W04 10 run rows; W05 21 aggregate/identity checks; W06 35 schedule/population rows; W01 6 checks; W03 6 checks; W08 6 checks.
6. Fresh Stage E SHA256 recheck covered 12 artifacts across W04/W05/W06/W01 and returned 12/12 matches: R4 and R8 metrics, S1 token effects, S2 oracle selection, two stage100 checkpoints, dual-FF checkpoint, population summary, schedule analysis, and three P1 profiler traces.
7. ChatGPT export remains `BLOCKED_INPUT_NOT_PROVIDED`; blocker output exists and no synthetic conversation metadata was created.
8. Training/GPU/pytest/checkpoint deserialization remained 0/0/0/0. No source artifact or raw private session was copied into Git.
9. Final repository-scope QA confirmed that both the uncommitted diff and the cumulative branch diff against `origin/knowledge/local-codex-extraction` touch only `docs/knowledge/local_extraction/PROGRESS.md`; its sensitive-path scan returned clean.

## Stage F / Compressed Session Recovery QA (2026-10-31)

1. Standard Zstandard frame and no-dictionary requirement confirmed; recovery used system `libzstd.so.1` without dependency installation.
2. 53/53 compressed sources decoded; 51 clean JSONL, two with exactly one NUL-only padding line each.
3. Physical lines 35,810; valid JSON records 35,808; excluded lines 2 and both contain only NUL bytes.
4. 44 decoded project matches + 9 decoded non-project sessions; with eight original readable matches, final project-readable count is 52.
5. No plaintext JSONL was persisted. Recovery output contains only hashes, counts, status, chapter hints and locators.
6. Final unified-index denominator closes: 1501 `HASH_VERIFIED` + 52 `SESSION_VERBATIM` + 9 `SESSION_DECODED_NOT_PROJECT_MATCHED` + 15 `GIT_DIFF` = 1577.
7. All 53 compressed SHA256 values and all 53 decoded SHA256 values are unique; no duplicate content group was silently counted as separate recovered dialogue.
8. W01 eight-session and W03 six-session windows now have direct event/tool evidence; W03 pytest outputs include both an observed intermediate failure and later exit-0 runs.
9. Source/test/runs/checkpoint files remained untouched; no pytest, training, GPU or checkpoint load was performed.

## Stage F errors encountered

| Error | Attempt | Resolution |
|---|---:|---|
| First decode pass treated one NUL-only line in each of two sources as JSON and reported two errors | 1 | Inspected only byte structure; classified exactly two all-zero padding lines, excluded them explicitly, and validated every remaining record |
| Permission-normalization glob applied `0600` to private subdirectories, temporarily removing traversal permission | 1 | No content changed; immediately restored every directory to `0700` and every file to `0600`, then independently verified zero bad modes |
