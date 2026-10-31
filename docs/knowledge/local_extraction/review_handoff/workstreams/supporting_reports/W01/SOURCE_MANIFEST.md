# W01 Source Manifest — Stage F recovery

Scope: Phase 1, 2026-07-26 through 2026-09-05. Private local report.

## Source classes actually read

| Class | Status | What it establishes |
|---|---|---|
| Git history | READ | exact patch chronology; Git author alone is not person-level authorship |
| Frozen records / notes | READ | repository-recorded gates and later interpretation |
| Profiler artifacts | READ/HASHED | retained trace bytes and parseability; not a new GPU run |
| P1 Codex sessions | DECODED/READ | contemporaneous user, assistant, tool-call and tool-output locators |

## Recovered contemporaneous sessions

Eight P1-window `.jsonl.zst` files were decoded in memory with the system `libzstd`: 2026-07-30, 2026-08-01, two on 2026-08-02, 2026-08-26, 2026-08-28 and two on 2026-08-30. All eight are project matches and all their non-padding JSONL records parse. No plaintext session file was persisted.

These sessions now provide direct event evidence for C01–C05. Reports retain only paraphrases and ordinal locators. Raw dialogue remains in the original compressed source.

## Key retained profiler files

| File alias | Bytes | SHA256 | Status |
|---|---:|---|---|
| dense_sdpa_forward_step3.json | 70,839 | 225669ff5c82271dc9c19ea09d1e2374232b4d8be6b7985f82c651759d71d863 | ACTUAL_FILE_HASHED |
| masked_dense_gqa_forward_step3.json | 14,070,998 | a979f16c6bb8cb011ac293f41558b644f405ededa53af29d15f8f6766f6417ad | ACTUAL_FILE_HASHED |
| gathered_sparse_gqa_forward_step3.json | 33,083,354 | 14982a7ca9112568798a2b4334e58ee13d1cf99c5a009f345b0d2bcd3b2d7485 | ACTUAL_FILE_HASHED |
| minimal_self_time_tables.txt | retained | f63050286c19c95fd9c28eab517335baf6bc992e51c3d1b3ad1f03e7320b4eb9 | ACTUAL_FILE_HASHED |

## Attribution rule

`SESSION_VERBATIM + GIT_DIFF` is used only where a contemporaneous user message, tool patch or command can be tied to the code transition. Explicit edit authorization proves permission for that edit scope; it does not make Codex-written hunks learner-authored. Unlabelled lines outside a recoverable event remain `UNKNOWN`.
