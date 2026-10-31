# W08 Local Session Coverage — Stage F final

## Denominator

- Total indexed session sources: 61.
- Originally readable JSONL project matches: 8.
- Compressed `.jsonl.zst`: 53.
- Stage-F decode result: 53/53 decoded; 51 clean JSONL and two with one NUL-only padding line each.
- Valid decoded JSON records: 35,808/35,810 physical lines; the two excluded lines contain only NUL bytes.
- Decoded project matches: 44; decoded non-project sessions: 9.
- Final project-readable session count: 52 = 8 original + 44 recovered.
- Plaintext session files persisted: 0.

## Historical-window coverage

| Window | Recovered coverage | Result |
|---|---|---|
| P1 through 2026-09-05 | 8/8 in-window sessions readable | direct C01–C05 user/tool events now available; see W01 |
| P2 C01–C03 | 9/06 and 9/08 project sessions readable | direct W02 dialogue/tool events available |
| P2 C04/C05 | 6/6 in-window sessions readable | direct attribution and pytest outputs available; see W03 |
| C06/C07 through 10/20 | multiple recovered plus later readable sessions | dialogue coverage materially broader, but numeric claims still use W04–W06 raw artifacts |
| C06/C07/Gate 10/22–10/29 | existing readable long session | previous four event chains retained |
| Phase-3 transition/S08 | transition readable; no matching S08 technical session located | S08 remains Git/docs evidence |

## Bias and limitations

- Project matching uses repository cwd/markers and can include sessions that quote broad course documents; chapter hints are routing aids, not evidence by themselves.
- Only actual user messages/tool calls were used for learner/action attribution. Assistant summaries and compacted context were not promoted to learner statements.
- The two NUL-only lines are recorded as source anomalies; source files were not changed.
- `SESSION_VERBATIM` means the underlying message was read. Reports still paraphrase it and retain only session timestamp + ordinal locators.
- Coverage is limited to the 61 authorized sources; absence elsewhere is not permanent nonexistence.
