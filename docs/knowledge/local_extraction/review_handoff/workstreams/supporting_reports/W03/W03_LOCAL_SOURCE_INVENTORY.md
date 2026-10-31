# W03 Local Source Inventory — Stage F recovery

Scope: P2-C04/C05, 2026-09-13 through 2026-09-20.

## Primary Git objects

| Commit | Surface | Direct fact |
|---|---|---|
| 74c2dc0 | routing_kl.py, msa_attention.py, C04 tests/planning | C04 standalone KL + integration |
| e26f62e | mode.py, msa_attention.py, C05 tests/planning | warmup switch + exact resume |

## Recovered sessions

All six previously compressed in-window Codex sessions were decoded and JSON-validated in memory: five 2026-09-14 C04 continuations and one 2026-09-16 C05 session. No plaintext copy was persisted.

The sessions contain direct user messages, patch calls, pytest commands and tool outputs. This upgrades the session coverage from “content unreadable” to `SESSION_VERBATIM/SESSION_TOOL_OUTPUT`.

## Recovered historical command evidence

### C04 — session 2026-09-14T22:49

- ordinals 1551/1554: `tests/test_routing_kl.py`, four dots, exit-success tool result.
- 1560/1563: full repository suite, 18 dots, exit-success.
- 1679/1682: routing integration + KL + C03 debug, eight dots.
- 1688/1691: full repository suite, 20 dots.
- 1706/1709: routing integration 3 dots, full suite 21 dots.
- 1729/1732 and final 1910/1913 + 1918/1921: focused 9 dots and full suite 23 dots, exit code 0 in the final structured tool result.

### C05 — session 2026-09-16T12:43

- 389/392: warmup-mode + model/training focused run, 16 dots, exit code 0.
- 754/757: full repository suite, 36 dots, exit code 0.
- 1003/1006: focused C05/C04 run, 23 dots, exit code 0.
- 1019/1022: full suite after boundary work, exit code 0.
- 1150/1152: exact-resume split cases, 3 dots.
- 1183/1186: combined/full run first failed with an actual traceback; this failure is retained, not erased.
- 1192/1196: isolated focused recovery, 9 dots, exit code 0.
- 1200/1203, 1361/1364 and 1464/1467: full suite, 40 dots, exit code 0; final locator also records commit `e26f62e`.

These are historical session tool outputs, not tests rerun during extraction.

## Final code contracts

- C04 teacher is `mean_G(softmax(main logits on the same support)).detach()`; student uses Index logits on that support; KL sums token contributions then averages nonempty rows.
- `x_attn.detach()` prevents routing loss from updating the shared producer while Index projection weights remain trainable.
- C05 derives mode from `global_step < warmup_steps`; checkpoint payload does not store a second mode state.
- Exact-resume splits 1/2/3 cover FULL-inside, boundary and SPARSE-inside.

The old v1.5 packet remains absent from the authorized local roots/reachable paths.
