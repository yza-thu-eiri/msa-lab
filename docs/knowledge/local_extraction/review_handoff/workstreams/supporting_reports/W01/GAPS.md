# W01 Remaining Gaps after session recovery

## Resolved

- All eight contemporaneous P1 compressed sessions are readable through in-memory `libzstd` decode.
- C01/C02/C03 learner-first implementation sequences and the C05 profiler learning sequence now have direct user/tool locators.
- Several prompted-correction and explicit Codex-authorization boundaries are recoverable.

## Still open

1. Not every unlabelled code hunk can be mapped to a specific user or Codex keystroke.
2. C02's later broad restore proves the file transition, but the precise permission overrun must be evaluated per hunk because earlier session messages did authorize narrower Codex edits.
3. The C04 2026-08-27 commit pair is not fully mirrored by a single continuous readable patch conversation; Git remains the strongest source for the exact no-LSE→LSE delta.
4. Not every historical acceptance/debugger command retains complete stdout, although several real commands/tool outputs are now present.
5. Contemporaneous success does not establish delayed retention or unaided performance at a later date.

No source, test or raw session was modified. No plaintext session export was created.
