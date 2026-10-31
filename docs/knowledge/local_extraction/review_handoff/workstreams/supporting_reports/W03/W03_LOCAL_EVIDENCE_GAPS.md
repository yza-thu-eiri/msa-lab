# W03 Remaining Evidence Gaps

## Resolved by Stage F

- Six C04/C05 compressed sessions are now readable.
- Historical pytest commands, success outputs and one intermediate failure are recoverable with ordinals.
- The C04 A–E/F and C05 learner/Codex implementation boundaries are materially clearer.
- Exact-resume `3`-case evidence and final `40`-test suite output are no longer document-only claims.

## Still open

1. Some quiet `-q` outputs contain dots rather than the textual phrase `N passed`; counts are inferred from the observed dots/test selection plus exit code where structured output is present.
2. A combined commit still prevents assigning every unlabelled line solely from Git; session patch calls improve but do not make attribution perfect.
3. The old v1.5 packet and its original discussion remain absent.
4. Recovered tests prove historical execution at those locators, not present-day behavior of the current branch.
5. No tests were rerun during Stage F.
