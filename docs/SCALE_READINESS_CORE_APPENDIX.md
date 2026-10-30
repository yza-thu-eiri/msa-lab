# Scale Readiness core appendix

This remains part of the core route even though Phase 5 is optional.

## Design questions

- How is sequence/context partitioned across ranks?
- Which rank owns Q, K/V blocks, Index scores and selected metadata?
- How are remote selected blocks requested?
- Which state is replicated, partitioned or rank0-only?
- How are LM/KL gradients synchronized?
- How are routing metrics aggregated?
- What must checkpoint/resume save per rank?
- What failures cause collective mismatch or stale routing state?
- What benchmark proves scaling rather than only more total throughput?

## Minimum artifact at Gate 4

A design note covering:

- context-parallel data flow;
- local-first vs remote selection path;
- communication volume model;
- metadata ownership;
- checkpoint/failure matrix;
- H100/SM100 validation plan;
- explicit unvalidated assumptions.

No real multi-node run is required without hardware.
