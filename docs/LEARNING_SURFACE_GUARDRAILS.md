# Learning-surface guardrails

The seed may implement ordinary infrastructure that the learner has already completed elsewhere:

- dense training loop;
- metrics;
- checkpoint/resume;
- synthetic data;
- backend registry;
- dense GQA baseline.

The seed must not implement before the corresponding lesson:

| Learning surface | First phase |
|---|---|
| block/support semantics | Phase 1 |
| masked-dense MSA Oracle | Phase 1 |
| gathered sparse Main | Phase 1 |
| MSA LSE/gradient properties | Phase 1 |
| Index Branch/Top-k/local rule | Phase 2 |
| KL/detach/warmup | Phase 2 |
| routing task/metrics implementation | Phase 2 |
| Index BlockMax Triton | Phase 3 |
| group-fused Q-outer Triton | Phase 3 |
| Hybrid Autograd for MSA | Phase 3 |
| reverse CSR/worklist/slots/combine | Phase 4 |
| manual fixed-support MSA backward | Phase 4 |

Before each local package, the web lesson must state exactly which files and contracts belong to the
learner.
