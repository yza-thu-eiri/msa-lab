# Phase 1 reference learning surface

Starter v1 exposes three learner-owned interfaces:

- masked-dense GQA semantic Oracle;
- gathered sparse GQA Reference;
- manual fixed-selection backward Reference.

Their function bodies intentionally raise `NotImplementedError`. The learner implements them in P1-C02 through P1-C04 while preserving the public mathematical contracts and acceptance tests.
