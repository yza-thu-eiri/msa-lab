# Official source snapshot

## MiniMax paper

- Paper: MiniMax Sparse Attention, arXiv:2606.13392v2
- Core algorithm: Index Branch per GQA group, shared Index K, block max, Top-k, local block, exact
  selected-token Main attention, selected-support KL, detach and warmup.
- Kernel design: exp-free Top-k, KV-outer sparse attention, reverse index, query concatenation,
  pre-scheduled chunking, partial O/LSE combine and sparse-KL backward load balancing.

## Official public repository

- Repository: `MiniMax-AI/MSA`
- Snapshot commit used for seed design:
  `e2ebe7656649f619af0ad1d457b534283034655e`
- Public repository role:
  - SM100 dense/sparse attention kernels;
  - csrc JIT and CuTe-DSL stacks;
  - API, tests and benchmarks;
  - sparse Top-k and production metadata paths.
- Hardware boundary:
  - NVIDIA SM100;
  - CUDA toolkit with nvcc;
  - Linux x86_64.

## What the seed borrows

- plan for stable backend boundaries;
- explicit input validation;
- `-1` padded sparse block indices as one production representation;
- strict ascending valid indices in the official API;
- independent Top-k and sparse-output verification;
- layered smoke/integration/regression testing.

## What the seed does not borrow

- SM100 code;
- paged KV layouts;
- quantized formats;
- CuTe/CUTLASS descriptors;
- official plan workspace internals;
- production kernel scheduling.
