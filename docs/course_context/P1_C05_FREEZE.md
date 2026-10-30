# P1-C05 Freeze Record

## Status

Phase 1 is complete and frozen on `learn/phase1`. P1-C05 records GPU facts,
forward benchmark behavior, and Profiler evidence for the frozen C01-C04
References; it does not introduce or claim a production sparse kernel.

No Phase 2 chapter, contract, or branch policy is active.

## Frozen correctness sources

The C01-C04 blob identities remain unchanged from `P1_C04_FREEZE.md`:

| Chapter | File | Frozen blob SHA |
|---|---|---|
| P1-C01 | `src/msa_lab/contracts/support.py` | `f9fb3cc150d6d2787c23a28eaed8058f6cd67f4d` |
| P1-C02 | `src/msa_lab/reference/masked_dense.py` | `9e78366bae2317b1b4db5f7e444f8d08573684e1` |
| P1-C03 | `src/msa_lab/reference/gathered_sparse.py` | `a254b9dee599d931627c27ac29a86733d3ecfab3` |
| P1-C04 | `src/msa_lab/reference/gathered_sparse_backward.py` | `c482d4e01736ed2a5af0e9750e66184e70de2347` |

Do not refactor, vectorize, fuse, or optimize these transparent References for
benchmark results. A retrospective correction requires explicit learner
authorization and fresh affected-chapter regression evidence.

## Frozen C05 surfaces

| Role | File | Frozen blob SHA |
|---|---|---|
| Learner benchmark harness | `benchmarks/reference/benchmark_forward.py` | `a149eacf24004242397cbc2c84fec0b4748d6cfe` |
| Concise evidence | `evidence/p1_c05_gpu_facts.md` | `52e1774233d651f3cc9927836656c7df67e519e8` |
| Minimal raw Profiler tables | `evidence/profiler_tables/minimal_self_time_tables.txt` | `254b1a1a24d9e2358a26d580ead6f5adf0f0d1c7` |
| Local trace boundary | `evidence/profiler_traces/README.md` | `ad80e16aaf984a644c129de87948329b771c9eed` |
| Coaching top-down design gate | `docs/learning/COACHING_PROTOCOL.md` | `c5dc1088cc374bc3a58b17acad460dc61895db25` |

Chrome trace JSON files are intentionally ignored because they are large and
contain run-variant timing. They can be regenerated through the frozen harness.

## C05 gate evidence

Fresh learner-local evidence on 2026-08-30 established:

1. the complete C05 harness exited successfully;
2. smoke fixtures and three forward callables ran on CUDA;
3. masked-dense and gathered output/LSE comparisons passed;
4. Ksel `1..4` produced exact support ledgers and CUDA Event samples;
5. the representative Ksel=2 Profiler sessions exported Dense, masked, and
   gathered tables and local Chrome traces;
6. 50 Phase 1 acceptance cases passed;
7. 13 Phase 1 debugger cases passed;
8. benchmark `py_compile`, source/benchmark `compileall`, and 14 stable tests
   passed;
9. all four frozen correctness blob hashes matched the C04 freeze record.

## Established interpretation

- Sparse support reduces QK/PV main FLOPs according to effective row support
  `M`; it does not automatically increase arithmetic intensity.
- GQA only provides an IO advantage when an implementation actually reuses
  shared K/V data; the current Dense baseline materializes expanded heads.
- Masked-dense remains a full `N x N` Oracle even after applying sparse support.
- The gathered Reference reduces selected-token mathematics but pays for Python
  row loops, dynamic output shapes, indirect indexing, synchronization, tiny
  kernels, and small writes.
- CUDA Event latency, Profiler Self CPU/CUDA time, and Perfetto annotation spans
  answer different questions and must not be substituted for one another.

## Conclusion boundary

The evidence describes complete frozen transparent callables on an RTX A4000
tiny FP32 case. It cannot establish production sparse-attention speed, large-N
or low-precision behavior, ideal GQA KV reuse, packed scheduling performance,
or Triton/CUDA kernel quality.

## Next transition

Phase 2 work requires a new top-level learning contract and explicit branch
policy. Until that transition is authorized, keep Phase 1 frozen and do not
begin padded/vectorized surrogates, packed/CSR schedulers, custom autograd,
Triton/CUDA kernels, online softmax, or production integration.
