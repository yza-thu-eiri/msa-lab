# Gate P2 Review and P3 Handoff

> Review date: 2026-10-29. Verdict: **PASS**. Phase 2 learned-routing / training-semantics is
> complete within its declared tiny-model and transparent-Reference boundary. P3 is prepared but
> not automatically activated by this document.

## What Phase 2 established

```text
Index score
-> causal BlockMax
-> canonical fixed-budget block_ids
-> effective support
-> FULL / SPARSE Main execution
-> Routing-KL and gradient ownership
-> switch / exact resume
-> single-layer functional consequences
-> minimal two-layer propagation and adaptation
```

The chain is supported by hand-checkable Reference semantics, 77 passing regression tests, real-text
training, paired FULL/SPARSE replay, support-policy counterfactuals, single-layer switch trajectories,
and a 7-checkpoint × 4-batch two-layer population audit.

## Gate verdict by claim level

| Claim | Verdict |
|---|---|
| Router/selection/Main semantics are connected and auditable | established |
| Routing loss updates only its intended parameters | established |
| Mode, optimizer and training state survive exact resume/intervention | established |
| Imperfect Routing-KL necessarily means task failure | rejected by evidence |
| Single-layer sparse switch has a blocking training pathology | rejected within the +100-step, single-seed boundary |
| Two-layer upstream perturbation causes broad downstream support cascades | rejected on the frozen held-out population |
| Staged switching is required for two-layer stability | rejected for the current model; synchronous is the default |
| These conclusions generalize to deep/long-context/large models | not established; explicit revisit |
| Sparse execution is already fast on GPU | not established; owned by P3 |

## Frozen semantic assets for P3

- Correctness Oracle: `src/msa_lab/contracts/support.py`,
  `src/msa_lab/reference/masked_dense.py`, `gathered_sparse.py`,
  `gathered_sparse_backward.py`.
- Routing semantics: `reference/index_blockmax.py`, `selection.py`, `routing_kl.py`,
  `routing_diagnostics.py`.
- C06 model-level cases: token effects/cohorts, BF16 low-margin flips, mass-Oracle,
  recency morphology and forced/unforced support policy under `runs/c06_c_historical_paired_audit/`.
- C07 model-level cases: common dual-FF anchor, mode intervention checkpoints, switch trajectories,
  schedule cost summary and population interaction summary under `runs/c07_prepared/` and
  `runs/c07_population_interaction/`.

Key local artifact hashes:

| Artifact | SHA256 |
|---|---|
| `checkpoint_step_20000_dual_ff.pt` | `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8` |
| `population_interaction_summary.json` | `50db4dccd9c7a39e49c0d60f3719a46ac60072b10237366772d4843bf556fdae` |
| `schedule_analysis.json` | `f79ba82945be7221103d411ad07d0e873142aea506fca286a7a99d8b9d6b9ddd` |
| C06 `token_effects_summary.json` | `2ed3e42b80a294212d49d788df6f680718664c98fbc7e640ec0cd2545d2489bc` |

## P3 entry contract

P3-C01 starts from the execution question, not from retraining the Router or repeating FlashAttention
mathematics:

```text
transparent semantic Oracle
-> measure current Reference work and hardware behavior
-> learn SM/warp/memory/launch/profiler boundaries
-> only then design tiled Index/Main execution
```

Fixed-support parity comes before dynamic routing performance. Continuous O/LSE/NLL differences and
low-margin top-1/support flips must be reported separately. Python Reference wall time and logical
pair counts remain different evidence types.

## Deferred but owned

- Four-layer propagation, fair warmup/no-warmup, and train/held-out aligned recovery curves belong to
  model revisit R after P3-C06 cost measurement, or in P5-C03 after P5-C02 if backward remains too expensive (old P4-C02; 2026-11-18 route mapping).
- Width/depth scaling, didx/top-k sweeps, full FP32 training/logits, long-context language ability,
  additional seeds and CPT are research openings, not silent P3 prerequisites.
- Mature sparse metadata/backward, runtime, inference state and distributed behavior remain future responsibilities (new P5, P6, P4 and P7 respectively; see [curriculum](../../../../learning/AI_INFRA_CURRICULUM.md)).

## Learner retrospective — 2026-11-20 historical evidence index

以下为历史技术记录和可定位个人行为，不新增 Gate、补造对话或重判当前保持。P2 章内技术合同本身不等同于 learner 无提示掌握：

- C04 [findings](../C04/findings.md)：逐行 Gather 到 Tensor、empty/all-empty reduction 与 teacher / attention 输入双 detach（固定原文 L117、169–170、184）；C05 [findings](../C05/findings.md)：completed-step、数据 cursor、构造后恢复 RNG 与 mode 重建（原 L137–164）。保留为 C06/P5 的真实技术消费者；记录不足以证明两章全实现均由 learner 独立完成。
- C06 [findings](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase2/C06/findings.md#L437-L444)：learner 建立 mass loss → attention output → norm → centered logits → target-token NTP 的因果读取顺序，区分 residual dilution 与 cancellation；[L518–526](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase2/C06/findings.md#L518-L526) 记录 mass-Oracle 是 coverage 上界而非 NTP 上界及主动收口；[L678–685](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase2/C06/findings.md#L678-L685) 记录选择共同20k anchor、每5 step 追踪 support identity 而非原 endpoint 直接 +900。实际 [progress](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase2/C06/progress.md) L118–119、153–158、230–232 另记录 learner 实现 tokenizer/sampler 与 contiguous split、实际 hand-case 及运行至5000 step。这些是实际行为，不能据此推断整套系统无辅助实现。
- C07 [findings](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/courses/phase2/C07/findings.md) L53–66/89–108/142–163：learner 纠正双层均 dual-path MSA（同权重四种执行态），要求 time-to-final-SS-convergence 计入中间阶段成本，拒绝未经证据确定稳定阈值；hindsight checkpoint 只是粗估，非全局最优 oracle。模型回访 R 复用原反事实逻辑与公平预算，不重做全部历史实验。

仅把上述明确个人行为作为后续独立迁移的锚点；没有完整逐轮原文或跨周独立复测的部分保持 UNKNOWN。

## Reproducibility boundary (historical snapshot, 2026-10-29)

Phase 2 source, tests, configs, scripts and documentation are preserved in local closure commit
`2371cda` (`feat: close phase 2 routing training loop`). It has not been pushed. Local runs/checkpoints
have not been verified as remotely backed up. PDF exports were intentionally excluded because they have
not yet been rerendered with the final Gate review. The remaining handoff risk is therefore remote source
and experiment-artifact preservation, not an unidentified dirty source snapshot.

**2026-11-20 dated update（R4 定点核查）**：正式 P2 closure source/config/tests/scripts/docs 的 `2371cda` / `2f4f205` 已于 2026-10-30 核实推送（见 [历史状态](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/course_context/CURRENT_STATE.md#L131-L132)）。固定正式 ref `30a03c751590f88d86da14ac001e875ecd20dbfd` 可读 [C06 paired metrics](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/c06_c_historical_paired_audit/historical_paired_metrics.json)、[C07 preparation manifest](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/c07_prepared/preparation_manifest.json)、[population summary](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/c07_prepared/population_interaction_summary.json)，7-checkpoint × 4 batch JSON 在固定 tree 中有路径记录；不是全量 raw/权重备份证明。上述 checkpoint 权重 bytes 在该审计范围未见/未读，原 SHA 记录保留，不能判定永久丢失；77 tests 是当时 Gate 报告，未在本次复跑或复验 stdout。PDF 历史排除原因不变。

历史 0.1× decay run 并非安全停止：最后周期 checkpoint step 290000、日志到291740、无 final checkpoint、退出原因未确认。恢复时参见 [Router training diagnostic playbook](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L354-L360) 与原 [非安全停止注记](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1090-L1099)，不能把日志末步当成已保存 anchor。此事实不属于当前进程状态。
