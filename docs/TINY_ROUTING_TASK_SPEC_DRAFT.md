# Tiny routing task specification draft

> **HISTORICAL DRAFT（2026-11-20 标记）**：这是 Phase 2 启动前的 synthetic retrieval 设想，不是当前任务、默认训练配方或动态课程 authority。早期“单一 remote anchor”只保留为按需诊断候选；实际 P2 训练合同、正负证据和未证边界以 [P2 Gate Handoff](course_context/courses/phase2/GATE_P2/HANDOFF.md) 与 [Router 调查笔记](learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md) 为准。下列 scale/checklist 未因后续课程完成而自动视为已实施。

The task is prepared before Phase 2 but implemented only after the learning surface is declared.

## Purpose

Separate four questions:

1. can the language model learn;
2. can the Index Branch locate a remote block;
3. does warmup prevent bad-router cold start;
4. do routing metrics reflect the known oracle?

## Sequence structure

A sample contains:

```text
[local pattern prefix]
[distractor blocks]
[key token, value token] in one remote block
[more distractors]
[query token near the end]
[target = stored value]
```

A second local next-token component prevents the model from becoming a pure retrieval classifier.

## Draft constraints

- vocabulary divided into control/key/value/filler token ranges;
- exactly one matching key in the first version;
- distractors use nonmatching keys;
- remote block index is stored as an oracle label;
- train/validation generated from disjoint RNG streams;
- no duplicate key until the basic task is stable.

## Metrics

- language-model loss;
- retrieval-target accuracy;
- global dense-oracle block recall;
- learned non-local recall;
- final selection recall;
- selected teacher mass;
- local-block inclusion;
- Index/Main entropy.

## Baselines

- full dense attention;
- fixed sliding/local sparse pattern with matched budget;
- random selection;
- MSA with warmup;
- MSA without warmup as a controlled failure case.

## Parameters to finalize after Phase 1

- sequence length;
- block size;
- k;
- warmup steps;
- model width;
- diagnostic frequency.

The structure is fixed; scale remains patchable.
