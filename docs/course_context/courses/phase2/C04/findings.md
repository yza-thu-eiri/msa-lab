# P2-C04 Findings

## Confirmed code facts

### 1. C03 attention path

`CausalMSAAttention.forward` currently computes:

```text
x_attn
├-> Main q/k/v
└-> x_attn.detach()
    -> q_idx/k_idx
    -> causal_index_blockmax
    -> Midx
    -> select_topk_blocks
    -> block_ids / valid_count

block_ids + Main q/k/v
-> gathered_sparse_gqa
-> O/LSE
-> o_proj
```

### 2. Fixed support currently bypasses Index computation

When `fixed_block_ids` is supplied, current C03 code directly uses fixed metadata and does not compute `q_idx/k_idx`.

C04 gradient probes likely need to separate:

```text
who produces support
!=
who is scored/trained on that support
```

Therefore fixed support should not automatically imply “no Index student computation” once routing supervision is introduced.

### 3. C01 already computes token-level Index scores internally

`causal_index_blockmax` contains:

```text
token_score [B,N,Hkv,N]
-> causal token score
-> BlockMax
-> Midx [B,N,Hkv,Nb]
```

but its public output is only `Midx`.

C04 student needs token-level logits on the effective support. Do not reopen C01 merely because the needed tensor exists internally; first decide whether recomputation or a new C04-local boundary is cleaner.

### 4. Phase-1 Main already computes selected logits/probabilities internally

`gathered_sparse_gqa` computes per `[b,query,hkv]`:

```text
support row
-> selected_indices
-> q_row [G,D]
-> k_selected [M,D]
-> score_selected [G,M]
-> prob_selected [G,M]
-> O/LSE
```

but public output exposes O/LSE, not selected logits/probabilities.

Teacher construction therefore faces the same design choice: expose frozen internals vs minimal transparent recompute outside the frozen Oracle.

### 5. Effective support adapter already exists

`block_ids_to_group_mask` provides the existing canonical conversion:

```text
block_ids [B,N,Hkv,Ksel]
-> exact causal token support [B,N,Hkv,N]
```

C04 should reuse this semantic contract rather than invent another interpretation of selected blocks.

## Theory constraints already settled

```text
student:
  Index token logits on same effective support -> softmax -> P_idx

teacher:
  Main per-Q-head selected logits
  -> softmax per Q head
  -> mean probabilities over G heads in each Hkv group
  -> detach

loss:
  KL(P_teacher || P_idx)
  -> one row loss per (B, query, Hkv)
  -> mean over valid rows
```

Local student-logit gradient:

```text
P_idx - P_teacher
```

Gradient ownership:

```text
routing KL -> Index q/k projections      yes
routing KL -> Main teacher               no
routing KL -> shared x_attn producer     no
```

## Open design questions

1. C04 core helper should consume `block_ids` or already-materialized token support?
2. Main teacher logits should be minimally recomputed from q/k + support, or should any attention-local state cross the module boundary?
3. Index token logits should be recomputed in a C04 helper or produced once and retained from the routing path?
4. What is the minimal optional training-state/aux surface needed from `CausalMSAAttention`?
5. How should fixed support preserve Index student scoring for gradient probes?
6. How should selected-support and full-support share one loss definition without implementing C05 state machinery?

## Known non-goals

- no Phase-1 sparse Reference optimization;
- no adaptive lambda research;
- no joint-backbone routing research;
- no C05 warmup/resume state machine;
- no production kernel/scheduler work.
