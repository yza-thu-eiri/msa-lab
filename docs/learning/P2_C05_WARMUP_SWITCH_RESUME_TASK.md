# P2-C05 — Warmup / Sparse Switch / Exact Resume

> 状态：已在 `learn/phase2` 完成并冻结。只有真实 regression，或下游消费者证明冻结接口
> 不足时，才最小范围 reopen。

## Chapter question

本章只回答：

> 当初始 router support 不可靠时，训练如何先使用 FULL Main 和完整 causal-support
> routing supervision，再由训练侧在确定 step 切到既有 SPARSE path；checkpoint 恢复后如何
> 保证不会重新 warmup，且 trajectory 与 uninterrupted run 精确一致？

C01-C04 semantics 保持冻结。learner 编写核心逻辑；Codex 可以维护 task/test scaffold、运行
最窄测试并定位第一个 correctness blocker。

## Confirmed minimal architecture

```text
TrainerState.global_step + TrainConfig.warmup_steps
-> training-side pure mode decision
-> explicit FULL/SPARSE runtime argument
-> same CausalMSAAttention / same Main Q,K,V,O parameters
-> switch only the Main execution path after Q/K/V projection
```

Step 语义固定为：`global_step` 表示**已经完成的 optimizer step 数**；当前 forward 在
`global_step < warmup_steps` 时使用 FULL，否则使用 SPARSE。因此 `warmup_steps=0` 表示从
第一个 forward 起就是 SPARSE。

`mode` 不作为第二份 checkpoint state 保存，也不由 `TrainerState.phase` 或 attention 内部
counter 决定；resume 后从已恢复的 `global_step` 与 resume-compatible `warmup_steps` 唯一重建。

现有基础设施已经保存 model、optimizer、scheduler、scaler、`TrainerState`、全局 RNG 和 data
generator state。C05 不改变 checkpoint schema。

## C05-A — Mode authority

### Files

```text
src/msa_lab/training/mode.py             # pure policy；不持有 state
src/msa_lab/config.py
tests/<C05 mode/config focused test>
```

### Interface

最小 pure boundary：

```text
input:  global_step: int, warmup_steps: int
output: "full" | "sparse"
```

`warmup_steps` 加入 `TrainConfig`，并加入 `assert_resume_compatible` 的语义字段；`steps`、
`run_dir`、日志/存档 cadence 仍是可在 resume 时改变的 operational fields。
最小 config invariant 只有 `warmup_steps >= 0`。

### Test target

- `global_step = warmup_steps - 1` 是 FULL；`global_step = warmup_steps` 是 SPARSE；
- `warmup_steps=0` 从 step 0 开始 SPARSE；
- 负 `warmup_steps` 被 config validation 拒绝；
- checkpoint config 中 `warmup_steps` 不同必须拒绝 exact resume；
- 本步不修改 attention，也不实现 switch loop。

## C05-B — FULL Main + full-support routing KL

### Files

```text
src/msa_lab/model/msa_attention.py
src/msa_lab/backends/dense_sdpa.py        # 复用，非默认重写目标
tests/<C05 attention-mode focused test>
```

### Interface

`CausalMSAAttention.forward` 接收训练侧已经决定的显式 Main mode。输入仍是同一 `x_attn`；
输出仍是 `(attn_out, aux)`。两种 mode 共享一次 Main Q/K/V projection 和同一个 `o_proj`：

```text
FULL:
  q/k/v -> dense causal Main
  q_idx/k_idx -> routing KL on full causal token support

SPARSE:
  保持 C01-C04 的 Index -> BlockMax -> Top-k -> gathered sparse Main
```

FULL normal training 不依赖 BlockMax/Top-k。只有现有 diagnostic signal 明确请求 routing
metadata 时才允许计算 selection；`fixed_block_ids` 继续只服务 SPARSE replay/control。

最终 control/data flow 固定为：

```text
shared Main Q/K/V projections
-> decide whether Index Q/K is needed
-> optional dynamic selection metadata
-> mode-specific Main
-> mode-specific token support when KL is requested
-> shared routing_kl_gqa call
-> shared O projection / aux assembly
```

`return_aux=True` 是 FULL 下请求 routing metadata 的现有 diagnostic signal；此时可以运行
Index -> BlockMax -> Top-k，但 selection 不控制 FULL Main。`fixed_block_ids` 与 FULL 组合非法，
不能静默忽略。

Main backend 不新增 logits 输出。C04 `routing_kl_gqa` 继续从 projected Main Q/K、Index Q/K
和最终 token support 局部重算 teacher/student logits。这保留透明 correctness 接口，但会有
重复 QK/softmax 计算；性能复用延后到 mature execution path。

### Test target

- FULL Main output/LSE 与 `DenseSDPABackend(causal=True)` parity；
- FULL routing KL 使用完整 causal support，并保持 C04 gradient ownership；
- FULL normal training 不调用 BlockMax/Top-k；
- 既有 SPARSE routing tests 原样通过。

## C05-C — Boundary switch trajectory

### Files

```text
tests/<C05 trajectory focused test>
src/msa_lab/training/mode.py              # 只消费 C05-A authority
src/msa_lab/model/msa_attention.py        # 只消费显式 mode
```

### Interface

最小 one-layer training harness 在每个 forward 前读取当前 `state.global_step`，调用 C05-A
mode decision，再把 mode 传入同一个 attention instance。optimizer step 完成后才递增
`global_step`。

### Test target

- 对 `warmup_steps=W`，观察到的 mode sequence 精确为 `W` 个 FULL，随后全为 SPARSE；
- 切换前后 module identity 和 Main parameter identity 不变；
- sparse 边界后的行为与直接调用冻结 C01-C04 path 一致；
- 本步只建立短 trajectory，不做 C06 的真实学习效果实验。

## C05-D — Exact resume across the switch

### Files

```text
src/msa_lab/training/checkpoint.py         # 预计复用，无 schema 重设计
tests/test_cuda_resume.py                  # 保留既有 dense regression
tests/<C05 exact-resume focused test>
```

### Interface

checkpoint 继续保存并恢复既有 payload。恢复后：

```text
restored TrainerState.global_step + current compatible warmup_steps
-> next mode
```

不持久化 derived mode，不在 load 后重置 step，不用 `phase` 猜 mode。

### Test target

- uninterrupted 与 split save/resume 覆盖 FULL 内保存、切换点保存和 SPARSE 内保存；
- next-mode sequence、model、optimizer、scheduler/scaler（若使用）、trainer state、RNG 和
  data-generator state exact match；
- resume 不会意外重新 warmup；
- 既有 CUDA exact-resume 与全仓 regression 继续通过。

## Explicit non-goals

- 不把 `TinyCausalLM` 全部改成 MSA；
- 不修改 C01-C04 的 sparse/routing-KL 数学；
- 不为 mode 建 Enum hierarchy、state-machine class 或第二份 persistent state；
- 不做 C06 tiny routing training、diagnostic catalog 或 multi-layer promotion；
- 不进入 Triton/CUDA、packed metadata、custom autograd 或 production scheduling。

## Exit evidence boundary

C05 evidence 只证明：mode boundary、同参数 FULL/SPARSE execution、full-support supervision 和
checkpoint/resume trajectory 的语义正确。它不证明 router 已学会有效 support，也不证明
production kernel 性能；这两项分别属于 C06 和后续性能阶段。
