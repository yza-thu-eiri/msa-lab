# P2-C05 Findings

## Confirmed code facts

1. `CausalMSAAttention` 已共享 Main Q/K/V/O 参数，但当前 Main execution 只有
   `gathered_sparse_gqa`；mode switch 应放在 Q/K/V projection 之后。
2. `DenseSDPABackend` 已接受相同 `[B,T,H,D]` Q/K/V，并能提供 causal output 与可选 LSE；
   C05 可直接复用，不需要第二套 dense attention 数学。
3. C04 routing KL 已消费 token-level bool support，因此 FULL 只需提供完整 causal support，
   不需要重写 teacher/student/KL。
4. `TrainerState.global_step` 已进入 checkpoint；checkpoint 也已保存 optimizer、scheduler、
   scaler、全局 RNG 和 data generator state。derived mode 不需要新增持久字段。
5. `assert_resume_compatible` 已区分 trajectory-semantic fields 与 operational fields；
   `warmup_steps` 应加入前者。
6. `engine.train()` 当前构造 dense `TinyCausalLM`。C05 不应为了证明 one-layer switch/resume
   把整套模型改成 MSA；最小 evidence 可以使用同一 `CausalMSAAttention` 的短训练 harness。

## State ownership invariant

```text
state.global_step = completed optimizer steps
mode = "full" if global_step < warmup_steps else "sparse"
```

`TrainerState.phase`、attention local counter、checkpoint 中额外 mode 字段都不是 authority。

## C05-A policy placement

`TrainerState` 只保存事实；现有 `engine.py` 仍训练 dense `TinyCausalLM`，不是 C05 的
one-layer MSA caller。因此 C05-A 的纯 mode policy 暂放在独立的
`src/msa_lab/training/mode.py`，不创建持状态的 Orchestrator 类。真正的训练调用方在
C05-C 出现时消费它；`state.py` 和 `engine.py` 此步不改。

## C05-B final control/data-flow decision

### Logits interface

`DenseSDPABackend` 和 `gathered_sparse_gqa` 都只返回 `AttentionOutput(output, lse, aux)`；
C05 不扩大它们去返回 logits。C04 `routing_kl_gqa` 已经从：

```text
Main q/k + Index q_idx/k_idx + token_support
```

gather 相同 support 上的 K，并局部重算 Main/Index logits、teacher/student probability 与
KL。因此 Main output 与 routing supervision 是共享 projected tensors 的两个 consumer，
不是 logits 的 producer/consumer 链。重复 QK/softmax 是透明 Reference 的已知性能债。

### Input-combination truth table

| mode | fixed block IDs | KL | diagnostics | Index Q/K | selection | Main | KL support |
|---|---|---:|---:|---:|---:|---|---|
| FULL | absent | no | no | no | no | dense causal | none |
| FULL | absent | yes | no | yes | no | dense causal | full causal |
| FULL | absent | no/yes | yes | yes | dynamic, diagnostic only | dense causal | full causal if KL |
| FULL | present | any | any | invalid combination | invalid combination | reject | n/a |
| SPARSE | absent | any | any | yes | dynamic | gathered sparse | selected if KL |
| SPARSE | present | no | any | no | fixed replay | gathered sparse | none |
| SPARSE | present | yes | any | yes | fixed replay | gathered sparse | selected |

`main_mode` public values统一为小写 `"full"` / `"sparse"`；未知值必须拒绝，不能落入
隐式 SPARSE fallback。

### Variable ownership and lifetime

```text
always:
  q/k/v, main_result, attn_out, aux

optional Index consumer:
  q_idx/k_idx

selection only:
  midx, block_ids, valid_count

KL only:
  token_support, token_capacity, routing_kl
```

两种 mode 都必须在产生 `main_result` 后回到 shared tail：

```text
main_result.output -> flatten -> shared o_proj
routing_kl (if any) -> aux regardless of return_aux
main_lse (if diagnostics) -> aux
block metadata (if it was actually produced) -> aux
```

### FULL support

FULL KL support 是 `[B,Nquery,Hkv,Nkey]` bool Tensor：

```text
token_support[b,q,hkv,k] = (k <= q)
token_capacity = N
```

Dense Main 通过 `DenseSDPABackend(..., causal=True)` 获得同一 causal 语义，但 backend 内部
mask 不暴露；KL support 是同一 invariant 面向另一个 consumer 的显式 Tensor。

## C05-B implemented boundary

- `main_mode` 只接受小写 `"full"` / `"sparse"`；未知值拒绝。
- FULL 与 `fixed_block_ids` 拒绝组合，避免 silent ignore sparse control metadata。
- FULL normal KL 只计算 Index projections，不运行 BlockMax/Top-k。
- FULL `return_aux=True` 会额外运行 dynamic selection，输出 routing diagnostics；这些
  metadata 不控制 dense Main。
- FULL/SPARSE 各自产生 `main_result`，随后共享 flatten、`o_proj` 与 aux assembly。
- routing KL 在 mode-specific support 后汇合到同一个 C04 Reference，gradient ownership
  保持不变。

## C05-C integration boundary

当前 production `engine.py` 仍服务 dense `TinyCausalLM`，因此 C05-C 使用 test-local
one-layer training harness，不新增临时 production trainer，也不提前把 mode 贯穿整个
Tiny model stack。

每轮顺序固定为：

```text
读取 state.global_step
-> main_mode_for_step(global_step, warmup_steps)
-> 同一个 attention(..., main_mode=mode)
-> Main loss + routing KL
-> backward / optimizer.step
-> state.global_step += 1
```

forward pre-hook 直接记录 attention 实际收到的 runtime argument，而不是重复观察 policy
返回值。测试同时保存 module、named Parameter 与 optimizer parameter reference 的 identity，
证明切换只改变 execution path，没有替换 module 或参数对象。

synthetic loss 同时包含 Main output 项与 routing KL：前者训练 Main Q/K/V/O，后者为经过
离散 selection 的 Index Q/K 提供直接 supervision。该短 trajectory 只验证 wiring，不把
loss 下降或 router quality 当作 C05 证据。

## C05-D exact-resume state model

一个 safe-point checkpoint 必须表示同一个逻辑时间切面：

```text
model / optimizer / scheduler state after s completed updates
TrainerState.global_step = s
RNG state prepared for the next stochastic training operation
data-generator cursor prepared for the next batch
resume-compatible config including warmup_steps
```

runtime mode 不是 persistent state；恢复后由：

```text
restored global_step + compatible warmup_steps -> main_mode_for_step
```

唯一重建。运行时对象必须先构造，再加载 state dict，最后恢复 RNG/data cursor；否则模型
随机初始化会消费 checkpoint RNG，使下一次 stochastic operation 与 uninterrupted run 错位。

C05-D 只证明在训练 step safe point 正常保存/加载时 exact resume。任意指令位置的事务恢复、
checkpoint 临时文件 + atomic rename、断电恢复和 distributed multi-rank consistency 不属于
本章证据。

当前 `index_dim/block_size/top_k` 仍是 one-layer attention 构造参数，不在正式 ModelConfig；
因此本章证明相同 one-layer 构造合同下的 exact resume。等 C06 出现真实 MSA model consumer
时，再决定这些字段如何进入完整模型配置与 resume compatibility。

## 2026-11-20 — CUDA FP16 completed-step 合同待修

**静态源码确认的潜伏 Bug，实际使用 CUDA FP16 前必须处理；尚无本次 overflow 实测，也不推翻原 P2 正常 safe-point 证据。** 原不变量仍为 `global_step = completed optimizer steps`（见上文）；不能因实现缺陷静默改成 attempt 计数。固定源码基准 [30a03c7 engine](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/src/msa_lab/training/engine.py#L354-L411)：FP16 GradScaler 可在 finite loss、non-finite gradient 时跳过 optimizer 更新；现 scheduler.step、global_step++、tokens_seen 无条件执行。例：warmup=100，已完成99次，第100次尝试跳步，代码反而转 SPARSE。原 scheduler 是常数 LambdaLR，历史 LR 损坏未证。

- **状态与事件合同**：优先维持成功更新语义，明确 attempts/processed tokens/data cursor 与更新、scheduler、mode 的关系；fixed-pool 索引（L287–292）、target/while（L239–249）、eval/log/checkpoint（L481–488、535–565）均消费 global_step。只门控 ++ 会导致失败尝试重复触发周期事件（包括 step0），或重复数据组。成功更新周期事件只随真实推进触发，attempt/failure 另标。L321–332 的 forward 前置 routing diagnostics 会额外走 [Main/Index 重算](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/src/msa_lab/model/msa_attention.py#L225-L243)；重试的 pre-update 指标应匹配真实成功 attempt 的 batch/状态，必要重算如实计成本，不缓存失败批次冒充成功指标。若改变为 post-update 诊断须区分时间切面。连续 skip 应有有界失败退出/attempt budget，允许正常 scale recovery，不伪报达到目标、不覆盖最后安全 checkpoint。
- **持久化与兼容**：[checkpoint.py](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/src/msa_lab/training/checkpoint.py) 的完整 load 与 weights-only initialize 均硬校验 schema=2；[state.py](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/src/msa_lab/training/state.py) 直接用 dict 构造 TrainerState。[config.py](https://github.com/yza-thu-eiri/msa-lab/blob/30a03c751590f88d86da14ac001e875ecd20dbfd/src/msa_lab/config.py#L224-L260) 区分 trajectory-semantic 与 operational 字段。分开结构能读、状态语义正确、exact-resume 轨迹兼容三层；新/旧 schema、默认字段或 extras 不自动保证后两层。明确无 AMP skip 的 legacy 可按原更新推进迁移；无法证明 skip-free 的旧 FP16 checkpoint，其成功步数不能凭默认值补造，应拒绝无证 exact resume 或按明确合同仅初始化权重；有足够独立证据才做精确迁移。weights-only 继续保持新 optimizer/step/RNG，不混作 resume。若宣称评估轨迹也 exact，当前独立 eval_generator（engine L194–195/512）未见于保存 payload，需限定或恢复其状态。
- **未来实际消费者 P3-C06 或首次启用 CUDA FP16**：优先修复原合同，若选择其他时钟 policy 必须明确修订合同与兼容策略。实际最小验证为正常更新→有限 loss 非有限 grad 的 skip→recovery（含 warmup 边界、step0/周期边界及失败后成功的诊断），比对参数/optimizer/scaler/scheduler、mode、实际数据和计数、日志/eval/ckpt 与中断恢复；验证旧/新读取入口、拒绝不兼容状态与有界失败退出。不要以 scaler.step 返回 None 判 skip。具体实现、阈值和测试在真正消费时 learner 设计；若只用 BF16/FP32，不阻塞无关主线，不宣称 FP16 已支持。
