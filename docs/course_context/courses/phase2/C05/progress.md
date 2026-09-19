# P2-C05 Progress

## 2026-09-19 — Chapter closed and frozen

- learner 已能解释 mode authority、FULL/SPARSE shared-parameter boundary、mode-specific KL
  support、safe-point checkpoint、RNG restore ordering 与 persistent/derived state 区别。
- A/B/C/D task 与 evidence 全部完成；task card 和 chapter-local planning workspace 冻结。
- `CURRENT_STATE.md` 已回到无 active chapter，并将 P2-C06 标为 prepared、未激活。
- 未切分支，也未开始 C06 model promotion 或真实 routing training；C05 package 在本次
  closure 后作为一个整体提交。

## 2026-09-19 — C05-D exact resume verified

### Completed

- 新增 one-layer MSA exact-resume harness，真实复用现有 `save_checkpoint/load_checkpoint`，
  没有修改 checkpoint schema 或 production `engine.py`。
- 参数化 FULL 内、`global_step == warmup_steps` 切换点、SPARSE 内三个 safe-point split。
- uninterrupted 与 split/reload 比较实际 mode sequence，以及 model、AdamW optimizer、
  scheduler、TrainerState、Python/Torch RNG 和 data-generator state 的 exact equality。
- 输入同时消费独立 data generator 与 global Torch RNG，loss scale 消费 Python RNG，避免
  未被训练轨迹使用的状态产生假阳性。

### Observed evidence

```text
C05-D exact-resume splits:                              3 passed
C05-C + C05-D:                                         9 passed
skipped RNG restore controlled fault:                  detected
reset data-generator cursor controlled fault:          detected
full repository suite in a fresh process:             40 passed
git diff --check:                                      passed
```

一次把 focused suite 与 full suite 串联执行时，第二个 Python 进程在 PyTorch optimizer 首次
导入 `torch._dynamo` 期间触发 Python 3.12 `unknown opcode 170`，导致所有构造 optimizer 的
新旧测试共同失败。随后全新进程中的最小 optimizer probe、C05-C/D 重跑和独立全仓重跑均
通过，异常不可复现，因此记录为环境瞬态而非语义回归。

### Evidence boundary

这些证据证明相同 one-layer MSA 构造合同下，恢复不会重新 warmup，FULL/switch/SPARSE
三类 split 的下一 mode、数值训练轨迹和已保存系统状态与 uninterrupted run 精确一致。
它不证明 checkpoint 文件写入的 crash atomicity、完整 MSA model config compatibility、
真实 router 学习质量或 production kernel 性能。

### Next action

完成 C05 closure review；未明确激活前不进入 C06。

## 2026-09-19 — C05-C switch trajectory verified

### Completed

- 在现有 C05 attention integration 测试中加入 test-local 四步训练循环；未修改 production
  `engine.py`，也未引入新的 trainer abstraction。
- 每个 forward 前由恢复兼容的 `state.global_step + warmup_steps` 计算 mode，optimizer step
  完成后才递增 `global_step`。
- 通过 forward pre-hook 观察 attention 实际收到的 mode，并验证切换前后 attention、所有
  named Parameters 及 optimizer parameter references 的 identity 不变。
- synthetic loss 同时连接 Main output 和 routing KL，但不将 loss trend 当作训练效果证据。

### Observed evidence

```text
tests/test_msa_warmup_integration.py:                         6 passed
C05 A/B/C + C04 routing focused regression:                 23 passed
full repository suite:                                      passed
git diff --check:                                           passed
```

这些证据证明 `warmup_steps=2` 时实际 execution trajectory 为
`full, full, sparse, sparse`，并且切换发生在同一个 attention 和同一套参数上。它不证明
checkpoint 恢复后的 trajectory、真实 router 学习质量或 production engine 集成。

### Next action

进入 C05-D 设计：先梳理现有 checkpoint payload 与 exact-resume harness，再决定最小的
one-layer save/resume evidence。

## 2026-09-19 — C05-B implemented and verified

### Completed

- 经 learner 明确授权，由 Codex 完成 `CausalMSAAttention` 的 FULL/SPARSE control-flow
  重构，同时保留同一套 Main Q/K/V/O 与 Index Q/K 参数。
- 接入 stateless `DenseSDPABackend` 作为 FULL causal Main；SPARSE 继续使用冻结的
  `gathered_sparse_gqa`。
- 按 consumer 计算 Index projections 和 selection；FULL normal KL 不运行 BlockMax/Top-k，
  FULL diagnostics 可观察 selection metadata。
- FULL 构造 `[B,N,Hkv,N]` causal support，`token_capacity=N`；两种 mode 共用 C04
  `routing_kl_gqa`，不扩大 Main logits 接口。
- shared tail 统一处理 output flatten、`o_proj`、routing loss、LSE 和可选 routing metadata。
- 新增 focused FULL parity、KL/gradient ownership、no-selection 与非法组合 tests。

### Observed evidence

```text
focused C05-B + C04 routing + C05-A: 22 passed
full repository suite:               36 passed
git diff --check:                    passed before tests
```

这些证据证明 one-layer FULL Main、full causal-support KL、既有 SPARSE 行为与 gradient
ownership；尚未证明 step-driven switch trajectory 或 checkpoint exact resume。

### Next action

进入 C05-C：用最小 one-layer training harness 证明 mode sequence、step increment ordering
和切换前后 parameter identity。

## 2026-09-19 — C05-B design reset and full dependency audit

### Completed

- 暂停在 partial implementation 上继续打补丁，重新审计 MSA attention、dense backend、
  sparse Main、routing KL 与 C03/C04 evidence。
- 明确 Main backend 不返回 logits；C05 延续 C04 的 projected Q/K + support 局部重算，
  不 reopen backend/Reference logits 接口。
- 建立 mode × fixed support × KL × diagnostics truth table，以及 optional Tensor lifetime。
- 将 C05-B 拆成 B1 control/shared tail、B2 Index/selection、B3 support/KL、B4 evidence。

### Current implementation observation

learner partial branch已接入 `DenseSDPABackend`，但当前还未形成可运行 FULL path：policy
返回小写 mode，而分支检查大写；`attn_out`/`aux` shared tail 仍位于 SPARSE 分支；FULL KL
support 尚未建立。这些是设计重排未完成的自然中间状态，不作为测试失败处理。

### Evidence boundary

本轮只完成只读 dependency audit 与文档设计收敛，没有修改 learner-owned attention 核心，
也没有运行 incomplete C05-B tests。

### Next action

只推进 B1：让 FULL/SPARSE 各自产生 `main_result`，并共享 flatten、`o_proj` 与最小 aux
尾部；暂不接 FULL KL，也不优化 Index/selection eligibility。

## 2026-09-18 — C05-A mode authority verified

### Completed

- learner 实现纯 `main_mode_for_step(global_step, warmup_steps)`；review 确认严格 `<`
  切换边界与 `"full"` / `"sparse"` 返回语义正确，未改其核心函数。
- `TrainConfig` 新增默认值 `warmup_steps=0`；负值由 config validation 拒绝；
  resume compatibility 把它视为训练轨迹字段，而 `steps` 仍可变化。
- 新增 focused mode/config tests，覆盖边界、零 warmup、非法负值、resume mismatch 与
  operational step count。

### Observed evidence

```text
.venv/bin/python -m pytest -q tests/test_warmup_mode.py tests/test_model_and_training.py
16 passed
```

这证明 C05-A policy/config 合同和既有 model/training smoke tests 在当前改动下通过；
尚未证明 FULL Main、switch trajectory 或跨切换点 exact resume。

### Next action

进入 C05-B 的 data-flow/interface 设计，再由 learner 实现 FULL Main 核心路径。

## 2026-09-16 — Chapter activated and scaffolded

### Completed

- 核对当前分支为 `learn/phase2`，C04 已完成并冻结。
- 读取现有 MSA attention、dense backend、trainer state、checkpoint、engine、CUDA resume
  regression 和 C04 routing tests。
- 确认 C05 不需要 checkpoint schema 重设计，也不需要把整个 `TinyCausalLM` 改成 MSA。
- 建立 C05 task card 与独立 chapter-local planning workspace。
- 将实现拆成 C05-A/B/C/D 四个小步骤；当前只激活 C05-A。

### Observed evidence boundary

本阶段只有 source/design inspection 和文档 scaffold；尚未修改 Python 核心逻辑，也未运行
新的 C05 runtime tests。因此当前不能声称 mode switch、FULL path 或 exact resume 已通过。

现有基线重新运行：

```text
.venv/bin/python -m pytest -q \
  tests/test_routing_kl.py \
  tests/test_msa_routing_integration.py \
  tests/test_cuda_resume.py

10 passed
```

这只证明 C04 routing 与既有 CUDA exact-resume regression 在 C05 开始时仍为绿色，不证明
C05 新语义。

### Next action

learner 完成 C05-A：最小 mode authority 与 `warmup_steps` resume compatibility；随后运行该步
focused tests，再决定是否进入 C05-B。
