# Findings & Decisions

## C03 深度复盘与 C04 准备 — 2026-09-13

- 当前 learner `CausalMSAAttention` 已完整表达 C03 算法编排，但仍是独立 one-layer
  Reference；它没有通过 `ModelConfig` 字段、backend factory 或 `TransformerBlock`
  进入 active TinyLM，这属于未来 promotion/integration surface，不否定 C03 forward gate。
- seed 所谓“高级结构”的核心不是改变 attention 数学，而是稳定边界：`cfg` 集中验证与
  外部可见状态、factory 选择 callable backend、统一 `AttentionOutput`、layer-prefixed
  aux，以及 Block/TinyLM 对 attention 实现细节的不知情。
- learner 与 seed 在 Main projections、head reshape、Main result flatten、`o_proj` 和
  layer-prefixed `main_lse` 上同构；新增真实逻辑是 detached Index projections、C01/C02、
  fixed control 与 routing metadata。
- 当前最重要的结构差异是：seed backend 只拥有纯 Q/K/V execution contract；完整 MSA
  还需要 `x_attn -> Index -> Selection` orchestration。production 设计必须明确区分
  model-owned routing orchestration 与 kernel/backend-owned execution，而不是把所有逻辑
  粗暴塞入现有 dense backend。
- 路径审计纠正：当前 seed 没有独立 `model/attention.py` 或 `model/block.py`；相关 symbol
  均在 `src/msa_lab/model/tiny_lm.py`。这是文件组织选择，不是算法边界。
- C03 的学习闭环应按“设计问题 -> ownership -> 两分支 -> 公共 metadata 边界 -> Main
  execution -> O/LSE -> evidence”回顾，而不是按代码行罗列 API；这样能解释为什么
  fixed control、real-to-fixed replay 和 all-visible dense Oracle 分别存在。
- C04 的最小入口只需建立一个缺口：离散 `block_ids` 不提供可导的 Index 学习信号，
  因而需要 `Main teacher -> detached probability target -> Index student -> routing KL`。
  当前准备文档不得提前展开完整公式、reduction、lambda 或 gradient assertions。
- production shadow 的仓库边界已经存在：P3 才处理 Index BlockMax、group-reuse Main 与
  Hybrid Autograd；P4 才处理 reverse metadata、worklists、slot/combine 与 fused sparse
  backward。C03 收尾只画分层地图，不把这些未来机制伪装成当前实现。
- 2026-09-13 只读核对官方 `MiniMax-AI/MSA`：当前 `main` 为
  `80434d7f67877c6570ca19cac444b84bc9855dac`，已不同于 seed snapshot
  `e2ebe765...`；收尾文档应区分“seed 采用的固定快照”和“当前公开接口”。
- 当前官方公开包仍是 SM100 production inference kernel package：csrc JIT 提供 dense
  FMHA 与 sparse Top-k，CuTe-DSL 提供 sparse forward、paged/quantized paths；公开示例为
  proxy max-score -> `sparse_topk_select` -> `kv_block_indexes` -> sparse attention。
- 当前 CuTe-DSL 推荐执行面已经从 q2k Top-k IDs 进一步转换为 K-outer reverse metadata：
  `q2k_indices [Hkv,total_q,topK] -> build_k2q_csr(return_schedule=True) ->
  k2q_row_ptr/k2q_q_indices/schedule -> sparse_atten_func`。schedule 是 builder-owned opaque
  runtime object，包含 work count、query split 与 split counts。
- production 与 learner Reference 的主要差别不是 attention 公式，而是 layout、反向索引、
  预调度、融合、低精度/分页支持和设备驻留 metadata；transparent `block_ids
  [B,N,Hkv,k]` 仍是正确的 Q-outer语义表示与 Oracle 输入。
- 当前官方 sparse forward 的公开支持较窄且硬件特化：SM100、`D=128`、FP16/BF16，
  特定 `qhead_per_kv/topK/blk_kv=128` 组合；本地 A4000/SM86 不能把该实现作为可运行 gate。
- 收尾教材统一落在 `docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md`；后续恢复 C03 结论
  或启动 C04 时优先读该文档，不再依赖长对话或重新扫描全部 source。


## P2-C03 activation — 2026-09-13

- learner 明确选择“边写边推导”；C03 不再等待一次性完整设计确认。
- 交互约定：learner 单独说“继续”默认表示上一小步已经写完，下一响应应先读取并
  review 当前文件，再给下一步；只有消息本身提出问题时才先解释问题。
- 第一版采用独立 `CausalMSAAttention(nn.Module)`，保持 dense baseline 与
  TransformerBlock/TinyLM 外部合同不变；当前只建空 class，不提前固化内部 API。
- 完整 MSA 不能被当前 Q/K/V-only backend contract 简单表达：Index projections 需要
  `x_attn` 且属于 model Parameter，因此 orchestration 位于 attention module 层。
- learner 已确认 Index head ownership：`Qidx` 按 `Hkv` 产生 group-specific routers，
  `Kidx` 保留 singleton Index head 并广播给所有 routers；该规则已写入 Phase 2 notes。
- P2-C03 已完成：两个分支只在 selection producer 上不同，并在 `block_ids` 边界汇合；
  real-to-fixed replay 的 output/LSE/valid_count exact equal。
- all-visible 检查只需要分别保护两个公开结果：`attn_out` 与 `main_lse`；不把 `midx`
  与 dense Main score 比较，因为两者属于不同投影、不同语义。
- `N=8, block_size=2, top_k=2` 的真实选择显示不同 Hkv router 可选择不同远程 block，
  同时各自保留 current-local；这证明集成不是 all-visible 退化 smoke。
- 测试采用混合所有权：learner 拥有核心 runtime，Codex 可在 learner 理解并确认语义后
  固化 hand/debug regression；不要求 learner 为所有参数化与上游回归机械重写测试。
- C03 证据关闭单层 forward，但不证明 KL gradient ownership、训练收敛或 GPU 性能；
  这些边界继续留给 C04+ 与 P3。


## Dense Core 源码对照课程 — 2026-09-12

- learner 明确指出此前讲解缺少稳定顺序，并要求先建立全链路，再逐行比较 seed 与
  candidate；课程固定为外到内、一次一个完整 class。
- 第 1 课完成：learner 已确认 TinyLM 两版的 embedding、block stack、final norm、
  tied head、loss 数学相同，并识别最大结构差异是 `ModelConfig` 封装及 `self.cfg`
  对外合同。
- 第 2–6 课完成：两版 `TransformerBlock` 的 pre-norm residual 数学相同；learner 已沿
  `cfg.attention_backend -> factory -> backend instance -> __call__` 走通 attention
  外壳、执行器、FFN 和完整返回链。
- 当前必要的外层约束只有：`TinyCausalLM(config.model)`、`LMOutput.loss/logits`、
  `model.cfg.max_seq_len` 与 `state_dict` module path；trainer/checkpoint 内部不属于
  Foundation 当前课程。
- 同一小配置下 seed/candidate 参数总数均为 `8992`；核心参数语义一致，已发现的
  state key 差异集中在 seed `ffn.net.0/net.2` 与 candidate
  `ffn.up_proj/down_proj`。
- `ModelConfig.attention_backend` 是实际选择字符串；`build_attention_backend(name)`
  的 `name` 是 factory 局部参数；`DenseSDPABackend.name` 当前没有调用者。三者必须
  分开讲解。
- backend 仍有两项正式 promotion 前必须正视的真实差异：seed LSE 以 float32 重算，
  candidate 跟随输入 dtype；两者对 causal rectangular Q/K 的合同也不完全一致。
- Foundation dense 学习已收口：candidate 保留为透明学习实现，active seed 不替换；
  P2-C03 已成为 prepared next chapter，resume 和 kernel 继续 deferred。
- 定点重开地图已锁定：C03 只回看 attention/backend 边界，C05 回看 cfg/module
  path/state_dict，P3 回看 SDPA/显式中间量/GPU execution；其余 dense 基础默认 closed。


## Foundation Interlude / 代码所有权决策 — 2026-09-09

> 本节记录当时决定；其中“F1–F3 后直接 promotion / C03 等待 promotion gate”已被
> 2026-09-12 的范围澄清取代。当前以本文件首节、`CURRENT_STATE.md` 和更新后的代码
> 所有权合同为准。

- Git 审计确认：`src/msa_lab/model/`、`backends/`、`training/`、基础 config/data/utils
  的非平凡实现主要来自 2026-07-25 dense seed；P1 References 与 P2-C01/C02 则是
  learner-owned 核心。
- learner 选择：最终 active learner path 的所有非平凡 runtime 由自己重建；dense
  seed 保留为 `seed-v1.0`/历史只读 Oracle；C03 前先完成 Foundation Interlude；每个
  核心机制由 learner 写最小 hand evidence，Codex 可维持重复性回归脚手架。
- Foundation Interlude 不新建长期 parallel model。F1/F2/F3 通过后直接 promotion
  到 active source；临时 external worktree/golden fixture 仅用于 differential evidence。
- 课程状态已同步为 `foundation_interlude_active_pre_c03`；C03 仍无 source、tests 或
  scaffold，等待 dense core gates 和 learner 明确确认。
- F0 首次源码追踪确认：`TinyCausalLM.forward` 通过 token/position embedding 先构造
  residual stream `x [B,T,d_model]`；每个 TransformerBlock 在边界上保持该布局，只有
  `CausalGQAAttention` 内部才投影并拆出 `Hq/Hkv,D`。`LMOutput` 把 logits/loss 与
  非主路径 aux 分开返回。


## P2-C03 顶层设计启动发现 — 2026-09-08

- 本轮重新核对 `CURRENT_STATE.md`、`CONTEXT_ROUTING.md` 与 learner profile：实际
  分支/章节边界和已有 C03 只读调查记录一致；C03 仍未激活，当前只进入共同设计。
- C03 的权威 chapter question 不是重新证明 attention 数学，而是验证三个已正确
  子系统在单层中的连接；因此顶层设计应优先解决 repository integration/ownership，
  不能把集成困难误诊为算法困难。
- 权威 progression 明确要求先建立 module/interface map，再做 fixed legal selection
  control，最后替换为真实 C01+C02；复杂度账本只是算法核算，不是性能证据。
- 实际分支为 `learn/phase2`，与课程声明一致；工作区起始无未提交改动。
- 当前权威状态为 P2-C02 complete、无 active/prepared chapter，等待 P2-C03
  design/activation。
- C01 已冻结为 `q_idx/k_idx -> Midx` 的评分合同；C02 已冻结为
  `Midx -> block_ids/valid_count` 的 selection 合同。
- C03 的上层职责是 one-layer integration：先以 fixed selection 作为 control，再接入
  C01+C02 的真实选择，最终显式关闭 forward half。
- 当前设计必须持续区分 `selection -> support -> execution`，并先建立
  model/block/attention/backend 的 integration map。
- 按 learner profile，本章先共同推导输入到输出的 semantic intermediates；未确认前
  不提供预制多层 scaffold。
- Top-down gate 还要求在函数实现前明确：保留输出与临时诊断状态、当前正确性/测量
  边界，以及 tensor/parameter ownership。
- Phase 2 的 intended forward 图表明 C03 同时连接 model-owned Main Q/K/V、
  stopgrad 后的 Index Q/K、C02 canonical metadata 与 Phase 1 Main 的 `O/LSE`。
- C03 当前只关闭单层 forward；KL、detach 的可观测梯度证明与训练切换分别属于
  C04/C05，production scheduling/kernel 明确延后。
- C03 的 narrow evidence 顺序应从 fixed legal selection control 开始，再替换成真实
  C01+C02 路径，并验证 `O/LSE`、C04 所需最小状态与 upstream regression。
- 算法复杂度账本只记 `Index ~ Hkv*didx*N^2` 与
  `Main ~ 4*Hq*D*N*k*Bk`；metadata/Top-k/KL/Python 开销明确不在本章性能证据内。
- learner 已明确表示开始 C03 学习，因此允许进入 C03 只读架构调查；这不等于授权
  修改 learner-owned source。
- 仓库当前没有 C03 专项 task card、source、debug 或 acceptance；这与“先共同设计，
  再建立 scaffold”的状态一致。
- 可见集成面集中在 `model/tiny_lm.py`、`backends/base.py`、
  `backends/dense_sdpa.py`、`backends/registry.py` 与 `config.py`；`integration/README.md`
  明确要求未来 MSA 复用现有 model/training 路径，不能建立平行 model。
- `src/msa_lab/reference/AGENTS.md` 要求 transparent Reference 避免防御性校验泛滥，
  只保留会防止数学语义静默改变的 trust-boundary checks。
- 当前真实 model 路径是 `TinyCausalLM.blocks -> TransformerBlock.ln1 ->
  CausalGQAAttention -> backend -> o_proj -> residual`；attention module 目前同时拥有
  Main Q/K/V/O projections 与 backend 实例。
- `CausalGQAAttention.forward` 的输入 `x` 正是 pre-attention LayerNorm 后的
  `x_attn [B,T,d_model]`；这是 Main 与 Index 分支自然分叉的位置。
- 现有 backend contract 只接受 `q/k/v + causal/return_lse/return_aux`，没有 sparse
  metadata 参数；因此 C03 的关键设计选择之一是 metadata/Index 位于 attention module
  还是新的 backend contract 中，以及如何保持 dense 路径兼容。
- `AttentionOutput` 已提供 `output/lse/aux` 三类出口；模型会给 aux 添加 layer 前缀，
  这是 C04 最小诊断状态的现成传递通道。
- `DenseSDPABackend` 物理 `repeat_interleave` KV，适合作为现有 dense control，但不是
  C03 sparse Main 的数学复用方式；C03 不应为集成便利而改 frozen Phase 1 Main。
- `ModelConfig` 当前只有 `attention_backend`，尚无 `didx/Bk/k` 或 routing mode；本章
  需要判断哪些是单层 forward 的真正配置，避免提前引入 C05 training-control state。
- 冻结 Main 的精确调用为
  `gathered_sparse_gqa(q,k,v,block_ids,block_size=...) -> AttentionOutput(output,lse)`；
  它内部负责 `block_ids -> effective causal token support -> per-row gather -> GQA
  attention`，因此 C03 不应在集成层重复展开 support 或 attention 数学。
- C01/C02 的直接组合合同已经闭合：
  `q_idx/k_idx -> midx -> (block_ids, valid_count)`；Main 实际只消费
  `block_ids` 和 `block_size`，`valid_count` 更像 retained state/diagnostic invariant，
  不应被误当作 Main 的第二份执行真相。
- C01 的 `Kidx` 具有 singleton head 轴 `[B,N,1,didx]`，所有 Hkv group 共享；
  C03 创建 Index projections 时必须保留这个 ownership/shape 决定。
- frozen Main 已返回每个 query head 的 `lse [B,N,Hq]`，而不是 group-level LSE；
  它适合通过现有 aux 通道保留给 C04，但不参与 `o_proj`。
- `block_ids_to_group_mask` 是 canonical metadata 到 effective causal token support 的
  唯一冻结语义边界；它会校验非空 row、合法 ID、无重复与 tail padding。C03 集成层
  不应另造第二套 support 解释。
- 现有稳定模型测试已经把 `layer_0.main_lse` 作为公开 aux 行为；C03 应保持这一
  dense 路径兼容性，并为 sparse 路径沿用一致的 layer-prefixed state 出口。
- 当前 residual/FFN/LM loss 路径不需要因 C03 改变；本章的最小集成范围可以收敛在
  `CausalGQAAttention` 及一个符合现有 `AttentionOutput` 的 MSA execution adapter。
- 重新核对现有代码后，`CausalGQAAttention` 已经是唯一同时看见 pre-attention
  `x_attn`、Main projections、backend 和 layer-scoped aux 的位置；这使它成为 Index
  分叉与状态汇合的自然 orchestration boundary，但不自动意味着所有计算都应塞进
  这个类，执行职责仍需与 learner 共同决定。
- 当前 `AttentionBackend` 是纯 `q/k/v` 执行接口，`DenseSDPABackend` 不知道 routing；
  若强行把 Index/Selection 塞进它，会让 backend 同时承担参数拥有者与执行器，改变
  抽象含义。更自然的候选是 attention module 编排、专门 sparse adapter 执行 Main。
- `TinyCausalLM`/`TransformerBlock` 的 residual、FFN、logits/loss 数据流可以原样保留；
  现有 `aux` 的 layer prefix 机制可承载 C03 retained state，而无需建立平行 model。


## Current repository synchronization — 2026-08-30

### Requirements

- Preserve `learn/phase1` at frozen commit `26ecbf1`.
- Track the three root planning files rather than excluding them.
- Track the detailed Phase 1 learner retrospective.
- Vendor only local skills actually used by this project and still available from a trustworthy source.
- Commit and push the bundle on `learn/phase2` without activating P2-C01.

### Findings

- Local and remote `learn/phase1` were identical before the transition.
- `origin/learn/phase2` descends directly from the Phase 1 freeze and changes only course/context documents; frozen Phase 1 code and evidence are unchanged.
- The checked-out branch is now `learn/phase2`, matching the updated `CURRENT_STATE.md`.
- Historical session evidence shows direct use of `planning-with-files`, `academic-researcher`, and a GitHub plugin skill.
- `planning-with-files` and `academic-researcher` remain locally available and contain no credentials or machine-specific paths.
- The historical GitHub skill came from a versioned plugin cache that is no longer installed. It cannot be faithfully vendored from current local state and should remain an external plugin dependency rather than be reconstructed from logs.
- Current Codex documentation specifies `$REPO_ROOT/.agents/skills` for repository-scoped skills.
- The current environment is uv-managed: uv 0.11.23, Python 3.12.13, PyTorch 2.11.0+cu128, CUDA runtime 12.8, pytest 9.1.1, and NumPy 2.5.1.
- A direct-only dependency lock drifted from the observed environment, so current transitive versions are constrained in `pyproject.toml` and resolved in `uv.lock`.
- After locking, `uv sync --extra dev --locked --dry-run` proposed only correcting stale editable project metadata from 0.1.0 to 0.2.0; the actual sync completed that correction.
- The final locked dry-run proposed no changes; Python/package/GPU identity matched the documented reference environment.
- Frozen Phase 1 source, benchmark/evidence surfaces, and `CURRENT_STATE.md` are byte-for-byte unchanged relative to `origin/learn/phase2`.
- Both vendored skill packages passed dependency-free structural validation; planning shell scripts passed syntax checks and an isolated initialization smoke test.
- Repository compileall exited successfully and the stable suite passed all 14 tests without rerunning benchmark or Profiler workloads.
- Artifact commit `4f9a81a` was published to `origin/learn/phase2`; fully merged local branches `learn/p1-c01-c02` and `learn/p1-c03-c04` were removed while their remote archives were left intact.
- A fresh clone from `origin/learn/phase2` recovered the declared branch/state, both repository skills, all three planning files, and the lockfile; `uv sync --extra dev --locked --dry-run` resolved the expected Python 3.12.13 / 36-package environment including `torch==2.11.0+cu128`.

### Decisions

| Decision | Rationale |
|---|---|
| Commit durable planning files | They preserve cross-session intent, findings, and evidence rather than serving as disposable scratch files |
| Vendor skills under `.agents/skills/` | This is the current repo-scoped auto-discovery location documented by Codex |
| Vendor two portable local skills | Their complete current sources are available and their workflows were used in this project |
| Do not recreate the missing GitHub plugin skill | Its tool dependency and exact cached source are unavailable; an invented copy would not be reproducible |
| Commit on `learn/phase2`, not `learn/phase1` | Phase 1 stays frozen; these artifacts support Phase 2 continuation |
| Track `.python-version`, `pyproject.toml`, and `uv.lock` | A new device can reconstruct the software graph without copying `.venv` |
| Document hardware/evidence limits | Equal software does not make GPU-specific C05 timings portable across devices |

---

## Requirements

- Apply the C04 naming convention consistently across C01–C04 source.
- Use Chinese learning comments.
- Use `*_grouped` for global grouped views, `*_row` for one
  `[b, query, hkv]` row, `*_selected` for tensors carrying the ragged M axis,
  and `grad_*` for intermediate gradients.
- Add `# region` / `# endregion` according to current lesson checkpoints.
- Preserve all mathematical behavior and learner-written gradient formulas.

## Research Findings

- Active branch and declared branch both equal `learn/phase1`.
- C01–C03 are completed upstream evidence; C04 is active.
- Current C04 has started C04-B with `grad_prob_selected` and
  `grad_v_selected`, while later gradient storage/checkpoints remain incomplete.
- C04 runtime after the naming/region refactor reaches the intentional
  `NotImplementedError` in both focused debugger cases; no earlier NameError or
  shape error was introduced.
- Final evidence: C01–C03 acceptance passed 43 tests; stable baseline passed 14
  tests; compileall exited successfully; every source has matched region pairs.
- Official checkpoint boundaries:
  - C01-A metadata contract; C01-B block-to-token support; C01-C causal support
    and empty rows.
  - C02-A contract/GQA view; C02-B score tensor; C02-C mask alignment;
    C02-D probability/LSE/value aggregation; C02-E model-layout restoration.
  - C03-A contract/support/grouped Q; C03-B indices/gather; C03-C selected
    attention; C03-D writeback; C03-E equivalence/properties.
  - C04-A contract/replay; C04-B output backward; C04-C softmax/LSE backward;
    C04-D scaled-score backward; C04-E gather backward; C04-F validation.

## Technical Decisions

| Decision | Rationale |
|---|---|
| Read task cards before choosing regions | Region titles must reflect actual course checkpoints, not inferred code blocks |
| Rename one source file at a time | Makes semantic-preserving review and validation tractable |
| Keep public function/return names stable | They are part of the course contract |
| C01 `rows/row` becomes `metadata_rows/metadata_row` | Bare `row` is reserved for semantic `[b,query,hkv]` rows |
| C01 `mask` becomes `support` | Aligns the producer name with C02–C04 consumers |
| C02 grouped rename map | `q_for_scores_grouped`, `k_for_scores_grouped`, `score_grouped`, `support_for_scores_grouped`, `score_masked_grouped`, `prob_grouped`, `lse_grouped`, `v_for_output_grouped`, `output_grouped` |
| C03 row rename map | `output_grouped/lse_grouped`, `q_row`, `output_row`, `lse_row`; selected tensors retain `_selected` |
| C04 region layout | A1 validation; A2 global setup; A2 row replay; B output backward; later regions added when code exists |

## Resources

- `docs/learning/PHASE1_CODE_TASKS.md`
- C01–C04 task cards under `docs/learning/`
- `src/msa_lab/contracts/support.py`
- `src/msa_lab/reference/masked_dense.py`
- `src/msa_lab/reference/gathered_sparse.py`
- `src/msa_lab/reference/gathered_sparse_backward.py`

---

## P2-C01 activation-readiness findings — 2026-09-06

### Confirmed state

- Actual branch: `learn/phase2`, tracking `origin/learn/phase2`; it matches `CURRENT_STATE.md`.
- Starting worktree was clean. Only these durable planning records changed during this review.
- Phase 1 authoritative freeze: commit `26ecbf12796eb47ab65e81d8a723a72484fb367a` plus `docs/course_context/P1_C05_FREEZE.md`; no separate Gate tag.
- P2-C01 is prepared but not active in repository metadata, and `src/msa_lab/reference/index_blockmax.py` does not yet exist by design.

### Routed-contract findings

- Existing branch policy is already one cumulative branch per phase; no new chapter branch is needed.
- Frozen correctness Oracles are `support.py`, `masked_dense.py`, `gathered_sparse.py`, and `gathered_sparse_backward.py`; frozen C05 evidence includes the benchmark harness, GPU facts, profiler tables, and trace boundary.
- The prepared first C01 public interface isolates `causal_index_blockmax(q_idx, k_idx, *, block_size) -> Midx`.
- The prompt's suggested projection-first C01-A conflicts with the prepared task-card boundary: `X -> detach -> Qidx/Kidx` remains theory/final-interface context, while model-owned projection integration defaults to C03. A tiny projection wrapper is optional only after the core Reference is understood and green.
- The authoritative task-card split is C01-A exact token scoring, C01-B causal BlockMax, and C01-C explainability/learning annotation. Boundary contracts and final regression/freeze preparation can be explicit review/gate steps without turning them into separate implementation modules.
- Activation wording is duplicated across `CURRENT_STATE.md`, `CONTEXT_ROUTING.md`, `PHASE2_CODE_TASKS.md`, and the C01 task card. If activation metadata is edited, these surfaces should be synchronized so they do not contradict one another; `PATCH_GATE_P1_TO_P2-C01.md` should remain historical.

### Scope boundary

- No acceptance/debug assertions were opened.
- Future C02+ board sections, Top-k, KL, warmup, training, and kernel/scheduler work remain cold.

### Repository-layout findings

- Current Phase 2 HEAD is `f80c3f81db0fd0ff98b63eb131c3900fa4501f7f`, synchronized with `origin/learn/phase2`; `learn/phase1` remains at the recorded freeze commit.
- All eight checked C01-C05 frozen blob hashes exactly match their freeze records.
- `pyproject.toml` limits ordinary root pytest discovery to `tests/`, so Phase 2 acceptance/debug files remain explicit learning commands.
- `src/msa_lab/reference/__init__.py` is empty; the prepared module can be imported directly and no package-export edit is currently required.
- No Phase 2 zip/packet artifact exists in the repository. The locally authoritative packet is the transition patch + Phase 2 board + C01 task card; `PHASE1_SUMMARY.md` only names an external/uploaded `02_PHASE_PACKETS_P2.zip`.
- `src/msa_lab/reference/README.md` and `src/msa_lab/contracts/README.md` contain stale Phase 1 “active scaffold/task” wording that conflicts with the authoritative freeze records. They are not frozen source files, but their cleanup should be an explicit documentation sync rather than mixed silently into C01 learner code.
- Recommended future file placement: source at `src/msa_lab/reference/index_blockmax.py`; prepared acceptance/debug remain where they are; optional gate evidence may be `evidence/p2_c01_index_blockmax.md` only when the learner explicitly starts chapter closeout; new API notes go to `PYTORCH_PHASE2_NOTES.md` only when actually learned.

---

## P2-C01 activation decision — 2026-09-06

- Learner explicitly confirmed the existing `learn/phase2` cumulative-branch policy and task-card implementation boundary.
- Authorized state edits are limited to `CURRENT_STATE.md`, `CONTEXT_ROUTING.md`, `PHASE2_CODE_TASKS.md`, and `P2_C01_INDEX_BLOCKMAX_TASK.md`.
- Authorized source edit is a minimal `index_blockmax.py` scaffold for C01-A: input contract plus a learner-owned exact-token-score TODO.
- Explicitly excluded now: projection wrapper, causal mask, BlockMax, selection/Top-k, KL, training, C02+, acceptance execution, commit, and push.

### Activation/scaffold result

- All four authorized state documents consistently mark `P2-C01` active at `C01-A`; negative search found no stale inactive label within those four files.
- The scaffold enforces tensor/rank, floating dtype, same dtype/device, positive semantic dimensions, singleton shared-K head axis, and positive integer `block_size` before reaching the learner TODO.
- No token-score operation has been supplied: the scaffold contains no `einsum`, `matmul`, `bmm`, max, mask, softmax, or Top-k call.
- A valid tiny input reaches the intentional C01-A `NotImplementedError`; an invalid non-singleton Kidx head axis is rejected. Syntax compilation and diff whitespace checks pass.
- Frozen Phase 1 source/evidence hashes remain identical to their recorded freeze identities.

---

## P2-C01 完成 review 发现 — 2026-09-06

- 实际 branch 仍为 `learn/phase2`，与声明一致；本轮收口前 HEAD 仍是
  `f80c3f8`。
- learner 已将终止性未完成边界替换为 `return block_score`。
- 完成的数据流为：`scaled token score -> causal -inf mask -> 右侧 -inf
  padding -> [num_blocks, block_size] reshape -> 沿 block_size 取 max`。
- 实现保持 `[B,N,Hkv,num_blocks]` 公开输出合同；第一次 focused 执行前没有为
  获取答案而打开详细 acceptance assertions。
- learner 明确要求持久化新的教学规则：未来 course 先给输入/输出合同，再共同
  推导 semantic intermediates，不得先展示预制的多层布局。
- task card 推荐的 focused debugger 通过，随后完整 C01 debug 文件 3/3 通过。
- C01 acceptance 为 11/14 通过；3 个失败只涉及 scaffold 输入校验：两类非法
  dtype 路径的异常类型与合同不一致，Kidx singleton 轴报错缺少合同识别关键词。
  当前不关闭 C01、不准备 C02、不提交、不推送。
- 复核后确认失败来自 acceptance 对异常类型和英文报错词的过度约束，不是实现
  缺陷。测试现改为逐案例声明合理异常类型，并只匹配稳定字段名或中文语义；另
  增加 `bool block_size` 合同案例。最终 C01 acceptance 16/16 通过。
- `compileall -q src` 成功；稳定根测试 14/14 通过。
- 章节状态已同步为 `active_chapter: none`、`prepared_next_chapter: P2-C02`、
  `p2_c01: complete`、`p2_c02: design_prepared_not_active`。
- P2-C02 只新增输入/输出设计卡；由于 public function 和步骤分解尚未与 learner
  共同确认，没有创建 source、acceptance、debugger 或 scaffold。
- Phase 1 四个 correctness blobs 与四个 C05 performance/profiler evidence blobs
  均与 freeze record 的 SHA 完全一致。
- C01 completion annotation 已去除过期 TODO，并明确记录四轴语义、
  causal-before-max、partial padding 和 future-only `-inf` 原因；计算逻辑未改变。
- 最终并行验证全部成功：C01 acceptance 16/16、debug 3/3、stable 14/14、
  compileall 通过；独立循环 Oracle 覆盖 35 组 `N/block_size` 组合并全部一致。

---

## P2-C02 gate findings — 2026-09-07

- `selection.py` 已实现 minimal validation、local `+inf` ranking、stable relevance
  sort、`-inf` validity、`Nb` sentinel canonicalization 与最终返回。
- 手算样例覆盖 early query、local inclusion、tie 和 canonical `-1` tail；输出符合
  `[B,N,Hkv,k]` / `[B,N,Hkv]`。
- `compileall -q src` 与现有根测试 14/14 已通过，但仓库尚无可发现的 C02 专项
  acceptance，因此还不能宣告正式 gate。
- 官方 MiniMax MSA 公开 kernel 不使用全量 stable relevance sort；本仓库
  `stable=True` 是为了落实当前明确的“小 block ID tie-break”Reference 合同。
- 新增 C02 debug 3 项与 acceptance 11 项；首次运行全部通过，没有发现 learner
  selection 算法 blocker。
- acceptance 的独立 Oracle 不调用被测 Tensor sort/scatter/masked-fill 路径，且
  Phase 1 compatibility 用真实 `validate_fixed_block_ids` 与
  `block_ids_to_group_mask` 验证。
- geometry matrix 扩展到 8 组 `N/block_size/k`，最终 C02 acceptance 为 19/19。
- 上游 C01 debug 3/3、acceptance 16/16、根回归 14/14 与 compileall 全部通过；
  Phase 1 frozen source/evidence 和 C01 Reference 均未修改。
- C02 已达到 evidence gate；根据课程状态规则，completion metadata 等待 learner
  确认，且不会自动激活 C03。
- 最终 evidence review 修正了一个只观察 local、却命名为 group-independent 的
  debug fixture；修正后两个 Hkv group 在相同 query 上分别选择不同 non-local
  block，C02 debug+acceptance 合并为 22/22 通过。
- learner 已明确确认关闭 P2-C02 并授权 commit/push；四个权威状态面已同步为
  `p2_c02_complete`、无 active chapter，P2-C03 继续保持 cold。

---

## Foundation F0：MiniMax M3 与本地 dense block 的 norm/FFN 边界 — 2026-09-09

- 公开的 MiniMax-M3 配置声明 `use_gemma_norm: true` 与 `rms_norm_eps: 1e-6`；
  配套推理实现把它解释为 Gemma-style RMSNorm。
- M3 decoder 的可见执行顺序是：先对进入 attention 的 hidden state 做
  `input_layernorm`，attention 输出与 residual 融合后做
  `post_attention_layernorm`，再进入 FFN/MoE。因此按结构分类它是
  **pre-norm**；字段名 `post_attention_layernorm` 只表示“位于 attention 之后、
  FFN 之前”，并不意味着经典的 `Norm(x + Sublayer(x))` Post-LN 架构。
- 本仓库 seed 的教学 block 同样为 pre-norm，但使用 `nn.LayerNorm`：
  `x + Attention(ln1(x))`，再 `x + FFN(ln2(x))`。它不是 M3 的逐细节复刻；
  目前刻意保留较小、可读的 dense GQA baseline。
- FFN 属于 `TransformerBlock` 内部的第二个子层，而非 block 外部：attention
  在 token 轴混合信息；FFN 对每个 token 独立做 `d_model -> d_ff -> d_model`
  的通道变换；二者各自拥有一个 residual connection。

---

## Foundation F1：GQA group-layout 的 Tensor 操作辨析 — 2026-09-10

- `unsqueeze(dim)` 插入一个 size 为 1 的新轴；本次用于给 K/V 增加 singleton
  group 轴，使 `[B,T,Hkv,D]` 可变为 `[B,T,Hkv,1,D]`。
- `expand(...)` 不能插入新轴；它只将**已有** size 为 1 的轴逻辑广播到更大尺寸，
  通常不复制底层数据。本 F1 QK/PV matmul 直接利用 PyTorch 广播，因此无需显式
  expand group 轴。
- `squeeze(dim)` 只能删除 size 恰为 1 的轴，不能把两个非 singleton 轴合并。
- 对 GQA 的公开 head 还原，先 `permute` 将 `[B,Hkv,G,T,...]` 变为
  `[B,T,Hkv,G,...]`，再用 `flatten(2,3)` 语义化地合并 `Hkv × G -> Hq`。
  `reshape` 也可在该 permute 后使用，但单独 reshape 不会重排轴，不能替代 permute。
- causal mask 的稳定读法已确认：score 最后两轴是 `[T_query,T_key]`，故
  `valid_mask[i,j]` 表示 query `i` 是否可读 key `j`。以
  `[T,1]` 的 query 行位置和 `[1,T]` 的 key 列位置比较
  `key_idx <= query_idx`，得到包含对角线的下三角 valid mask；当将该 valid mask
  传入 `qk_score.where(condition=..., other=-inf)` 时，True 保留 score、False
  遮挡 future。该行/列合同可推广到不等长 Q/K 和 KV cache，不能仅依赖
  self-attention 中相同 `arange(T)` 带来的数值对称性。
- F2 已确认：`O_heads=P@V` 保持 `[B,T,Hq,D]` 的独立 head 结构；将 `[Hq,D]`
  合并并送入 `W_O` 是让 head channel 可学习交叉、回到 residual feature space 的
  步骤。`reshape(B,T,-1)` 的 `-1` 是总元素数推断，不是轴合并运算符；本例得到
  `Hq×D` 仅因保留 B/T 后剩余轴恰为相邻的 Hq/D。
