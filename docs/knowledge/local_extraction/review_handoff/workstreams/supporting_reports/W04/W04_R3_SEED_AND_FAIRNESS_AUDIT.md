# W04 R3 seed 与公平比较审计

## 本机实际观察

- R3 与 R4 的 run config 均为 train seed `2026`、`batch_size=32`、`seq_len=128`、`fixed_train_batch=true`、bf16、同一 B2 step-20k 初始化与 fresh AdamW。
- 两份 config 的语义差异只有 `index_lr_multiplier`（10× vs 1×）和 `run_dir`。
- `b8164e5` 源码实际将 data generator 设为 `train_cfg.seed + 1`，因此由 config 推导的数据 seed 是 `2027`；这不是把 config seed 改写为 2027。
- R4 audit 与 R7 preflight 实存的 32×128 input/label hashes 为 `9ff67f…43a` / `482aa4…fb6`。R6 8×128 hashes 不同，且只代表前 8 条。
- R3/R4 首条日志的 LM loss、teacher entropy、teacher top-1 mass 一致，支持相同 source/teacher/data；routing KL 因首批更新路径和 LR 不同而不同。

## 仍不能独立证明的部分

R3 final checkpoint 中保存的 generator state 本轮没有加载；“它与 seed 2027 采样后 state 逐 byte 相等”只能标为 `DOCUMENT_REPORTED`。因此 matched fixed32 的证据是实际 config、源代码 seed 规则、日志不变量与现有 audit 的合取，而不是本轮重新读取 checkpoint state。

R4-pre 是提前启动并安全停止的预跑，不能作为 formal R4。R6 的 8 条 KL 不能直接与 32 条 full-pool KL 比较。R8 普通 train KL 只采 D 组；跨 run 比较必须使用 `fixed_train_pool_routing_kl`。
