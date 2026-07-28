# Phase 1 正确性实践包｜代码任务板

## 总目标

建立两套数学等价、实现路径不同的 fixed-selection Main Reference：

```text
selected block IDs
→ C01: effective token support
→ C02: masked-dense semantic Oracle
→ C03: gathered sparse Reference（暂锁定）
→ C04: numerics / gradients（暂锁定）
```

它们将在 Phase 3 给 Triton kernel 判卷。

## 当前仓库边界

现有 seed 已提供：

- `Q [B,N,Hq,D]`、`K/V [B,N,Hkv,D]` 的 dense causal GQA；
- backend 接口；
- O/LSE 基线；
- CPU/A4000 训练闭环。

本实践包只接收已经投影完成的 Q/K/V，不处理 Norm、RoPE、output projection 或训练路由。

## 状态板

| 章节 | 状态 | 本轮产物 |
|---|---|---|
| P1-C01 Support Contract | READY | strict validation + group mask + golden cases |
| P1-C02 Masked-dense Oracle | BLOCKED BY C01 | explicit GQA scores + mask + O/LSE |
| P1-C03 Gathered Reference | LOCKED | 不提前实现 |
| P1-C04 Numerics/Gradients | LOCKED | 不提前实现 |
| P1-C05 GPU Facts | LOCKED | 不提前实现 |

## 固定符号

| 符号 | 含义 |
|---|---|
| `B` | batch size |
| `N`, `Nq`, `Nk` | sequence/query/key token 数；本轮 `Nq = Nk = N` |
| `Hq` | Q head 数 |
| `Hkv` | KV head 数，也是 GQA group 数 |
| `G = Hq / Hkv` | 每个 KV group 服务的 Q heads 数 |
| `D` | head dimension；本轮 `Dqk = Dv = D` |
| `Bk` / `block_size` | 每个 key block 的 token 数 |
| `Ksel` | 每个 query/group 的固定 block slot 数 |

## 固定 Selection 表示

```text
block_ids [B,N,Hkv,Ksel] int64
```

本实践包约定：

- `-1` 表示尾部 padding；
- valid ID 可以任意排列，数学结果必须与排列无关；
- duplicate、越界、非尾部 padding、empty effective support 均 strict reject；
- Main Branch 不去重、不补 local block、不做 Top-k。

注意：Phase 2 起的正式 canonical adapter 会进一步要求 valid IDs 升序；本轮不能用“升序”掩盖 order-invariance property。

## 工作节奏

每个 checkpoint 按以下循环：

```text
读任务卡
→ 只实现一个 TODO 段
→ 运行单个测试或单个 test class
→ 在 debugger 观察 shape / dtype / mask
→ 记录第一处失败
→ 小 patch
→ 目标测试通过
→ 再跑正式全量 pytest
```

## 验收口径

每章完成后必须记录：

- changed files；
- exact commands；
- tests passed/failed；
- 观察到的关键 shape；
- 第一个真实 bug；
- 仍未验证的假设。

模板见 `docs/learning/TASK_REPORT_TEMPLATE.md`。
