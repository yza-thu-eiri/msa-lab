# P3-C02 Findings

## 已确认约束

- learner 明确要求以本地最新 Kernel 与 raw run 为准，不因远端旧 checkpoint 重学或重跑。
- 原始实验完整性优先于仓库体积；不预先引入 Git LFS、DVC 或新的实验管理框架。
- 本次允许更新文档、Git 跟踪策略、commit 与 push；禁止运行 GPU 或实现 S03。

## 初始状态

- 分支为 `learn/phase3`，与 `origin/learn/phase3` ahead/behind 均为 0。
- tracked 工作区初始干净；S02 脚本与 raw run 位于被 `runs/` 规则忽略的目录，因此普通 status 不展示。
- `CURRENT_STATE.md` 仍记载 S02 开始前状态；本地证据显示 learner 已完成实现和运行，需审计后再更新。
- 根目录 planning 三文件属于已关闭的 P3-C01，不作为本次动态状态或工作记忆。

## 待审计

- 无；初始资产审计已完成，提交前仍需复核 staged 清单与远端结果。

## 资产审计结果

- `runs/` 共 1528 个普通文件、约 3.5 GiB；当前 Git 索引中没有任何 `runs/` 文件，全部因目录规则而 ignored。
- 其中 1245 个 `.pt` checkpoint 合计 3,424,026,682 bytes（约 3.19 GiB），是明确的大型训练权重集合；继续由现有 `*.pt` / `*.pth` 规则排除。
- 其余 283 个文件合计 314,355,681 bytes（约 299.79 MiB），没有单文件超过 50 MiB，更没有超过 GitHub 100 MiB 单文件限制；主要是 TensorBoard event、CSV、JSONL、JSON、日志、图片、脚本和 P3 IR。
- 对非 checkpoint 文件检查私钥头、常见 live-token 前缀、凭据赋值形式和敏感文件名，均未发现候选；提交前继续检查 staged 内容。
- S01 diagnostic、S01 learner run、S02 learner run 共 16 个文件，包含脚本、stdout/stderr、exit code、环境信息以及 S01 的 TTGIR/PTX；SHA-256 已审计，原始内容不修改。
- S02 raw run `20261101_202413`：命令与预期一致，RTX A4000/SM86、torch 2.11.0+cu128、Triton 3.6.0，exit code 0；`x=0..299`，Kernel/Reference 均为 `1..300`，逐元素全 True、无 mismatch、最大误差 0。唯一 stderr 是 launcher C 编译的 `_POSIX_C_SOURCE` 重定义 warning，未阻塞编译/运行。
- 主收口提交 `2b6d421a4400d425b88642a6c1fb41c4d33a9dfa` 已非强制推送；GitHub branch ref、fetch 后 remote-tracking ref 与本地 HEAD 一致。远端树可读取 284 个 Run 条目、S01/S02 16 个完整文件，且没有 `.pt/.pth`。

## 技术决策

| 决策 | 理由 |
|---|---|
| 删除 `.gitignore` 的整目录 `runs/` 规则，保留全局 `*.pt` / `*.pth` | 默认完整跟踪约 300 MiB 的非权重原始 Run；以最简单规则排除约 3.19 GiB checkpoint，不引入 LFS/DVC。 |
| 所有历史非 checkpoint Run 与 S01/S02 一并提交 | 没有平台单文件限制或敏感扫描 blocker，符合用户“能合理直接同步就一起同步”的偏好。 |
| 远端核验读取 branch tree 与关键原文 | 不只依赖 push 成功提示；实际读取 CURRENT_STATE、Learner Notes、S02 Kernel/raw log/exit code 与 `.gitignore`。 |

## 问题与处理

| 问题 | 处理 |
|---|---|
| 第一次敏感扫描正则引号错误 | 未产生文件改动；简化正则后完整重跑，结果无候选。 |
| 全量 `git diff --cached --check` 报历史 raw 文件行尾空格 | 这是待完整保存的原始 CSV/命令日志内容，不清洗；文档与 `.gitignore` 单独检查通过。 |

## 2026-11-01 · S03 两阶段 Reduction

### 已确认机制

- CTA 内 `tl.sum` 只合并当前 Program 拥有的 Tile；多个普通 Program 不能靠写同一地址完成跨 CTA 求和。
- 第一阶段以 `grid_stage1=(ceil(N/BLOCK),)` 启动，每个 Program 写唯一的 `partial[pid]`；第二阶段以 `grid_stage2=(1,)` 读取 `partial` 并写 `result[0]`。
- 第一阶段 Mask 的边界是原始 `N`；第二阶段 Mask 的边界是 `num_partials`。边界由当前指针所指 Tensor 的真实所有权决定。
- `BLOCK: tl.constexpr` 决定编译期逻辑向量形状，`num_partials` 只决定运行时有效位置；不能用普通运行时参数作为 `tl.arange` 的形状端点。
- Mask 阻止无效地址访问，`other=0.0` 为 sum 提供加法单位元；两者职责不可互换。
- Host 传 CUDA Tensor，Launcher 取得设备基础地址；`num_warps` 是 Launch/编译配置，不是 Kernel 普通形参。

### 原始证据

- `20261101_215954`：N=300 第一阶段，`partial=[32640,12210]`，exit 0。
- `20261101_222302`：N=300 两阶段，`result=reference=44850`、`matches=True`，exit 0。
- `20261101_223353`：N=1/256/257/300/512/513 六形状回归，所有打印 result/reference 一致、`matches=True`，exit 0；完整输入无省略。
- 所有 Run 来自 RTX A4000 / SM86、torch 2.11.0+cu128、Triton 3.6.0；没有失败 stderr。

### 边界

- 当前单 CTA Stage 2 的固定宽度为 256，只验证最多 3 个 partial；`num_partials > 256` 需要多轮或其他方案，本轮未实现。
- 未验证 max、困难浮点输入、不同 BLOCK/num_warps、性能、S03 新 IR/PTX、Profiler、Online Softmax 或 C02 Gate。
- `torch.allclose` 使用默认容差；raw 打印值一致，但没有零容差 assert。

## 2026-11-03 · S04 路线调整与 S04-A 接口

### 路线决策

- S04-A 保留原 C02 Gate 必修：最小分段 Online Softmax，先做 `X[M,N] -> LSE[M]`，隔离 FP32 `m/l`、跨 Tile 重标定、二维寻址与尾部 Mask。
- S04-B 新增为非 Gate 强制扩展：S04-A 后可将同一状态机制扩为 Dense FA2 Forward 的 `m/l/acc`，但不包含 backward、causal、multi-head/GQA、dropout、sparse index 或生产级优化。
- S05 的真实 TTGIR/PTX、资源和 A4000 时间证据合同保持不变；不因新增 S04-B 提前启动。

### 已有设计理解与证据边界

- learner 已在网页端推导 FA2 `m/l/acc` 重标定、最终 `O=acc/l`、Query 行独立性、状态 shape/生命周期、二维 stride 地址和 Key Mask 的访存/Score 双重语义。
- 上述内容是设计理解，不是 S04 GPU correctness/编译/性能 evidence；S04-A/S04-B 仍未实现或运行。
- S03 已由提交 `d50235a` 推送并远端核验；旧 CURRENT_STATE 的“尚未 commit/push”是文档滞后，本轮按 Git 事实修正，不重复练习。

### S04-A 初始合同

```text
input:  X[32,70] FP32, explicit row/column strides
output: LSE[32] FP32 contiguous
layout: BLOCK_M=16, BLOCK_N=32, grid=(2,), num_warps=4
oracle: torch.logsumexp(X, dim=1)
owner:  learner implements addressing, masks, FP32 m/l update and store
```

初始 Host fixture 应让列 4/36/68 分别提供逐 Tile 增大的最大值，并包含极大正/负 logits；这只构造测试数据，不泄露 Kernel 更新公式。首轮完整打印输入、Kernel LSE、Reference、逐行误差和接近判断，raw wrapper 保存实际命令、stdout/stderr 与 exit code。

## 2026-11-03 · learner 改为完整 Dense FA2 Forward

- learner 在阅读隔离 `online_lse_kernel(X -> LSE)` 的真实接口后指出：若 production forward 本身是一个融合 Kernel，希望直接从 `Q/K/V` 开始写完整计算，以保持整个 Attention 数据流可见，并由 Codex 根据真实 compile/test evidence 抓错。
- 当前实践因此调整为 `Q[32,64]`、`K[70,64]`、`V[70,32]` 到 `O[32,32]`，同时输出 production backward 常需保存的 `LSE[32]`；Score、`m/l/acc` 和 PyTorch Reference 累加使用 FP32，输入/输出 O 为 FP16。
- 隔离 LSE 脚本不是已完成证据，也不再是前置关卡；因其中已有 learner-owned 编辑，原样保留，仅在完整 Kernel 的错误无法局部定位时按需使用。
- 直接完整实现提高了首次排错的耦合度，但这是 learner 明确选择的学习取舍。Codex 的职责是先运行最窄静态/编译/行为诊断、报告第一处真实 blocker，而不是为降低风险预填核心实现。

## 2026-11-04 · S04 Dense FA2 Forward correctness 收口

### 已确认实现与证据

- learner 已完成完整 `Q/K/V -> O,LSE` Kernel：二维 stride 地址、Query/Key Mask、K 的逻辑转置、分块 QK、FP32 `m/l/acc`、跨 Tile 重标定、PV 与最终 masked store 均在同一 Program 的 forward 中完成。
- 当前精度链为 FP16 Q/K/V、FP32 QK/online state、P 转 FP16 后参与 PV dot、FP32 acc、FP16 O、FP32 LSE；这是当前 correctness 实现，不是性能最优性结论。
- `20261104_185832`：baseline `Q[32,64] K[70,64] V[70,32]`，O/LSE mismatch 均为 0，exit 0。
- `20261104_190559`：`(Q rows,K/V rows)=(1,1)/(16,32)/(17,33)/(32,70)/(33,65)` 五形状，所有 O/LSE mismatch 均为 0，exit 0。
- `20261104_190945`：五形状继续通过；额外 late-max fixture 的 score maxima 为 `-1000/0/1000`，概率质量落在最后 Tile，O=3、LSE=1001.791748046875，Kernel/Reference mismatch 为 0，exit 0。

### 编码问题归因

- 机制/Tensor：一度把逐 Query 行的 `m/l` 当标量；online 更新曾混淆 `m_old/m_cur/m_new`；`acc` 的二维 shape 与 `alpha[:,None]` 广播需要通过显式维度标注恢复。
- 地址/Mask：Q stride 初稿混入多余 Block 因子；K loop 的 `k_start` 曾被当 Tile 编号并重置；masked dot 输入必须先用 0 保证算术安全，再用 score `-inf` Mask 排除无效 Key。
- 接口命名：`n_q/n_k/d_qk/d_v` 与过长逐矩阵轴名都降低可读性；改成共享轴 `QO_ROWS/QK_COLS/KV_ROWS/VO_COLS` 后，QK/PV 的收缩轴与 V shape 更容易核对。这部分属于教学接口摩擦，不等于矩阵乘理解失败。
- 精度/API：FP32 P 与 FP16 V 不能直接满足当前 `tl.dot` 输入 dtype 合同；转为 `tl.float16` 后参与 PV，同时保留 FP32 P 更新 l。`tl.float16`、reduction axis、广播、`tl.range` 等属于必要 API 支撑。
- Host/教学：完整 Tensor 打印冲刷终端，后续压缩为样本与误差统计；Codex 写 late-max fixture 时出现一次 f-string 语法错误，由 `py_compile` 在 GPU 前捕获。两者不是 learner 的 online-softmax 机制错误。

### 未验证边界

- 尚无本 S04 Kernel 的 TTGIR/PTX、资源使用、warm GPU timing、tile/num_warps 受控对比或 Profiler 证据。
- 尚未覆盖 backward、causal、multi-head/GQA、dropout、sparse、非连续输出、任意 DK/DV 或 production FlashAttention。
- 因此只收口 S04 correctness；S05 与 C02 Gate 保持未完成。
