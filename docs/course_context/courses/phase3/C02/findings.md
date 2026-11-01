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
