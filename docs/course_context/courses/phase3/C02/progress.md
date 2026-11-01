# P3-C02 Progress

## 2026-11-01 · S02 收口与 Run 归档

### 阶段 1：证据与资产审计

- **状态**：完成
- 已确认 `learn/phase3` 与远端一致，tracked 工作区初始干净。
- 已读取 CURRENT_STATE、C02 TASK、C02 Learner Notes、COACHING_PROTOCOL 与 `.gitignore`。
- 已确认远端文档落后于本地真实 S02 学习进度；本次按用户授权从 raw evidence 收口，不重跑实验。
- 已确认根目录 planning 文件属于 P3-C01；为避免覆盖历史，启用本 C02 chapter-local workspace。
- 盘点 `runs/`：1528 个文件、约 3.5 GiB；其中 1245 个 `.pt` checkpoint 约 3.19 GiB，其余 283 个文件约 299.79 MiB，最大非 checkpoint 文件小于 50 MiB。
- 非 checkpoint 文件未发现私钥头、常见 live token、凭据赋值或敏感文件名候选。
- 精确读取 S01/S02 脚本、命令、stdout/stderr、exit code 与 IR；未运行任何实验。

### 阶段 2：Run 跟踪策略

- **状态**：完成
- 决定只删除 `.gitignore` 的 `runs/` 整目录排除；保留 `*.pt` / `*.pth`，从而完整跟踪所有历史非 checkpoint Run。
- 不引入 Git LFS、DVC、复制目录或派生归档；不改写任何 raw 文件。

### 阶段 3：文档与规则更新

- **状态**：完成
- Learner Notes 已记录 S02 实现、所有权/Mask、真实边界与未证事项；不虚构错误修复。
- TASK 与 CURRENT_STATE 已将 S02 收口并把唯一下一入口设为 S03 Reduction 设计；C02 Gate 明确保留未完成。
- COACHING_PROTOCOL 只修改一条 raw 保存边界；`.gitignore` 只删除 `runs/` 整目录规则，保留 `.venv`、缓存、数据、`.pt/.pth` 等排除。

### 阶段 4：提交前验证

- **状态**：完成
- tracked 文档 `git diff --check` 已通过；旧 S02/gitignored 状态措辞扫描无残留。
- `.pt` checkpoint 仍命中 ignore；非 checkpoint Run 已解除忽略，待 staging 后逐项复核。
- staged 共 292 项：8 个文档/规则文件和 284 个 Run 条目（283 个普通文件 + 1 个 symlink），工作树原始字节约 314.36 MB；最大单文件 36,891,892 bytes，低于 GitHub 100 MB 限制。
- staged 中 `.pt/.pth` 为 0；1245 个 checkpoint 仍 ignored；没有其他普通 untracked 文件。
- staged 路径全部属于授权的 `.gitignore`、指定文档和 `runs/`；S01/S02 16 个文件全部暂存，index/worktree hash mismatch 为 0。
- staged 内容的敏感文件名、私钥头、常见 live token 与凭据赋值扫描均无候选；唯一 symlink `runs/p3_c01_coalescing/latest` 保持指向已有 run `20261031_215230_7116`。
- 全量 staged whitespace check 只命中历史 raw CSV/命令日志原有行尾空格；按原始 Run 不改写边界保留，文档与 `.gitignore` 的单独 check 通过。

### 阶段 5：提交、推送与远端核验

- **状态**：完成
- push 前重新 fetch，确认本地基线与远端 ahead/behind 均为 0。
- 创建主收口提交 `2b6d421a4400d425b88642a6c1fb41c4d33a9dfa`，292 个条目；非强制 push 到 `origin/learn/phase3` 成功。
- `git ls-remote` 返回相同 SHA；再次 fetch 后 local HEAD 与 `origin/learn/phase3` 相同。
- 从远端树实际读取 CURRENT_STATE、Learner Notes、S02 learner Kernel、raw stdout/stderr、exit code 与 `.gitignore`；S01/S02 16 个文件全部存在，远端共 284 个 Run 条目、0 个 `.pt/.pth`。
- 本地仍有 1245 个 ignored checkpoint；未运行 GPU/Python 实验，未开始 S03。

## 验证结果

| 检查 | 预期 | 实际 | 状态 |
|---|---|---|---|
| 初始分支 | `learn/phase3` | `learn/phase3` | 通过 |
| 初始远端差异 | 无未同步提交 | ahead 0 / behind 0 | 通过 |
| GPU 运行 | 本任务不运行 | 未运行 | 遵守 |
| S02 raw run | exit 0、300 元素与 Reference 对齐 | exit 0、全元素相等、max error 0 | 通过 |
| 非权重 Run 平台边界 | 无单文件超过 100 MiB | 最大文件小于 50 MiB | 通过 |
| 非权重敏感初筛 | 无凭据/私钥候选 | 无候选 | 通过 |

## 错误记录

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-11-01 | 敏感扫描命令在凭据赋值正则处发生 shell 引号错误并提前结束 | 1 | 前半部分只完成体积与私钥头检查；未改动仓库，下一次使用简化正则。 |

## 2026-11-01 · S03 两阶段 Reduction 学习与收口

### learner 实现与运行

- learner 先以自然语言确认每个 Stage 1 Program 拥有一个输入 Tile，并将唯一标量写入 `partial[pid]`；亲手完成 offsets、尾部 Mask、masked load、`tl.sum` 与 store。
- Host 侧完成 `num_partials`、CUDA `partial` Tensor、`grid_stage1` 和 Launch；`20261101_215954` 得到 `partial=[32640,12210]`、exit 0。
- learner 完成单 Program 的 Stage 2 Kernel，按 `num_partials` Mask 读取 partial，使用 `other=0.0` 后归约并写 `result[0]`。
- Host 分配单元素 `result`、顺序 Launch 第二个 Kernel，并以 `torch.sum(x)` 为独立 Reference；`20261101_222302` 得到 `result=reference=44850`、exit 0。
- learner 推导六个边界输入对应 `num_partials=1/1/2/2/2/3`，将单例流程改为循环；`20261101_223353` 六例全部与 Reference 对齐、exit 0。

### 运行前发现并修复的问题

- 初始教学脚手架泄露核心步骤，标记为 `PROMPT_CONTAMINATED / INVALID_FOR_BASELINE`；改为只保留函数输入、输出与所有权合同。
- Host 初稿出现 FP32 输入被默认整数 `arange` 覆盖、`tl.cdiv`/`triton.cdiv` 混淆、缺少 `[grid]`、参数拼写和单复数变量名错误、漏传 `num_warps`；均在 GPU 运行前静态 review 修复。
- Stage 2 初稿用运行时 `num_partials` 决定 `tl.arange` 形状，并遗漏 masked-load `other`；修正为编译期 `BLOCK` 形状、运行时 Mask 和加法单位元 0。
- 回归初稿在函数内 `for N` 前读取 `N`，可能产生局部变量未赋值；运行前改为 `n_elements`，并把打印阈值设为最大输入加一。
- Pylance 对 Triton 的 `ConstexprFunction` 与 Launcher meta 参数存在误报；采用局部类型提示/忽略，没有关闭全局 call 检查。

### 收口结论

- S03 两阶段 sum 的最小实现、多形状正确性、Host/设备地址边界和编译期/运行时区分已有真实证据，可标记 S03 完成。
- S04/S05 与 C02 Gate 仍未完成；不把最多 3 个 partial 的单 CTA Stage 2 外推为任意大 N 的通用归约。
- 三个 raw run 与源码保持原样，本次整理未重跑 GPU；commit/push 尚未授权和执行。

### 整理验证

- `py_compile` 与运行记录脚本 `bash -n` 均 exit 0；没有执行实验入口。
- 三个 raw `exit_code.txt` 均为 0；非缓存 S03 文件最大约 14 KiB，没有平台体积问题。
- S03 目录常见私钥/token/凭据赋值扫描无候选；`__pycache__` 继续被 Git ignore。
- CURRENT_STATE、TASK 与 Learner Notes 已共同指向 `p3_c02_s04_ready_for_online_softmax_design` / S04 入口；C02 Gate 保持未完成。
- 文档 `git diff --check` 通过；当前改动仅在本地，不能称为远端备份。
