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

## 2026-11-03 · S04-A 启动与课程调整

### 上下文恢复

- 分支为 `learn/phase3`，工作区初始干净并与 `origin/learn/phase3` 对齐；未切分支、fetch、清理或覆盖文件。
- 已读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C02 TASK、C02 Learner Notes 和 chapter-local planning。
- 发现 CURRENT_STATE 仍称 S03 未推送；实际 HEAD/远端已包含 `d50235a`，本轮按真实 Git 状态修正文档。

### 课程调整

- TASK 已将 S04 拆为 Gate 必修的 S04-A 分段 Online Softmax和非 Gate 强制的 S04-B Dense FA2 Forward 扩展；S05 合同保持不变。
- CURRENT_STATE 的唯一下一动作更新为 `p3_c02_s04a_ready_for_learner_kernel`；没有把 S04-A/B/S05 或 C02 Gate 标为完成。
- Learner Notes 只记录网页端已经形成的设计理解及其“尚无 GPU evidence”边界，不虚构本地实现或运行结果。

### 脚手架准备边界

- 复用 `runs/<experiment>/script + thin raw wrapper` 的现有模式，不引入新框架。
- 本地 torch/triton 版本探测在工具 10 秒窗口内没有返回完整版本输出；未据此声明环境失败，也未运行 GPU。后续静态检查只使用 `py_compile`/shell parse，不执行实验入口。
- Codex 只创建 Host/Reference/Launcher/日志设施和空 Kernel 合同；核心实现保持 learner-owned。

### 已准备文件与静态验证

- 新建 `runs/p3_c02_online_lse_learner/online_lse_experiment.py`：固定 `X[32,70]` FP32、`BLOCK_M=16`、`BLOCK_N=32`、`grid=(2,)`、4 Warp；Host fixture、NaN 输出、Launcher、`torch.logsumexp` Reference、逐行误差与显式容差比较均已准备。
- fixture 的列 4/36/68 位于三个不同列 Tile，普通行的最大值逐 Tile 增大；前三个特殊行把 `80` 分别放在第一/第二/尾部 Tile，另有一行全为约 `-80` 的大负数。
- `online_lse_kernel` 只有输入/输出/所有权合同和 `pass`；没有 offsets、Mask、循环、`m/l` 公式或 store 实现，也没有逐行 TODO。
- 新建 `run_experiment.sh`，只在 learner 执行时创建时间戳目录并保存 command、完整 stdout/stderr 与 exit code。
- `py_compile`、`bash -n`、`git diff --check` 均 exit 0；冻结 Phase 1 Reference diff 为空，未运行 GPU。
- 当前变更仅在本地，未 stage、commit 或 push。

## 2026-11-03 · S04 改为完整 Dense FA2 Forward

- learner 明确否决把隔离 `X -> LSE` 当作必须先完成的实现步骤，选择直接实现 production-style 的完整最小 Dense Attention Forward。
- 保留已有 `runs/p3_c02_online_lse_learner/` 及 learner 编辑，不覆盖、不删除；它降为可选诊断，没有运行证据。
- 新建 `runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py` 与 `run_experiment.sh`：准备 Q/K/V、O/LSE、空 Kernel 合同、PyTorch FP32 Score/Softmax/O/LSE Reference、完整原始输出、比较与时间戳 raw logging。
- Kernel 核心仍为 `pass`；没有预填二维寻址、Mask、QK、`m/l/acc`、重标定或写回，也未运行 GPU。
- CURRENT_STATE、TASK、planning 与 Learner Notes 调整为完整 Forward 当前入口；S04/S05/C02 Gate 仍未完成，未 commit/push。
- 新脚手架 `py_compile`、raw wrapper `bash -n`、`git diff --check` 均 exit 0；AST 确认 Kernel docstring 后唯一可执行语句为 `pass`，冻结 Reference diff 为空。

## 2026-11-04 · S04 实现、验证与 S05 前收口

### learner 实现

- learner 亲手完成 Dense FA2 Forward 核心 Kernel；Codex 没有替写二维寻址、Mask、QK、`m/l/acc` 在线更新或写回。
- 实现过程中逐步修正 stride 表达、K Tile loop/转置 shape、逐行 reduction/broadcast、online max 重标定、V/acc shape 和混合精度 `tl.dot` 输入。
- Host/测试侧由 Codex 按 learner 授权补充紧凑输出、五形状回归和 late-max stability fixture；历史 raw run 不覆盖、不裁剪。

### 原始运行

- `runs/p3_c02_dense_fa2_learner/20261104_185832/`：baseline O/LSE 与 PyTorch Reference 对齐，exit 0。
- `runs/p3_c02_dense_fa2_learner/20261104_190559/`：五个边界 shape 全部通过，`all_shape_cases_passed=5`，exit 0。
- `runs/p3_c02_dense_fa2_learner/20261104_190945/`：五 shape 继续通过；late-max `-1000 -> 0 -> 1000` case 的 O/LSE 与手算和 Reference 对齐，`all_correctness_cases_passed=True`，exit 0。
- 前两组由 learner 运行；第三组是在 learner 明确授权“你来设计 case，你来跑”后由 Codex 运行。运行 owner 在 Learner Notes 中不混写。

### 过程错误与处理

- learner 过程问题按数学→Tensor、stride/Mask、shared-axis 命名、Triton API/混合精度分层记录；多数在静态 review 中修正，没有虚构失败 GPU run。
- Codex 添加 late-max Host fixture 时首次写出无效 f-string 内表达式；`py_compile` exit 非 0 后改为先计算 `probability_mass_by_tile` 再格式化，随后才运行 GPU。该错误归 Host 脚手架，不归 learner。
- 大量 Tensor 全量打印曾冲刷终端；后续只打印固定样本、mismatch count 和 max error，完整计算仍由 `torch.testing.assert_close` 覆盖，stdout/stderr 原样保存。

### 收口结论

- S04 forward correctness、尾块和 late-max 在线重标定已有足够原始证据，可标记 S04 完成。
- 本轮整理不运行新的 GPU，不开始 S05。S05 的 TTGIR/PTX、资源、计时和受控配置对比尚无证据，C02 Gate 仍打开。
- CURRENT_STATE 的下一状态更新为 `p3_c02_s05_ready_for_compiler_performance_design`；本地改动未经授权不 commit/push。

### 远端归档补记

- S04 收口文档、learner-owned Dense FA2 源码、可选 LSE 脚手架和三组完整 raw run 已由提交 `98f0c3e34b12229c2c147ba874883c3f8ef09380` 推送到 `origin/learn/phase3`。
- push 后 `git ls-remote`、fetch 和远端 tree/readback 已核验：本地/远端 SHA 一致，ahead/behind 为 0/0，三组 `command.txt`、`stdout_stderr.log`、`exit_code.txt` 均可从远端树读取。

## 2026-11-04 · S05 第一轮编译/资源实验准备

### 上下文与接口审计

- 初始分支为 `learn/phase3`，HEAD 与 `origin/learn/phase3` 均为 `98f0c3e`；仅有既存 `.vscode/settings.json` 修改和两个本地备份，全部保留且未触碰。
- 完整读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C02 TASK/Learner Notes 和 chapter-local planning。
- 直接读取本地 Triton 3.6.0 package source，确认 `warmup -> CompiledKernel`、`compiled.asm`、metadata、cubin load 和 driver 资源字段的实际行为；没有执行 CUDA 编译、JIT 或 Kernel Launch。
- 确认 `n_regs` 来自 `CU_FUNC_ATTRIBUTE_NUM_REGS`；`n_spills` 来自 `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4`，不能单独等同 spill 指令数。

### 已准备资产

- `runs/p3_c02_s05_compile_evidence/collect_compile_evidence.py`：只 import S04 JITFunction，用 dtype MockTensor 编译固定 4-Warp specialization；保存完整编译阶段、metadata、cache manifest、resource JSON、cubin 与可选 SASS；读取 cubin 资源但不 Launch。
- `runs/p3_c02_s05_compile_evidence/run_compile_evidence.sh`：每次创建新时间戳目录，记录命令、nvidia-smi、完整 stdout/stderr 和退出码；设置 `TRITON_ALWAYS_COMPILE=1` 与 `TRITON_DUMP_PTXAS_LOG=1`，确保保存同次强制重编译的 ptxas 原始日志。
- `runs/p3_c02_s05_compile_evidence/README.md`：固定 specialization、运行命令、预期文件、每类证据的层级与限制。

### 当前停止点

- 尚未执行采集脚本，因而没有 S05 TTGIR/PTX/SASS、资源结果或失败证据。
- 尚未创建或执行 4/8-Warp timing；性能输入与 CUDA Event 边界只保留为后续合同。
- S04 Kernel/raw run 未修改；S05 未测量，C02 Gate 保持打开；本轮未经授权不 commit/push。

### 静态验证

- `collect_compile_evidence.py` 的 `py_compile` exit 0；`run_compile_evidence.sh` 的 `bash -n` exit 0。
- 本轮文档/脚手架 `git diff --check` exit 0。
- S04 Dense FA2/LSE 源码与既有 raw run 相对 HEAD diff 为空；冻结 Phase 1 Reference diff 为空。
- S05 脚手架中没有 Kernel `[...]` Launch、CUDA Event 或 benchmark 调用；仅在 learner 未来执行时进行 warmup 编译、cubin load 和资源读取。
- 当前仅完成实验设计与静态检查，没有可用于机制或性能结论的新数据。

## 2026-11-05 · S05 第一轮 4/8-Warp 受控对照

- 新建 `runs/p3_c02_s05_warp_comparison/` Host 观测脚手架与 README；通过 `py_compile`、`bash -n`、`git diff --check` 后才启动 GPU。
- 在 learner 明确授权下由 Codex 执行 `run_warp_comparison.sh`；raw run 为 `20261105_121924`，RTX A4000、driver 572.16、CUDA 12.8，exit 0。
- 4/8-Warp 均通过大输入 O/LSE correctness，输出彼此完全一致；随后完成 25 轮预热、50 样本/配置、20 Launch/样本的交替 CUDA Event 计时。
- 4-Warp median `0.0362663999 ms`；8-Warp median `0.0503480017 ms`；比值 `1.38828232`。全部原始样本、实际命令、GPU 环境和退出码均保留。
- 未运行 Profiler，未修改 learner-owned Kernel，未调整其他参数，未 commit/push；S05 进入 learner 原始证据阅读与机制归因，C02 Gate 仍打开。

## 2026-11-05 · S05 定向 NCU 扩展

- learner 随后明确授权运行 Profiler；确认本机 NCU 2025.1.1 可用后，新建单 Launch profile target 与 raw wrapper，静态检查全部 exit 0。
- 分别捕获 4/8-Warp 的一个 warmup 后目标 Launch；每份报告完成 15-pass replay，输出 finite 且样本一致。主 wrapper、profile、raw/details export 和 nvidia-smi 的退出码全部为 0。
- 原始目录 `runs/p3_c02_s05_warp_comparison/ncu_20261105_122725/` 保存两份 `.ncu-rep`、raw metrics CSV、完整 details、命令、环境和退出码。
- NCU 证实 8-Warp 的 occupancy 更高而非更低，但执行指令增加 77.18%，short-scoreboard、barrier 和 MIO-throttle 等待增加；Profiler duration 比值 1.405，与 CUDA Event 比值 1.388 方向和幅度接近。
- learner-owned Kernel 未修改，未做参数优化、Source-level 全量采集或额外配置搜索；未 commit/push，C02 Gate 仍打开。

## 2026-11-05 · S05 教学收口

- learner 依次从原始 timing/NCU 文本中定位逻辑工作量、物理指令量、scheduler readiness、warp stall 与 memory 指标，并在引导下完成一次完整归因。
- learner 最终总结为：8-Warp 提高了发射机会，但同一有用输出执行了更多指令，且每条已发射指令对应的依赖、barrier 与 MIO 等待更重，额外成本超过并行收益。该结论与 CUDA Event 和 NCU 两条证据一致。
- 教学边界如实记录为“第一次能顺着原始证据读懂”，不将其夸大为无提示独立 Profiler 能力；后续通过真实 Kernel 重复使用逐步巩固，不继续堆叠本轮自动建议细节。
- S05 标记本地完成；CURRENT_STATE 的唯一下一入口改为 C02 Gate review。Gate 仍等待 learner 明确确认，C03 未激活；新脚手架与 raw run 尚未 commit/push。

### 远端归档补记

- learner 明确授权提交并推送；S05 文档、脚手架、完整编译产物、CUDA Event 原始样本与 NCU 报告由 `cab81714575bf96c5e0304eae8c8d791da908fbc` 推送到 `origin/learn/phase3`。
- push 后本地 HEAD、remote-tracking ref 与 `git ls-remote` SHA 一致，ahead/behind 为 `0/0`；远端 tree 已核验可读取 CURRENT_STATE、TTGIR、timing stdout 和两份 `.ncu-rep`。
- `.vscode/settings.json` 及两个本地备份未进入提交，继续保留为 learner-owned 本地改动。

## 2026-11-05 · C02 最终 Gate Review 与交接

- 远端 HEAD `4e9139c` 已确认：S04 correctness、S05 编译与 CUDA Event/NCU 全部已归档；没有要求新 GPU 运行或重新改写 raw evidence。
- learner 已在网页端复盘 Program/Tile、二维 stride 与 Mask、跨 CTA Reduction、FA2 `m/l/acc`、TTGIR/PTX/SASS 和 4/8-Warp 性能归因，并完成新形状下的基础偏移计算。
- 该迁移检查中有口头简述和 off-by-one 表达，但未呈现阻塞 Gate 的机制问题；不把回答篇幅当作掌握程度，更不宣称跨周无提示复杂 NCU 调查能力。
- 五项合同（正确性、所有权、编译观察、性能证据、learner 归因）完成；learner 已明确同意结束 C02 并继续，因此 C02 Gate 标记通过。
- C02 历史源码与 runs 保持只读；新建 HANDOFF/Chapter Review，下一阶段只激活 P3-C03 S01 的 Index BlockMax 架构设计。
