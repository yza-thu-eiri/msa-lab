# P3-C03 S04 Selection：独立 Review 与 A4000 正确性记录

日期：2026-11-08（Asia/Shanghai）。Review 分支：`review/p3-c03-s04-selection-20261108`。
被审查基线：`c542a8df7da8223cb324f14fb69299e8efa41c2f`。
范围依据：[S04_CODEX_REVIEW_HANDOFF.md](S04_CODEX_REVIEW_HANDOFF.md)。

## 结论与阶段边界

**未发现当前上游输入合同内需要修复的 Selection Kernel correctness 问题。**
原五个 fixture 按指定顺序及 `all` 回归、S03→S04 两个输入均在 RTX A4000 上通过：
同一份 Midx 的 `block_ids` / `valid_count` 与冻结 P2-C02 Oracle 精确相等，`mismatch_rows=0`。
输入未修改断言全部通过；额外非连续 stride/输出保护区诊断也通过。
M1–M6 核心代码、原五个 case 与 `block_m=16` 均未修改。

**S03 FP32 与 P2 FP16 两种 Index producer 的 Metadata 并非全部相同。**
同一组主场景 Q/K 有 10/4096 行（0.244140625%）跨 producer 的选择发生变化；
对每一份 Midx，各自的 Triton Selection 与 P2 Selection 仍精确一致。
这是已观测的 Index 数值路径差异引起的离散决策变化，不以 Metadata 容差放行。

本次完成独立 correctness review 与证据归档；不是 learner 无辅助掌握证明，
不替代 learner 对本报告及最终 commit 的复核，不关闭 P3-C03。
S05 timing/Profiler、C03 Gate 和后续章节均未执行。

## 工作区保护和环境

- 原工作区 `learn/phase3` / `f41d623` 有未提交的 `.vscode`、课程文档与 S04 文件；保持原样，无 reset、覆盖、stash 或合并。
- fetch 目标分支后使用独立 managed worktree：`/home/ziang/.codex/worktrees/p3-c03-s04-review/msa_lab_seed_v0_2`。
- 在该 worktree 建立同名本地 Review 分支跟踪远端；本次用户明确指定的 Review 分支是例外，不切换原学习分支。
- 先只读比较两处 S04 文件。Review 分支已经是完成的 M1–M6 实现，其区别包括逐行 `winner_valid` 和 Nb sentinel；没有用本地不同版本覆盖它。
- worktree 的 `.venv` 链接到原目录现有环境；未安装依赖。各命令显式 `PYTHONPATH=<review-root>/src`，raw environment 确认实际导入 Review/src。
- 设备：NVIDIA RTX A4000、SM86 `(8,6)`、显存 16376 MiB；`nvidia-smi` 显示 Windows driver 572.16（Linux 工具版本 570.86.16）。
- Python 3.12.13、PyTorch 2.11.0+cu128、Triton 3.6.0、CUDA runtime 12.8，`CUDA_VISIBLE_DEVICES=0`。
- 前置设备快照约 673 MiB 已占用，未观测其他 compute 进程；本次不是隔离性能测量。

## M1–M6 的逻辑与静态检查

| 模块 | 数据流 / 所有权 | Review 判断 |
|---|---|---|
| M1 | Grid `(ceil(N/BLOCK_M), B*Hkv)`；Program 固定 batch/group，生成 Query `[Q]`、候选 Block `[K]`、输出槽位 `[S]` | 坐标与消费者匹配；两张二维表分别是 `[Q,K]`、`[Q,S]` |
| M2 | Local ID、可见数量均沿 Q 变化；最大可见数量归约为标量路径条件 | Local ID 的值虽然是 Block ID，轴仍为 Q。Tile 可以跨数学 Block，无 `block_size % BLOCK_M == 0` 限制 |
| M3 | `[Q,1]` 与 `[1,S]` 比较生成输出 `[Q,S]`；数量 `[Q]` | 所有真实可见候选有限时直接输出连续 ID 与 -1 padding；快速分支源码不加载 Midx、不排序 |
| M4-A | 四个 Midx 元素 stride 组合地址 `[Q,K]`；Q<N、K<Nb 保护 load，其他值为 -inf | 广播和边界正确；future-only 分数由上游提供 -inf，不是靠 load mask 排除 |
| M4-B | 每行 Local ID 与候选列比较，将临时分数升为 +inf | 不向 Midx store，Local 在有限分数合同下首轮必选，且占一份 k_sel 预算 |
| M5 | 沿 K 重复 argmax，按轮次填 S；逐行无效轮次记 Nb，沿 S 整数升序并转 -1 | left-tie 规则与 Reference stable sort 一致；不混淆候选列与结果槽位，`k_sel=3` 的物理 S=4 不产生额外选择 |
| M6 | IDs 按四轴 stride 写回 `[Q,S]`，count 按三轴 stride 写回 `[Q]` | IDs 同时 mask Q<N、S<k_sel；count mask Q<N。不同 Program 的真实输出所有权不重叠 |

本机源码签名已核对，实际 GPU 编译也成功：
`tl.argmax(input, axis, tie_break_left=True, keep_dims=False)`、
`tl.sort(x, dim=None, descending=False)`、`tl.full(shape, value, dtype)`。
沿 K 的 argmax 是选谁，沿 S 的整数 sort 是安排输出顺序；两者不能互换。

### 无效 Winner 合同

M5 保留 handoff 指定的 `winner_valid = slot < visible_block_counts`。
它依赖 causal BlockMax 上游：**真实可见 Block 分数有限，future-only 为 -inf**。
在此前提下，逐轮排除选中列后，第 t 轮有有效候选当且仅当 t 小于该行可见数量。
候选耗尽时 argmax 仍返回索引，但 `winner_valid=False` 将其记录为 Nb，避免重复有效 ID。
`counts=min(visible_block_counts,k_sel)` 与该合同一致。

此策略没有被替换成 tile/block 整除约束，也没有新增一个选择算法。
不承诺含 NaN、可见非 Local 分数为 -inf 或 +inf 的任意外部 Midx 与 Oracle 等价；
特别是“可见位置内有 -inf 空洞”会打破用可见数量判断有效性的前提。
这属于输入合同边界，本次不修改冻结 Reference，也不偷偷放宽测试。

无效 Query 尾行可能参与路径归约及临时 Local mask；M6 不写这些行。
尾行使某些 Program 多走常规分支是可能的，属于待 S05 测量的额外工作，
本次不为了消除它改变 learner 机制。没有 sanitizer 或逐指令 HBM 采样证据。

## 实际运行证据

以下命令均从 Review worktree root 经薄 wrapper 执行：

```bash
bash runs/p3_c03_selection_learner/run_experiment.sh --case fast_only
bash runs/p3_c03_selection_learner/run_experiment.sh --case tail
bash runs/p3_c03_selection_learner/run_experiment.sh --case tie
bash runs/p3_c03_selection_learner/run_experiment.sh --case small_margin
bash runs/p3_c03_selection_learner/run_experiment.sh --case main
bash runs/p3_c03_selection_learner/run_experiment.sh --case all
bash runs/p3_c03_selection_learner/run_experiment.sh --source index --case main
bash runs/p3_c03_selection_learner/run_experiment.sh --source index --case fast_only
```

wrapper 内实际命令是 `.venv/bin/python -u runs/p3_c03_selection_learner/selection_experiment.py ...`。
每次目录含 command、environment、设备快照、两份源码快照、完整 stdout/stderr、exit code。

| 顺序 | 输入 / 来源 | 实际 exit | mismatch_rows | Raw stdout/stderr |
|---|---|---:|---|---|
| 1 | fast_only / fixture | 0 | 0 | [201714_WOT1ZL](20261108_201714_WOT1ZL/stdout_stderr.log) |
| 2 | tail / fixture | 0 | 0 | [201916_8LYDgQ](20261108_201916_8LYDgQ/stdout_stderr.log) |
| 3 | tie / fixture | 0 | 0 | [201919_s2jPQj](20261108_201919_s2jPQj/stdout_stderr.log) |
| 4 | small_margin / fixture | 0 | 0 | [201921_787Xsb](20261108_201921_787Xsb/stdout_stderr.log) |
| 5 | main / fixture | 0 | 0 | [201924_BzKnzo](20261108_201924_BzKnzo/stdout_stderr.log) |
| 6 | all / fixture | 0 | 五个 case 各为 0 | [201926_3Oo4MZ](20261108_201926_3Oo4MZ/stdout_stderr.log) |
| 7 | main / S03 Index | 0 | 0 | [201944_FkQl8z](20261108_201944_FkQl8z/stdout_stderr.log) |
| 8 | fast_only / S03 Index | 0 | 0 | [201946_LJyHQZ](20261108_201946_LJyHQZ/stdout_stderr.log) |

原始 case 未改：main `(B,N,Hkv,block_size,k_sel)=(1,1024,4,64,8)`；
fast_only `(1,9,2,4,3)`；tail `(2,53,3,10,3)`；tie/small_margin `(1,29,2,4,3)`。
每个 case 的 BLOCK_M 均为16；断言检查全部 batch/group/Query，日志仅打印部分行样本。
`all` 的内部顺序沿原 CASES 定义为 main→fast_only→tail→tie→small_margin，未修改。
原五个单项共比较4548行，all再次比较4548行；联合路径比较4096+18行。

覆盖：快速/常规路径、early Query 选不满、Local 分数刻意设为 -100 仍必选、
相同分数的小ID优先、FP32 相邻分数差 `2^-20`、Nb 非2幂、k_sel非2幂、
Query/sequence tail、跨数学 Block、B/Hkv 变化及原始 Midx 未修改。
示例：tail 的 q16..19 只有2个可见 Block，仍与 q30..31 共处常规 Program，输出 count=2 和 -1 padding 正确。

首次编译出现 `_POSIX_C_SOURCE` 重定义 warning，已在 raw stderr 中保留；exit 0，未通过改算法或环境屏蔽。
没有编译/运行失败需要修复，因此没有虚构“失败→修复”案例。

## 定向诊断：stride、保护区及 Index 数值差异

脚本、实际命令和完整结果：
[review_diagnostics_20261108](review_diagnostics_20261108/diagnostic.py)、
[raw stdout/stderr](review_diagnostics_20261108/stdout_stderr.log)。
该脚本只调用同一 Selection/S03 Kernel，不提供第二套实现。

### 非连续输入与输出

沿用 tail 的几何，在更大 backing storage 上切出所有轴有间隔、非零起点的视图，直接调用现有 Kernel：

| Tensor | shape | 元素 stride | storage offset |
|---|---|---|---:|
| Midx | `[2,53,3,6]` | `(16536,156,26,2)` | 1 |
| IDs | `[2,53,3,3]` | `(8904,84,14,2)` | 1 |
| count | `[2,53,3]` | `(1484,14,2)` | 1 |

结果：`strided_mismatch_rows=0`，IDs/count 视图外保护区均保持 -777，整个输入 backing 未修改。
这为当前非连续 stride 和 store 边界提供真实证据，但不等于 sanitizer 或所有 stride 几何的穷举证明。

### 同一 Q/K 的跨 producer 比较

主场景：B=1、N=1024、Hkv=4、didx=32、block_size=BLOCK_K=64、k_sel=8，seed=20261108。
S03 输出 FP32，P2 Index 输出 FP16；最大有限绝对差为 `0.0007759332656860352`，
future-only 的 -inf 分布一致，S03 输出无 NaN。

对 S03 FP32 Midx 和 P2 FP16 Midx 分别运行 Triton Selection 与冻结 Selection，
两次 `same_midx_selection mismatch_rows` 都为0。
但两种 producer 的 canonical IDs 有10/4096行发生变化，全部变化行完整分数与 IDs 已原样打印。

第一行 `(b,q,g)=(0,602,2)`：

| 候选 | S03 FP32 分数 | P2 FP16 分数 |
|---|---:|---:|
| Block 3 | 0.4687492847442627 | 0.468994140625 |
| Block 4 | 0.46889013051986694 | 0.468994140625 |

Local 为 Block9；非Local最后一个名额在3/4之间。
S03 选择4；P2 中3/4同分，按小ID优先选择3。
因此同一 Midx 的 Selection correctness 成立，不意味着两种 Index 数值路径端到端 bitwise parity。
这里没有证明“仅一次最终 cast”是所有差异的唯一原因；两条 producer 本身的计算/舍入路径不同。
未改 dtype、容差、tie policy 或预算来抹去这些变化；后续保留为 joint-path 数值边界。

## 修改与修复记录

- Selection 源文件相对被审查基线 **零修改**；M1–M6、轴说明、原五个 fixture 全部保留。
- 冻结 P2 Selection/Index、其他 Reference、S03 源文件相对基线 diff 为空。
- 新增 `run_experiment.sh` 及本次 raw runs，填补本分支缺少原始日志入口的问题。
- 新增定向诊断脚本与结果、本报告，更新当前 C03 planning 三文件保存本轮证据。
- `.venv` 仅为未跟踪的环境链接，不提交；不修改原 learner checkout。
- `py_compile`、wrapper `bash -n`、新增源码/文档的 staged whitespace check 均 exit0。包含全部 raw 的 staged `diff --check` 为 exit2：原样源码快照、nvidia-smi 和命令记录含行尾空格；未为了格式检查清洗证据。详见定向诊断的 static_checks.log。
- 全部实际 GPU 命令见上；不存在需要作出的核心 correctness patch。

## Learner 的轴语义短板与后续恢复方式

以下依据本会话中的真实提问和实现迭代，不把本次助手代跑记为 learner 独立掌握：

1. **把值的类型与其变化轴混淆。** Local ID 的值是 Block编号，但向量 shape 为 `[Q]`；
   winner ID 也是 Block编号，也沿 Q 变化；candidate ID 才沿 K 变化。
2. **候选 Block K 与输出槽位 S 容易混淆。** 两者长度偶然相等时会掩盖错误；
   `k_sel` 是真实预算，`BLOCK_SEL` 是物理宽度，不能用后者替代预算判断。
3. **广播缺少逐位置规则作为起点。** 先说明结果位置 `(q,k)` 或 `(q,s)` 的含义，
   再判断逐行信息需要 `[Q,1]`、逐列信息需要 `[1,K]` / `[1,S]`，避免先猜 None 放哪里。
4. **归约/逐轮状态的对象不够稳定。** ArgMax 沿 K 得到 `[Q]` 的获胜ID；
   记录动作沿 S；排除动作回到 K；最终排序又沿 S。几次切换需要显式说明消费者。
5. **从自然语言到完整 Kernel 的跨度过大。** 在逐位置规则、输入输出shape、状态更新未写清前，
   同时处理API、padding、stride/store会增加负担；此前助手越界重写也打断了 learner 的设计 ownership。

下一自然消费者可在 S05 或 C04 做一次小型轴迁移练习：
由 learner 对一个 Q/K/S 长度各不同的 mask 说明“值是什么、沿哪条轴变化、shape是什么”，
再自行写一段广播/归约并检查原始输出。无需新开完整章节，也不额外设置本轮 Gate。

阶段总结：保留透明 P2 Oracle、用同一 Midx 隔离离散选择，已取得这一实现的 A4000 correctness 证据；
跨 Index 精度差异另行归因。重复 argmax 的候选扫描、临时状态、Midx 写读及Launch成本尚未测量。
下一步是 learner 复核本报告/最终SHA，然后按现有课程进入 S05 成本与Profiler，不直接跳到C04或关闭C03。
