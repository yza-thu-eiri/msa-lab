# P3-C02 S05 编译资源与 4/8-Warp 性能证据计划

## 目标

以已通过 S04 correctness 的 learner-owned Dense FA2 Forward 为唯一 Kernel，保留已有 4/8-Warp 编译产物；在不修改 Kernel body 的前提下，先验证大输入 4/8-Warp O/LSE correctness，再以预热、预分配和 CUDA Event 原始样本完成受控计时。learner 后续明确授权一次定向 NCU 归因扩展；仍不调整 Tile/精度/算法、不启动 C03，不 commit/push。

## 当前阶段

4-Warp 和 8-Warp 编译资源、大输入 correctness/CUDA Event 与定向 NCU 原始证据均已保留。learner 已完成第一次引导式原始证据阅读与机制归因；当前停止于 C02 Gate review 前。

## 阶段

1. [complete] 恢复分支/工作区/课程/planning 上下文，保留 learner-owned Kernel、既有改动和 raw runs。
2. [complete] 采集并阅读小输入 4/8-Warp 编译资源证据；确认 8-Warp 编译成功且未 Launch Kernel。
3. [complete] 新建独立 S05 性能观测脚手架：大输入 correctness、预热、交错 4/8-Warp CUDA Event 样本与 raw logging。
4. [complete] 运行大输入 4/8-Warp correctness；两种配置 O/LSE 均与 FP32 PyTorch Reference 对齐，且彼此输出逐元素相同。
5. [complete] correctness 通过后执行 CUDA Event timing，保存 50 组/配置原始样本、环境、同步/测量边界和退出码。
6. [complete] 对照编译资源、计时和已获授权的定向 NCU 证据，由 learner 阅读原始产物并完成第一次引导式机制归因。
7. [pending learner confirmation] 按章节合同进行 C02 Gate review；不自动关闭 Gate 或启动 C03。

## 关键边界

- S01–S03 已完成且原始证据只读，不重复运行或改写。
- S04 按现有 correctness evidence 收口；S05 已取得编译、资源、受控性能和定向 NCU 证据并完成引导式归因，Gate 尚未由 learner 确认。
- learner-owned Kernel 保持原样；S05 只新增独立 Host 观测脚手架与 raw run。
- 本轮只运行获授权的 correctness/CUDA Event 与定向 NCU 对照，不修改 Tile/算法/精度，不扩展为参数搜索。
- 已含 learner 编辑的 `online_lse_kernel` 原样保留，不删除、重写或冒充已验证实现。
- `CURRENT_STATE.md` 是唯一动态状态真源；chapter planning 保存本次决策与执行轨迹。
- 未经本轮额外授权，不 commit/push。

## 决策记录

| 决策 | 理由 |
|---|---|
| S04 correctness 可收口 | 基线、5 形状回归和 late-max 重标定 fixture 均有原始日志、exit 0、O/LSE 与独立 Reference 对齐。 |
| 不把 S04 通过外推为 S05/Gate | 当前没有 S04 的真实 TTGIR/PTX、资源信息、GPU timing 或受控 tile/warp 对比。 |
| 编码问题按层记录 | stride/shape/broadcast/online 公式属于需要保持的机制链；Triton 语法、命名摩擦和 Host 打印不冒充算法失败。 |
| S05 从“证据设计”开始 | 下一步先确定 baseline 编译/计时捕获合同，再由 learner 运行；本轮不实际采集。 |

## 错误记录

| 错误 | 尝试 | 处理 |
|---|---:|---|
| `CURRENT_STATE` 仍称 S03 未 commit/push | 1 | 以已推送提交 `d50235a` 和干净同步工作区为准，本轮文档中修正，不重做 S03。 |
| 同一 `apply_patch` 同时 delete/add planning 路径被拒绝 | 1 | 未产生文件改动；改用单次 `Update File` 整段更新。 |
| Codex 添加 late-max Host fixture 时写出无效 f-string 表达式 | 1 | `py_compile` 捕获，改为先计算概率质量 Tensor 再格式化；这是 Codex/Host 错误，不归因 learner，也未进入 GPU raw run。 |

---

## 2026-11-04 · S05 evidence contract 与第一轮实验准备

### 目标

保持 S04 learner-owned Kernel 与三组 raw run 只读，以已验证的 Dense FA2 baseline 为锚点，准备一个独立的 S05 观测脚手架。第一轮只让 learner 亲自采集 4-Warp baseline 的完整 TTGIR/PTX、Triton 3.6.0 实际可获取的编译元信息，以及寄存器、Shared Memory、Spill 的编译证据；不运行 GPU、不提前进行 4/8-Warp 性能对照。

### 当前阶段

1. [complete] 核对本地分支、远端提交 `98f0c3e`、既有 `.vscode` 改动与课程上下文；确认 HEAD/remote 一致且 learner-owned 文件可安全只读。
2. [complete] 检查本地 Triton 3.6.0 的真实编译对象、IR/metadata/resource 接口与已有 run 采集模式，不假设其他版本 API。
3. [complete] 最小更新 CURRENT_STATE、TASK、findings/progress，修正 S04 远端归档状态并本地化 S05 evidence contract。
4. [complete] 创建独立 S05 编译/资源采集脚手架和 raw-run wrapper；没有复制或修改 S04 Kernel 核心。
5. [complete] 完成 `py_compile`、shell parse、接口源码审计和 diff 边界检查；未触发 CUDA 编译、JIT 或 Kernel Launch。
6. [complete] 准备唯一运行命令、预期原始文件及每份证据问题；停止等待 learner 运行。

### 第一轮证据合同

- correctness/编译输入固定为 `Q[32,64]`、`K[70,64]`、`V[70,32]`、`BLOCK_QO_ROWS=16`、`BLOCK_KV_ROWS=32`、`BLOCK_QK_COLS=64`、`BLOCK_VO_COLS=32`、`num_warps=4`。
- 保存完整 TTGIR、PTX 与编译对象可用的 metadata；资源字段缺失时原样记录 `unavailable`，不根据源码猜测。
- 若本机可用工具能从编译产物获得寄存器、Shared Memory 与 Spill，保存完整工具 stdout/stderr；若只能获得 PTX/metadata，则明确它们不等于最终 SASS 或最终资源使用。
- 第一轮不计时、不运行 8 Warp、不启动 Profiler；性能阶段后续使用单独的大输入和独立 raw run。
- learner 先阅读原始文件并提出观察，Codex 再帮助解释；不自动摘要替代原文。

### 边界

- 不修改 `runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py` 或既有 raw run。
- 不触碰 `.vscode/settings.json` 和两个本地备份。
- `S04=completed`、`S05=not yet measured`、`C02 Gate=open`。
- 未经明确授权，不 commit/push。
