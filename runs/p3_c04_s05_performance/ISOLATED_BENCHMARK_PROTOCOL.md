# P3-C04 S05 · 单配置、单对象进程、可复用 Benchmark Harness

> **当前状态：已写入 Git，未经过本轮 A4000 GPU 执行验收。** 不把脚本运行成功等同于性能 Gate PASS；不自动重复整个 Suite，也不自动执行六组配置。历史 18-unit Stage A 和 ABBA 脚本仍保留但不再是默认入口。

## 1. 本地唯一入口

首次 `git pull --ff-only origin learn/phase3` 后，每次只运行**一个显式配置**：

```bash
# 默认 B0，N4096/K8，测 Main/Dense/Joint
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh

# Stage B：指定 N/Ksel，并额外独立测 Index/Selection
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 1024 --k-sel 8 --objects index,selection,main,joint,dense

# Ksel32 也是相同代码、相同计时协议
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 4096 --k-sel 32 --objects index,selection,main,joint,dense

# N8192 必须先单独 smoke；此命令只做正确性、编译、Graph、资源记录，不计时
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 8 --objects index,selection,main,joint,dense --smoke-only

# 只有 learner 人工审查 Smoke 后，显式授权 N8192 正式计时
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 8 --objects index,selection,main,joint,dense --acknowledge-large-n
```

Shell 接口默认 case 为 `isolated`，也兼容历史显式 `n4096_isolated` 作为旧别名。实际 N/Ksel 在命令、`manifest.json`、原始数据中记录，实验目录以唯一本次 run id 隔离。

## 2. 统一实验合同——每个对象的完整生命周期

父进程仅负责调度，不 import torch 或初始化 CUDA。每个对象独立启动自己的 Python/CUDA Context，进程退出后下一个对象才启动。

| 阶段 | 做什么 | 不做什么 |
|---|---|---|
| Code gate | pre-pull、固定 `learn/phase3`、检查关键源码 clean、`bash -n`/`py_compile` | 不自动改源码、不清理 `.vscode` 和旧 S04 |
| Fixture | 同一 seed、FP16 Q/K/V、合法 Index 输入；根据 N/Ksel 参数化 Midx/metadata | 不从另一个进程复制 Graph 或状态 |
| Correctness | Index 独立 selected-row BlockMax；Selection 小 N 全 Frozen canonical，大 N selected-row；Main O/LSE 9-row；Dense causal GQA 9-row | **N8192 不跑全量 N×N Python Reference**，也不放宽容差 |
| Graph capture | 只捕获本对象：Index / Selection / Main / Joint(3 kernels) / Dense；检查实际节点数与 sentinel overwrite | 不在 Event 内 capture/compile |
| Warmup | 只对该对象的 Graph 连续执行默认 10s，每 32 launch 同步；每轮另有10次 Graph warmup | 不做其他对象预热，不混入 Cache Eviction、Rotating |
| Timing | 3轮×20个 Event 样本，每样本10次 **single-call Graph Replay**，耗时除以10 | 不把摊销时间说成单次独立请求时延 |
| Archive | Raw CSV/JSON、P10/Median/P90、Round 中位数、每轮 GPU 状态、源码快照/hash、实际退出码 | 不用全样本 pooled 比值自动宣布加速 |

五个对象的严格计时边界：
- `index`：仅 Index，Midx 预分配。
- `selection`：Index 在**计时前**生成 Midx；仅 Selection Graph 计时。
- `main`：Index/Selection 在**计时前**生成合法 Metadata；仅 Sparse Main Graph 计时。
- `joint`：Graph 内部真实连续 Index→Selection→Sparse Main，**端到端主指标**。
- `dense`：Flash-only GQA SDPA Graph；Dense API 只输出 O，Sparse 还写 LSE；两者数学 Support 不同，仅作相同几何的计算成本比较。

**不要将 Index、Selection、Main 三个分离进程的中位数机械相加作为 Joint。** 也不要把 Graph repeated-replay 摊销计时冒充在线请求延迟。

## 3. 单次配置完成的判定

- 代码/Correctness/Graph/输出和 Exit 全部 PASS，三轮内部不出现大幅异常跳变、设备状态没有不可解释漂移：**本配置可接受为探索性基线，继续下一个配置**；不强制 B0-R 跨运行重复。
- 某个对象异常：只定位该对象；不自动重复整套 B0，也不强制重新做其他对象。
- Dense 与 Joint 只有 1–3% 差异且接近实验波动：写“本次无法可靠区分”；除非要对外证明这个小差别才另做独立复核/交叉比较。
- 意外大幅优势、异常的 GPU resource/compile、首次 exit139 重现：保存完整证据，人工审查后再决定下一步，禁止自动重试。

状态字段 `EXECUTION_PASS_PERFORMANCE_UNREVIEWED` 仅证明程序结束和记录写出，不代表性能稳定已获审查。

## 4. N8192 Smoke-only 的意义

N8192 当前 `Midx [1,8192,4,512]` 为 64MiB FP32；Index Grid 约 262144 CTAs、Selection BLOCK_NB=512，Ksel32 还需要验证编译与执行资源。

`--smoke-only` 会逐对象运行 Fixture、Correctness（有限 row 检查）、Graph Capture 与实际节点/sentinel 检查，记录分配后的显存资源，**不执行 10s prewarm 或正式 GPU Event 计时**。运行结束状态为 `SMOKE_PASS_PERFORMANCE_UNREVIEWED`，由 learner 审查后，再用 `--acknowledge-large-n` 明确运行计时版本。此开关不是自动检测“以前有过 PASS”。

## 5. Git 归档边界

一条 Shell 做运行前 pull、protected source clean check、static syntax check、**CPU-only `--plan-only` 验证 CLI/配置/N8192 放行条件（不产生 CUDA Context 或 run dir）**、启动 one-config Suite、记录环境/命令/raw evidence/失败现场、运行后 pull，`git commit --only` 本次 run 目录，push/fetch 核验。不会自动提交本地 `.vscode`、S04 untracked 或 Kernel/Reference 修改。Git/权限错误时停止上传，现场留在本地。

**Stage B 是逐配置执行同一个 harness，不是六组自动循环；Stage C 的 NCU/PTX 独立于正式 Benchmark。**
