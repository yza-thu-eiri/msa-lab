# P3-C04 S05 · Stage B N8192/Ksel8 独立进程资源/正确性 Smoke Review（2026-11-13）

> **Smoke PASS，准许下一轮 N8192/K8 正式 Benchmark；本 Review 不包含任何 N8192 性能样本，不代表任何性能或 Chapter Gate PASS。**
>
> 证据目录 `runs/p3_c04_s05_performance/stage_a_20261113_230843_isolated_EiBYHg/`，执行源码 `32763a3066c47134587540b88dafcfb9eb3c6abb`。本次该分支新增 36 份证据文件，均位于这一个 run dir；Reviewer核对完整 manifest、correctness、child exit、stdout、环境及6份关键源码快照与执行 Git blob 的一致性。Reviewer未在A4000上重跑。

## 一、Smoke 执行合同与真实结果

- 原始命令 `--n 8192 --k-sel 8 --objects index,selection,main,joint,dense --smoke-only`。外层 `exit_code=0`，5个独立子进程（index/selection/main/joint/dense）`returncode=0`，`suite_status=PASS`，全部写入独立的 `correctness.json`、`manifest.json`。
- 实际各进程创建固定Seed、N8192配置的Tensor；分别运行必要的Index/Selection/Main或Dense、对应selected-row/reference正确性检查，并执行/核对Graph Capture、Sentinel、固定输出地址复用；Graph逻辑调用数=1，节点数Index1/Selection1/Main1/Joint3/Dense1，均PASS。
- **无正式计时**：Manifest明确 `smoke_only=true`、`prewarm_seconds=0`、`rounds=0`、`samples_per_round=0`；没有raw_samples.csv或summary时延数据，不允许推断 N8192 吞吐、延迟、相对加速。即便Smoke阶段为检查调用了各对象，也不等于做了10秒自预热或3×20样本。
- 正确性边界：Index q=0/4096/8191 × hkv0/3 的6条独立BlockMax selected-row对照；Selection全张量metadata invariants（合法index/causal/local/排序/padding）+6条独立选块行检查；Main/Joint另有9条O/LSE selected-row检查；Dense有9条causal GQA selected-row检查，全部PASS。**N8192 未对全部 Selection rows 做Frozen Reference full parity，也未逐token比对所有 O；它是有界Smoke正确性**。

## 二、各对象Graph Capture后的资源快照

`torch_peak_reserved_bytes` 反映该子进程PyTorch allocator的截至记录时刻的峰值Reserved，**不是GPU整卡实际使用峰值；不可与另一个进程相加**。

| Object | Graph nodes | Torch peak reserved | GPU free after capture |
|---|---:|---:|---:|
| Index | 1 | 184 MiB | ~14.66 GiB |
| Selection | 1 | 170 MiB | ~14.68 GiB |
| Main | 1 | 186 MiB | ~14.66 GiB |
| Joint | 3 | 186 MiB | ~14.66 GiB |
| Dense | 1 | 286 MiB | ~14.59 GiB |

A4000 CUDA可见总显存约16GiB（`17170956288 bytes`）。GPU在本次Smoke前处于P8/约29°C，之后P0/约33°C，进程均已退出；这些是外层瞬态快照，不是后续10秒负载的温度/功耗预测。N8192 Index Midx FP32 `[1,8192,4,512]` 约64MiB，静态Index Grid约262144 CTAs；此次已实际通过真实Kernel运行/Graph Capture。

## 三、稀疏度与解释边界

- N8192/K8 Main/Joint `effective_support_density=0.029201757162809372`（2.920% causal denominator）；全因果Token对分母134234112，实际支持3919872，max有效Token/Query=128。
- 对比N1024/K8的22.15%、N4096/K8的5.80%，固定Ksel下随N增加，稀疏Main相对Dense的算量节省潜力继续增加；**Index仍需全范围搜索，端到端性能是否胜出完全未知，必须正式计时**。
- Smoke不测模型质量；Dense与Sparse支持集数学不同，不能作为等语义Kernel的精确加速证明。

## 四、Review决策和下一唯一命令

本轮**N8192/K8 Smoke 功能、Correctness、Graph/资源合同 PASS**；未发现资源容量不足、Graph失败或原生崩溃。可以启动唯一一次 `N8192/K8` 五对象独立进程正式Benchmark，不需要额外Smoke或强制跨运行重复：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 8 \
  --objects index,selection,main,joint,dense \
  --acknowledge-large-n
```

该命令**没有**`--smoke-only`，将按原Harness实际执行各对象自身10秒Graph预热和3轮×20条GPU Event样本，生成300条原始样本后自动归档；若失败保留现场，不自动降参或重复。之后Review本配置的性能/波动及资源，再决定N8192/K32单独Smoke。Stage C与C04 Chapter Gate仍待完成。
