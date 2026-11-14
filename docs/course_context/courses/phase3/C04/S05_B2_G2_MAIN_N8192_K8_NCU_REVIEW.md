# P3-C04 S05 · Stage B2 G2 Main N8192/K8 NCU Evidence Review

## 结论

`PASS_FOR_ARCHIVE / EVIDENCE_READY_FOR_LEARNER_ANALYSIS`

本结论只说明第一项 G2 代表性采集的原始现场完整、报告可读、目标身份与定向指标合同通过人工回读。它不等于六项 G2 全部完成，不构成瓶颈归因、Kernel 优化结论、Stage C/S05 Gate 或 C04 Chapter Gate 通过。

## 执行身份

- Run：`b2-20261114T070115.683073Z-ncu-n8192-k8-main-default-deeeda8c`
- 执行 Git：`e16d959c1e47948dfb22ce9971ab9fc3ea31d767`
- GPU：NVIDIA RTX A4000，CC 8.6
- 工具：Nsight Compute 2025.1.1；Python 3.12.13；PyTorch 2.11.0+cu128；Triton 3.6.0
- 固定对象：Main，N8192/Ksel8；Index 与 Selection producer 在 profiler range 外
- Kernel filter：`regex:.*sparse_main_forward_kernel.*`
- 实际命中：唯一 data row，`sparse_main_forward_kernel`
- 子进程 exit code：0；validator：PASS；现场完整：true

六份 source identity 的 size/SHA-256 均与执行 checkout 当前文件一致，相关源码没有工作区修改。Run 内 validator 清单中的 14 个文件 size/SHA-256 全部复核一致。

## 四层报告验收

| 层级 | 结果 | 证据 |
|---|---|---|
| 文件存在 | PASS | 原生 `report.ncu-rep` 210,282 bytes，位于安全合同 1 KiB–2 GiB 范围内 |
| 报告可读取 | PASS | NCU raw CSV/details 两次 import return code 均为 0；CSV 含 1 个 data row、663 个指标列 |
| 目标身份已验证 | PASS（人工回读） | stdout、details、CSV 与 readback 均只出现 `sparse_main_forward_kernel`；Grid `(32768,1,1)`、Block `(128,1,1)` |
| 关键指标已验证 | PASS（本次定向 Profile 范围） | 八个请求 Section 全部观察到、无 missing section、实际 replay pass=17；抽查 Launch/Occupancy/Compute/Memory/Instruction 字段均非空 |

机器生成的 `validation.json` 仍把后两层保守保留为 `NOT_VERIFIED`，因为当前 validator 不负责最终人工身份/指标签字；本 Review 是独立回读记录，不改写 raw validation。

## Section 与 Replay 合同

八个固定 Section 均完整出现：

```text
LaunchStats
Occupancy
SchedulerStats
WarpStateStats
InstructionStats
ComputeWorkloadAnalysis
MemoryWorkloadAnalysis
SpeedOfLight
```

NCU stdout 与 raw CSV 均记录实际 replay pass 为 **17**。`missing_sections=[]`、`metric_reduction_warnings=[]`、`silent_metric_reduction_detected=false`。

`details.txt` 另有一条工具规则提示：可选的 `smsp__pcsamp_sample_count` 未采集，若额外采集可让规则给出更多 guidance。它不属于本轮八个 Section 的必需验收字段，没有导致已请求 Section 或现有指标缺失；仍原样保留为报告 caveat，不能写成“报告无任何 warning”。

## 只读指标索引

以下仅用于证明字段非空和为 learner 后续打开 raw report 提供索引，不在本 Review 中完成性能归因：

| 原始字段/面板 | 值 |
|---|---:|
| `profiler__replayer_passes` | 17 passes |
| NCU `Duration` / `gpu__time_duration.sum` | 3.519136 ms |
| Registers Per Thread | 64 register/thread |
| Dynamic Shared Memory Per Block | 10.752 KiB/block |
| Grid / Block Size | 32768 blocks / 128 threads |
| Theoretical / Achieved Occupancy | 66.67% / 65.95% |
| Achieved Active Warps Per SM | 31.653614 warps |
| Compute (SM) Throughput | 74.156324% |
| Memory Throughput (`Mem Busy`) | 63.985635% |
| DRAM throughput | 71.613469 Gbyte/s |
| L2 sector hit rate | 79.860243% |
| Executed Instructions | 285,965,312 instructions |

## 测量边界

- NCU 使用 kernel replay、`--cache-control all` 与 base clock control；3.519 ms 是 profiler 条件下的 replay duration，不是既有 Stage B Hot CUDA Graph GPU Event latency，不能直接拿它与 Main 约 1.839 ms 做速度回归判断。
- 本轮只捕获 Main；Index/Selection producer 明确在 profiler range 外，因此不能从该报告推断 Full Joint 的端到端瓶颈。
- Section 汇总与 NCU 规则建议是诊断入口，不自动给出唯一因果结论。learner 后续仍应从 raw `.ncu-rep`、CSV/details 与源码自行选择第一条调查问题。
- 本轮没有运行第二个 G2 task，没有修改 learner-owned Kernel、Frozen Reference、历史 raw evidence 或 `CURRENT_STATE.md`。
