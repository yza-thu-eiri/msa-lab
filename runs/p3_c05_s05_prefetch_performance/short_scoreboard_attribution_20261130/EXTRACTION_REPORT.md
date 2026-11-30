# P3-C05 Short Scoreboard Producer Attribution 离线提取报告

日期：2026-11-30

范围：只读既有 `.ncu-rep`，未启动 Kernel，未重新 profiling，未修改原始报告或 learner-owned Kernel。

## 结论

**本机未成功提取真实的 `Attributed Stalls — Short Scoreboard` Producer Attribution。**

这不是“数据为 0”，而是当前受支持接口中**不存在该 Producer Attribution 字段**：

- 本机唯一 NCU 安装是 `2025.1.1.0 (build 35528883)`；
- NCU CLI `--import --page source --print-source sass --csv` 只导出了 consumer
  `Warp Stall Sampling` 及逐 stall reason 数据；
- 官方 `ncu_report` Python Report Interface 能读到每份报告的 1 个 range、1 个 action、
  1193 个 metric，但 1193 个名字中没有任何 `Attributed Stalls` metric；
- 本机 2025.1.1 的 `IAction` 只公开 metric、SASS/PTX/source correlation 等接口，
  没有 GUI scoreboard dependency attribution 接口；
- NVIDIA 2025.2 release notes 才记录 Source 页加入 SASS scoreboard dependencies，
  2025.3 又加入 instruction mix / scoreboard dependencies table。当前 NVIDIA 文档把
  `Attributed Stalls` 定义为“将 long/short scoreboard 的 not-issued warp stall samples
  归因到 scoreboard producer location”的 GUI 派生列；它不是本报告中的普通采集 metric。

因此，本轮没有把 consumer sampling、简单前序寄存器搜索或自制 dependency heuristic
冒充 Producer Attribution，也没有生成空的/伪造的 Producer CSV、Top 20 或聚合对比表。

## 输入身份

| Variant | 原始报告 | SHA-256 |
| --- | --- | --- |
| High | `ncu_20261129T074808Z_fyf2xZgy/n4096_c8_high.ncu-rep` | `c4bb7a415d3219b9b20a9d4af32ec08ceae6cd949a2d81c8a1e04a21ddcc437d` |
| K-only | `ncu_20261129T074808Z_fyf2xZgy/n4096_c8_k_only.ncu-rep` | `03a6efb59357091bae407f38c07a40bab630b07b949e0136cd4cad27398ed65b` |

脚本运行前后读取到的 SHA-256 相同；原始报告未被写入。

## 实际检查的方法与接口

### NCU CLI

版本：

```text
NVIDIA (R) Nsight Compute Command Line Profiler
Version 2025.1.1.0 (build 35528883) (public-release)
```

实际导入命令：

```bash
ncu \
  --import runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_high.ncu-rep \
  --page source \
  --print-source sass \
  --csv \
  --print-units base
```

表头包含 `Warp Stall Sampling (All Samples)`、
`Warp Stall Sampling (Not-issued Samples)`、`stall_short_sb` 和
`stall_short_sb (Not Issued)`；不含 `Attributed Stalls`。K-only 得到相同字段集合。

### 官方 Python Report Interface

模块：

```text
/home/ziang/.local/opt/nvidia/nsight-compute-2025.1.1/extras/python/ncu_report.py
```

复现审计与 consumer 辅助导出：

```bash
.venv/bin/python \
  runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/extract_short_scoreboard.py \
  audit \
  --high runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_high.ncu-rep \
  --k-only runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_k_only.ncu-rep \
  --output-dir runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130
```

完整 2386 行 metric inventory（1193 × 2）已保存。公开接口中 Producer
Attribution 候选数为 `0`。

### GUI 可用性

本机 2025.1.1 `ncu-ui` 不能作为替代导出路径：当前 session 没有 `DISPLAY` / Wayland，
且 UI 启动器因缺少 `libOpenGL.so.0` 退出 127。即使补齐图形依赖，2025.1.1 仍早于
NVIDIA 记录加入 SASS scoreboard dependencies 的 2025.2 版本。

## 指标口径与已核验 consumer 数据

Producer 目标口径应为：

```text
Attributed Stalls — Short Scoreboard
= short-scoreboard not-issued warp stall samples attributed to producer SASS location
```

当前报告公开的 consumer 口径为：

```text
smsp__pcsamp_warps_issue_stalled_short_scoreboard
smsp__pcsamp_warps_issue_stalled_short_scoreboard_not_issued
```

`ncu_report` 返回单位 `warp`；语义是 sampled warp count，不是 cycle、instruction count
或 wall time。All 与 Not-issued 可能来自不同 profiling pass，不能假定逐 PC 严格相关。

| 检查项 | High | K-only |
| --- | ---: | ---: |
| Short SB All Samples 总量 | 4484 | 6595 |
| All Samples instance 求和 | 4484 | 6595 |
| All Samples 非零 consumer PC | 53 | 76 |
| Short SB Not-issued Samples 总量 | 2526 | 3071 |
| Not-issued instance 求和 | 2526 | 3071 |
| Not-issued 非零 consumer PC | 50 | 72 |
| All / Not-issued 非零 PC 并集 | 53 | 76 |

这些总量与任务给定的 consumer 辅助校验值完全一致。逐 PC 数据保存在两个明确标注为
`consumer` 的 CSV 中，不作为 Producer 结果。

## Producer 分类对比表

真实 Producer Attribution 尚未取得，所以以下各项均不可计算。`N/A` 不代表零。

| Producer Opcode | High | K-only | Absolute Delta | Relative Delta | High Share | K-only Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LDS | N/A | N/A | N/A | N/A | N/A | N/A |
| STS | N/A | N/A | N/A | N/A | N/A | N/A |
| SHFL | N/A | N/A | N/A | N/A | N/A | N/A |
| MUFU | N/A | N/A | N/A | N/A | N/A | N/A |
| BAR | N/A | N/A | N/A | N/A | N/A | N/A |
| LDG | N/A | N/A | N/A | N/A | N/A | N/A |
| Other | N/A | N/A | N/A | N/A | N/A | N/A |

相同原因下，Producer 非零记录数、Producer 分类聚合前后总量、Top 20、相对 consumer
Not-issued 的未归因残差都为 `N/A`。不能用 `2526` / `3071` 减去未知 Producer 总量来
制造残差，也不能假定两者最终必然相等。

## 最小人工导出步骤

只需要 GUI 导出，不需要重新运行 Kernel 或重新采集数据：

1. 用 **Nsight Compute 2025.3 或更新版本**打开两份原始 `.ncu-rep`；2025.2 开始有
   SASS scoreboard dependencies，2025.3 开始有依赖表，推荐直接使用当前版本。
2. 对每份报告进入 `Source` 页，`View` 选择 `SASS`。
3. 右击列头打开 `Column Chooser`，启用 `Attributed Stalls`，并确认所选 stall reason
   是 **Short Scoreboard**；保留 `Address` 与 `Source` 列。
4. 用 `[%]` 按钮切为 **Absolute**，用 `[+-]` 按钮切为 **Full precision**；不要导出
   relative percentage 或 abbreviated value。
5. 选择报告页顶部 `Export -> Export to CSV`，分别保存为例如
   `high_source_sass_attributed_short.csv` 与 `k_only_source_sass_attributed_short.csv`。
6. 不要覆盖 `.ncu-rep`。将两个 CSV 放入本目录后运行：

```bash
.venv/bin/python \
  runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/extract_short_scoreboard.py \
  aggregate \
  --high-gui-csv runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/high_source_sass_attributed_short.csv \
  --k-only-gui-csv runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/k_only_source_sass_attributed_short.csv \
  --high-report runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_high.ncu-rep \
  --k-only-report runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_k_only.ncu-rep \
  --output-dir runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/producer_results
```

脚本只接受能唯一识别为 `Attributed Stalls` + `Short Scoreboard` 的列；若 GUI 的完整
表头命名不同，显式传入 `--high-attributed-column` / `--k-only-attributed-column`。
它会保留全部非零逐 PC 值及十进制精度，生成两版逐指令 CSV、各自 Top 20、七类
Producer 对比、Other 精确 opcode 明细及聚合完整性 JSON。`Absolute Delta` 定义为
`High - K-only`，`Relative Delta` 定义为 `(High - K-only) / K-only`；完整性 JSON
另记全量 consumer Not-issued、Producer 总量及有符号差值，但不假定两者必须相等。

## 本轮输出

- `extract_short_scoreboard.py`：只读 report 审计与 GUI CSV 后处理脚本；
- `test_extract_short_scoreboard.py`：纯离线分类、精度和聚合平衡测试；
- `report_interface_audit.json`：版本、接口、输入 SHA-256、consumer totals 与阻塞；
- `report_metric_inventory.csv`：两份报告由 `ncu_report` 暴露的全部 metric；
- `high_consumer_short_scoreboard_by_pc.csv`：High 的真实 consumer 逐 PC 辅助数据；
- `k_only_consumer_short_scoreboard_by_pc.csv`：K-only 的真实 consumer 逐 PC 辅助数据；
- `EXTRACTION_REPORT.md`：本报告。

未生成 Producer 逐指令 CSV、Producer aggregation CSV 或 Top 20，因为当前没有真实
Producer Attribution 输入。

## 离线验证

```bash
.venv/bin/python -m unittest \
  runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/test_extract_short_scoreboard.py

.venv/bin/python -m py_compile \
  runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/extract_short_scoreboard.py \
  runs/p3_c05_s05_prefetch_performance/short_scoreboard_attribution_20261130/test_extract_short_scoreboard.py
```

观察结果：2 个离线测试通过，`py_compile` exit 0。测试使用临时合成 GUI CSV，只验证
解析与聚合机制，不把合成值作为实验结果。

## 官方资料

- [Nsight Compute 2025.2 release notes：Source 页加入 SASS scoreboard dependencies](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/updates-2025-2.html)
- [Nsight Compute 2025.3 release notes：加入 instruction mix / scoreboard dependencies table](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/updates-2025-3.html)
- [当前 Source 页文档：Attributed Stalls、consumer sampling、绝对值/完整精度和 Column Chooser](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#source-page)
- [当前 Python Report Interface](https://docs.nvidia.com/nsight-compute/PythonReportInterface/index.html)
