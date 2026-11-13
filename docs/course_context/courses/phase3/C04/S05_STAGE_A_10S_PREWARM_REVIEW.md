# P3-C04 S05 · N4096 Stage A 10s Prewarm Review（2026-11-13）

> 输入证据：`runs/p3_c04_s05_performance/N4096_STAGE_A_10S_PREWARM_EVIDENCE.md`、`stage_a_20261113_200829_n4096_stage_a_Q7n9rM/results/{raw_samples.csv,summary.csv,correctness.json,manifest.json}`；本 Review 直接按 round、unit 和 sample 重算 2160 条 raw CSV。执行源码 `b877be43c40c7aa663ca1a1f310680717476cfdf`，证据归档 commit `94a4c9126a8dc13675b7b25ff9632f03e513b523`。没有为本 Review 运行 GPU。

## 1. 正确性/执行证据

- exit=0、stage_a_status=PASS、2160 raw samples；11 source snapshots SHA-256 一致，Main 路线、Midx/Selection、9 处 O/LSE 独立 spot checks 按既定容差通过，NaN/mismatch 0，7 张 Graph node/sentinel 检查通过。Graph 检查只证明 capture/replay 写回和节点存在，不等于所有 Graph 样本的数值全量逐次验证。
- 预热 10 秒共 11310 次 Main launch，均位于计时前；保留各 unit 组前 warmup。三轮开始均 P2，Memory Clock 6500 MHz，SM Clock 1485 / 1770 / 1560 MHz。没有 NCU Cold-L2 证据，仍只称 eviction_attempt。
- 当前性能结果仍在 Stage A Review，**不能自动关闭性能 Gate/Chapter Gate**。

## 2. 三轮数据（Normal · Hot · GPU Event Median；µs）

| 对象 | 无全局预热 | 2.5 s 预热 | 10 s 预热 |
|---|---|---|---|
| Main | 1520.640 / 887.744 / 751.616 | 804.864 / 905.168 / 781.664 | **793.408 / 876.544 / 741.376** |
| Dense | 1324.528 / 1357.200 / 1346.560 | 1269.248 / 1378.816 / 1325.568 | **1330.688 / 1339.872 / 1322.496** |
| Joint | 1279.380 / 1301.504 / 1299.808 | 1281.520 / 1334.576 / 1282.896 | **1294.336 / 1329.152 / 1305.984** |

- Main 10s 的 Round max/min = 876.544 / 741.376 = 1.182，**18.2% 区间**；没有优于 2.5s 根本解决该问题。
- 10s pooled Main/Dense/Joint Normal Hot 分别 796.512 / 1330.176 / 1317.168 µs；Dense/Main ≈1.670x，Dense/Joint≈1.010x。由于分组实验状态混杂，这只是描述性数据，**约 1% 端到端差异不可宣称稳定收益**。

## 3. 与测试组顺序相联系的强线索

`collect_samples()` 规定偶数 round 正序、奇数 round 反序，18 unit 成组执行：
- Round 1/3：`main normal hot` 是 **第 1 组**；Main 793.408 / 741.376 µs；
- Round 2：`main normal hot` 是 **第 18 组**；Main 876.544 µs。
- 2.5s 和 10s 运行都观察到这一顺序-延迟关联，不能再只归因于初始 GPU 低频；但该关联**不证明**是 cache、clock 或具体前序 unit 造成。

Main Single Graph Hot 三轮 median **858.112 / 861.136 / 840.704 µs**，max/min≈1.024，较 Main Normal 稳定。**这不能推广为所有 Graph 对象均稳态。**

Joint Single Graph Hot 三轮 median **1335.120 / 1101.312 / 1322.960 µs**，第二轮明显异常。直接检查 Round 2 的 20 个 GPU Event：前 15 条约 1093.6–1105.9 µs，第16条 1622.0 µs，之后四条约 1335–1342 µs。即 **同一 unit、同一 Graph、同一输入**内部出现突然的双峰/阶段切换。任何“全局预热 10s 已彻底稳定”的结论都与 raw 样本冲突。原因目前未知；按安全证据边界不假定来自显卡热、L2、CPU/WSL 或 CUDA Graph 某单一机制。

## 4. 下一步：一轮最小的顺序隔离，别再继续增加 Prewarm

- **停止 10→20→30 秒盲目延长**，因为 2.5s 与 10s 对轮次依赖和 Graph 内阶跃并无根本改善。
- 最小 A/B 诊断只改 `collect_samples()` **一处**：暂时把奇数轮 `list(reversed(units))` 改为 `units`，让三轮组顺序固定；保留 prewarm 10s、所有 18 unit、每组 warmup、Eviction 每样本执行和全部 raw-run 机制；不改 Kernel、Reference、计时/Graph 配置。
- 再运行 **一次** N4096，比较 Main Normal Hot 三轮中位数、Joint Single Graph 第二轮是否还有显著快慢阶跃。若顺序一致后稳定，说明旧的反序调度是重要混杂；但仍不认定已识别具体硬件机制。若不稳定，就不要继续盲目 rerun：以新旧三份原始数据作为诊断入口，单独定位计时/设备状态。
- 上述固定顺序仅为**诊断实验**，不宣称是生产级抗漂移采样方案。原本奇偶轮反序是有意降低长期单向顺序偏差的设计；因此若发现反序导致不同缓存/设备状态，不应永久隐藏该因素，而需选择统一条件（例如只用稳定的匹配 Graph/Joint 样本、报告条件差异）。
- Stage B / Stage C 未解锁；S05 性能 Gate pending。用户仍需阅读结果并明确确认任何 Gate/章节状态迁移。

**结论：10s 预热功能正确，明显避免了首轮 P5；但 Stage A Normal Main 稳态仍未满足，且 Joint Graph Round 2 存在同组突变。下一步是固定执行顺序的一次低成本诊断，不是更多预热。**
