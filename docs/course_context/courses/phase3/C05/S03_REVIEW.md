# P3-C05 · S03 Review — Milestone A 复用性能调查收口

2026-11-28。Learner 明确要求先收口再自主探索优化入口，并选择保留 Q Hoisted High-Reuse。S03 工程对照完成、教学单元收口；不是 C05 Chapter Gate 或 Milestone B PASS。S04 未激活。证据输入 HEAD `d23ac4ea782329b9fd084a9e26a5b708b9ce84fb`。

## 1. 两组对照与计量合同

Baseline → Q Hoisted：同一 group-fused 路径，Q Shared→MMA Operand Fragment 循环外提（Q Operand Hoisting），不是整个 Global Q Load 外提。High → Low：同一数学 support、O/LSE 与 dtype；CTA owner 从 (b,qtoken,hkv) 变为 (b,qtoken,hq)，Low 保持 M16、仅一行有效。不是纯 K/V sharing 消融。

A4000/SM86，Triton 3.6.0，M16/N16/D64、4 warps；N4096/K8 synthetic fixed support，B=1,Hq=32,Hkv=4。CUDA Event 同地址 CUDA Graph 热计时、配对轮次、warmup、eviction attempt；非 cold request、Joint 或训练耗时。

## 2. 实测与工程判断

| 对照 | 观测 | 边界 |
|---|---|---|
| N4096/K2 Q 外提，1200 MHz | 521.310→519.134 us，下降0.417% | 小幅趋势 |
| N4096/K8 Q 外提，1200 MHz | 1564.045→1432.906 us，下降8.385% | 三轮7.85–9.26%，配对收益 |
| N4096/K8 High/Low，1200 MHz | 1414.184/10303.331 us，Low/High=7.286×，High 时延下降约86.27% | 当前 M16 Low 实现 |
| K8 High/Low NCU | 1411.744/10213.568 us，7.235× | 与热计时倍率差约0.70%，非普遍无干扰 |

Q 外提：K8 动态 Q LDSM 2068480→262144；Q LDSM actual wavefront 16547840→2097152。减少执行次数而非单次冲突。Regs/thread 124→118、无 Spill；MIO/Barrier 等指标改善，不能拆分各机制 wall-time 贡献。外提可能延长 Live Range，非一般性降低寄存器压力。

High/Low：CTA 16384/131072，CTA-loop 129280/1034240，动态 HMMA 8273920/66191360（SASS Source Counters 两者均实测）。总 warp 指令约198.05M/1415.95M（7.15×），聚合指令执行速率约0.988×；Global Load Requests 2618368/20684800，L2 Read Sectors 约14.70M/88.28M，DRAM Read 约22.19/22.44 MB。Active/Eligible warps、Issue Active 近似，更多 CTA 未显著改善瞬时并行度。证据强支持 workload inflation，不能确认唯一 Pipeline 瓶颈；counter scope 不假设严格相加。

新 smoke/benchmark exit=0，O/LSE 全量 pair 最大绝对差0、抽样 Oracle PASS，无 Spill；频率快照1200/6500 MHz。三轮 High/Low(us) 1414.605/10301.179、1415.498/10302.234、1412.450/10306.580，最大轮内中位数漂移约0.141%；与 NCU kernel 源码身份一致。

原始证据：[S03 runs](../../../../../runs/p3_c05_s03_reuse_performance/README.md)、[High/Low smoke](../../../../../runs/p3_c05_s03_reuse_performance/run_20261128T022227Z_TBwaFDkC)、[热计时](../../../../../runs/p3_c05_s03_reuse_performance/run_20261128T022425Z_UQg1ixfs)、[NCU](../../../../../runs/p3_c05_s03_reuse_performance/ncu_c05_standard_20261124T133146Z)。先前 Q runs 见 progress/findings。选 Q Hoisted High 为当前基线，不宣布 C06 最终路径、全场景最优或 production 收益。

## 3. 个人能力与教学复盘

Learner 最终自行表述：Q 外提降低反复载入、当前未增加寄存器压力、降低 MIO 与指令量；高复用减少无效计算，保留二者最合适。Coach 校准：寄存器仅限本次实测，High 还减少重复访存和其他工作，收益非纯 K/V 消融。

Learner 正确解释 L2 eviction；补充 reuse distance/竞争访问而非仅时间，工作集超过 L2 不必然引起8倍 DRAM。理解工作量/速率与 useful throughput 区别。完整 CTA/Tile/MMA/warp/grid 账本由导师带领，尚非独立推导；后半段 NCU/Benchmark 归因由 coach 带读（learner 明确要求跳过简单练习），非独立完整调查。本人亲自实现关键变体、运行/提交实验，主动提出锁频、cache 清洗和共同计量接口。题面缺失及 Low SASS 漏读属导师问题，已在 findings 留档。复习入口：[work ledger](../../../../learning/phase3/C05_S03_WORK_LEDGER_PRACTICE.md)。跨周保持尚未复验。

Learner 自评对同步/依赖优化缺成熟思路、需要详细拆解。不等于不理解 Stall；后续由本人自主寻找真实问题、设计并验证。导师预审确认有值得探索的结构机会，但不公开候选、位置、排序、方法或收益预测；未新跑 GPU 或修改源码，未验证新的加速。官方 MSA 代码不作为提前公布答案。

## 4. 接续

独立续学提示：从 learn/phase3 最新 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C05 TASK 和本 Review 恢复；S03 已收口，不重讲。待 learner 明确授权 S04 后，依据真实缺口提供必要机制/工具支架，从当前 High 与既有原始证据开展自主发现、设计、预测与实施；不预设优化对象、不泄露预审候选、不代跑或修改 learner-owned Kernel。独立能力仍按 C05 Gate 合同核验。

## 5. 2026-11-28 · 最终收口与 S04 交接

原 Milestone A 工程证据不重跑。随后 learner 自主选 K conversion 的 Long Scoreboard 为调查入口，依据 operand 追踪 LDG→MOV；coach 补足真实 SASS、DAG 与证据限定。校正原 §3 的“降低指令量”：K8 Baseline→Hoisted 总动态 warp 指令 197125120→198045696（+0.47%），减少的是重复 Q LDSM 等局部工作，不能声称总指令减少。K 两个主要 Consumer Long SB All Samples 5157，V 四个直接 PRMT Consumer 0；支持区别暴露依赖，不证明确切服务延迟/唯一 wall-time 瓶颈或 V 无压力。

个人设计链：learner 提出提前 Load/独立计算覆盖→双轮全计算交错→基于 Live Range 缩小到 K-only→固定容量预取→Prologue/Steady State/Epilogue→最终接受 k_cur+blk_cur 跨轮传递（避免 V 地址和 score mask 需要的 Block ID 重复 load）。不预取 V/P，不更改数学/CTA/layout。依赖图机械提取、资源账本、边界/metadata 审查与部分 SASS 由 coach 支架；不是完全无提示设计或独立全账本/归因已通过。详细学习记录见 [Learner Notes](../../../../learning/phase3/C05_LEARNER_NOTES.md)。

learner 明确确认关闭 S03、更新状态并在新对话进入 S04。S03 正式关闭，Milestone A 工程结论保持；S04 启动入口 [S04 Start Card](S04_START_CARD.md)。首轮纸面设计已确认，未实施、未编译、未新增 GPU/NCU/性能数据。用户要求以能力边界及新增学习价值决定进一步深入，而非固定优化数或强求加速；S05/C05 Gate/C06 仍未激活。预审候选继续保密。
