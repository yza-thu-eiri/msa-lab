# P3-C02 Gate 关闭与 P3-C03 交接

**关闭日期：2026-11-05；分支：`learn/phase3`；Gate：passed，经 learner 最终复盘同意。**

动态状态以 [CURRENT_STATE](../../../CURRENT_STATE.md) 为唯一真源；本文件是稳定历史交接入口。

## 关闭判断与证据

| 学习单元 | 实现／证据 | 结论 |
|---|---|---|
| S01 Program/Tile | `partial_sum`，TTGIR/PTX 实际地址、Warp/CTA Reduction 解读 | 已完成 |
| S02 Load/Store/Mask | learner-owned `N=300, BLOCK=256` 尾块测试，exact parity | 已完成 |
| S03 Reduction | 两阶段 `x→partial→result`，六种边界 N，三组 raw run | 已完成 |
| S04 Dense FA2 Forward | learner-owned `Q/K/V→O,LSE`，5 shapes + late-max `-1000→0→1000` | 已完成 |
| S05 Compiler/Performance | 4/8-Warp TTGIR/PTX/SASS、资源、warm CUDA Event、定向 NCU | 已完成 |

S04 raw：`runs/p3_c02_dense_fa2_learner/20261104_185832/`、`20261104_190559/`、`20261104_190945/`，全部 exit 0；基线 O/LSE 最大绝对误差约 `9.42e-05/4.77e-07`，五 shape 均 PASS。

S05 raw：`runs/p3_c02_s05_compile_evidence/20261104_201547/`（4-Warp）、`20261104_230550/`（8-Warp）；`runs/p3_c02_s05_warp_comparison/20261105_121924/`（CUDA Event）；`ncu_20261105_122725/`（NCU）。`Q/K/V=[1024,64]/[1024,64]/[1024,32]` 下 4/8-Warp 的 O/LSE 均正确且彼此相同；CUDA Event 中位数 `36.2664/50.3480 us`，8-Warp 慢约 38.8%。NCU 显示 8-Warp 的 occupancy 较高，同时 warp-level executed instructions 增长 77.18%，short-scoreboard/barrier/MIO-throttle 等待增加；支持额外物理工作和片上协作成本超过并行收益，不能据此指认唯一低层根因。

Git 远端快照：S04 由 `98f0c3e` 归档；S05 由 `cab8171` 归档、`4e9139c` 复核。**本次 Gate 不新增 GPU 测试、不改任何原始 run。**

## 学习成果与精确边界

- 已能够在引导式学习中连接 `Program ownership → 二维 stride/Masks → reduction → m/l/acc online rescale → O/LSE → 编译资源 → GPU timing`，并亲手完成核心 Dense FA2 Forward；Host/测试和采集脚手架有 Codex 参与，不能一概归因于 learner 独立编写。
- learner 的首次完整 NCU 因果归因有引导；跨周独立保持、陌生 Kernel 无提示 profiling 仍待后续真实消费者自然检验。
- 未实现或验证的领域：production FlashAttention、causal、多头/GQA、backward、稀疏 Index/Main、任意布局与特征维、全面调优。当前章节 Gate 无须补这些范围。

学习过程与真实卡点保留在 [C02 Learner Notes](../../../../learning/phase3/C02_LEARNER_NOTES.md)；可快速恢复的跨章因果链在 [C02 Chapter Review](../../../../learning/phase3/C02_CHAPTER_REVIEW.md)。C02 TASK 和 chapter-local planning 是历史记录，不改写其前期“当时未完成”记录。

## 给 P3-C03 的输入

C03 从已冻结的 Phase 2 `src/msa_lab/reference/index_blockmax.py`、`selection.py` 出发：

```text
Qidx [B,N,Hkv,didx], Kidx [B,N,1,didx]
    → Index token score（不在 HBM materialize 完整 [B,N,Hkv,N]）
    → causal BlockMax [B,N,Hkv,Nb]
    → canonical Selection block_ids [B,N,Hkv,k], valid_count [B,N,Hkv]
```

前进目标是正确且可解释的 GPU tiled Index 路径、Selection 语义 parity 以及包含 selector/metadata 的真实成本账。**先做架构与 producer/consumer 设计，再决定 Tile、模块边界和实现策略。** 当前不启动 C04 Sparse Main、GQA reuse 或 backward。
