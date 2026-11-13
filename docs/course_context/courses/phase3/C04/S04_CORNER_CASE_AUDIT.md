# P3-C04 S04 · 课程原定 Case 与现有代码适配审查

> **状态：仅分析、未新增测试或改写 Kernel。** 2026-11-13 learner 明确纠正先前“自拟九类 Corner Cases”的范围膨胀：以原有 [C04 TASK](TASK.md) 的 S04 Unit、Chapter Gate 与原有 [task_plan](task_plan.md) 为唯一 Case 范围依据。**由导师负责静态审查与接口适配方案，learner 只复核重要语义/实验含义；最后统一准备 Host 并由 learner 运行最小必要测试。** 本文件替换了前一版扩展清单，Git history 保留原误判记录。

## 1. 原课程 S04 到底规定什么？

S04 正式目标：**Correctness Scope & C03 Integration**。

原 TASK 要求：
- 解释并验证 **不同 Query support**；
- 验证 **local / future / tail**、`-1` 与 `valid_count`、GQA head 映射，及少量必要边界；
- 让真实 C03 **Index → Selection** 产生的 `block_ids/valid_count` 接入 C04 Main，同一 metadata 与冻结 Oracle 比对 O/LSE；
- 验证 **Full Support 时与 Dense Attention 的语义等价**；
- 报告 FP16/FP32 数值误差边界；
- 不改写 S03 Kernel，不提前做 S05 性能、Profiler、融合或生产化参数泛化。

原合同**没有明确要求** G=1/16/17、Ksel 各种长度组合、任意 D、任意 block_size、任意 stride/dtype、非法 metadata 防御矩阵。它们不是新的必做 Gate。

## 2. 已有证据和当前缺口（按课程，而非自创 Case 列项）

| 课程 Case | S03 已存在证据 | 适配判断 / 需要讨论 |
|---|---|---|
| A. Query / KV Head 的 Selected Support 不同 | n256 B1/N256/G8，在不同 q/hkv 下生成不同 remote block；GPU 两份 Oracle O/LSE 均 0 mismatch | **已覆盖该合同**，不必重复单独出题 |
| B. canonical metadata：`valid_count`、尾部 `-1`、Local Block | n34 在不同 q 有 count1/count2、末尾 `-1`，并包含 local；Host 检查有效前缀、升序、非重复、local | **已覆盖核心合同**；非法输入不是 S04 必做测试矩阵 |
| C. Causal / future-only token / incomplete sequence tail | n34 N34/block16、q0–15、q32–33 均覆盖，Score Mask 是 `k<N && k<=qtoken` | **已覆盖核心合同**；Padding Query Head 安全性也已随 G2/G8 PASS |
| D. GQA mapping / 多 Shape | n34 G2、n256 G8 两个 Shape 和多个 Hkv Group 均已有原始 O/LSE parity | **已覆盖 GQA 核心合同**；B>1 是额外有价值的单一变形，不是原 Gate 明确要求。是否补 B2 一例，由 learner 结合剩余风险裁决 |
| E. 实际 C03 Index→Selection→Main | C03 Index/Selection 与 C04 Main 分别通过各自阶段验证，**未在同一真实 metadata 下联合测试** | **S04 必做**；先检查 Producer/Consumer 的数学 Block、Shape、dtype、非空、local、写回路径，再设计最小完整链路 |
| F. Full Support 退化 Dense | 课程明确要求，S03 的 Ksel2 不构成全支持（除很早 Query） | **S04 必做**；选定合法 Ksel/metadata，使所有因果可见 Block 均入选，再与 Dense 语义核对；无需先扩展 GPU Kernel |
| G. 数值语义和 O/LSE 误差 | S03 两个 Case 已报告 O 最大绝对误差约 3.3e-4、LSE 4.77e-7，比较使用 FP16 GPU O、FP32 GPU LSE 和 FP32 版冻结 Oracle | **已有基础**；E/F 仍须按相同输入数值与相同 support 比较，保留容差/误差统计 |

**未跑新 GPU，不能写 E/F/B2 PASS。** 本表中的“已覆盖”仅指既有 n34/n256、原先确认的精度和 shape，不代表普遍参数化证明。

## 3. 真正需要在写 Patch 前讨论的设计风险

### E：C03 原主案例与 C04 Block 约束不一致（优先）

静态代码证据：
- C03 Index `CASES['main']` 使用 `N=1024, Hkv=4, block_size=64, k_sel=8, block_k=128`；Selection 主案例也是 `block_size=64`。
- C04 S03 Kernel 当前令 `ktoken_ids = n_slots + BLOCK_N * blk_id`，且 `BLOCK_N=16`；`block_size` 参数并**未用于 Token Block 起始地址**。当真实 metadata 的数学 `block_size=64` 时，若仍以 16 展开会**静默选错 Token**。
- 虽然 C04 Fixture 函数有 `block_size == BLOCK_N` 的检查，直接对 `sparse_main_forward` 的 Host 输入校验没有这个限制。因此不能把“C03/C04 Tensor Shape、dtype 都匹配”误写成“可直接接入原 C03 main case”。
- 最小路径候选：**复用现有 C03 的 Host API，但为 S04 动态集成选择 block_size=16 的合法共同配置**，避免修改 learner-owned Kernel；或者若确有课程理由必须用 C03 block64 主案例，则先由导师说明改动必要性及数学 Block→物理 Tile 合同，只有确需改写 learner-owned 核心 Kernel 时再征得明确授权；不能把接口适配决策甩给 learner。
- 此处先讨论**语义/接口**，不开始编码或运行。

### F：Full Support 与 `Ksel` 的关系

- C04 Kernel 循环上限由实际 `valid_count` 决定，且 block IDs 逐 Slot 读取；并不要求 Ksel 恒为 2。
- 现有 `make_canonical_metadata` Fixture Builder 将 `k_sel != 2` 明确拒绝。这是 **Fixture 构造限制**，不能误判为 Kernel 只能支持 2 个 Selected Blocks。
- 若 Full Support 指全部因果可见的 Block，则应当对每个 Query 包含 `0..floor(q/block_size)` 的 Block，剩余 Slot 用 `-1` Padding；`valid_count=floor(q/block_size)+1`。不要求选 future-only Block。测试输入可设计较小 N，避免产生无必要的大量输出或矩阵化测试。
- 在此情况下有效 Token Union 等于全部 causal Key 0..q，Sparse 与普通 Dense Causal Attention 语义等价；比较应使用**相同的 Q/K/V 数值**，并披露 FP16/FP32 舍入。

### D：B>1 的地位

- C04 Grid 是 `(B*N*Hkv,)`，已静态回读 7 类读写地址的 batch stride，理论适配 B>1。
- 原 TASK 的 S04 Gate 没有将 B>1 或 G1/G16 单独设成必过行项。为防意外 Batch 混读可加入一个 B2 多 Shape；如果 E 的真实集成已经自然使用 B2，则**不用再增加另一套单独 B2 测试**。

## 4. 我们如何逐项分析（现在不执行测试）

1. 导师确认 A–D 的已有 S03 证据，避免重复出题。
2. 导师负责 E 的真实 C03→C04 Host 集成方案、block_size 适配和同一 metadata Oracle 校验；优先选择现有 Kernel 支持的 block_size=16，先不改核心。
3. 导师负责 F 的 Full Support Fixture 与 Dense 对照设计；learner 只需理解覆盖全部 causal Token 的判据和为何数值应一致。
4. 导师决定 B2 是否能被 E 的实际运行自然覆盖，避免额外测试矩阵。
5. 统一准备最小 Host Patch/实验计划，由 learner 执行并解释关键证据；只有出现真实语义阻塞时再针对性教学，S05 后置。

## 5. 证据与权限

- **只读审查**：上述判断基于当前 Git 版本，未运行 GPU、未改 Kernel、未改 Host Fixture。
- **冻结 Oracle 与 C03** 不改；learner-owned C04 Kernel 未经明确许可不修改。
- 不把静态支持等同 correctness PASS，不因文档归档自动通过 S04 或 Chapter Gate。
