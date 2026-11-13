# P3-C04 S04 · Corner Case 适配性审查账本

> **状态：进行中 / 静态审查**。2026-11-13 learner 明确要求先逐个分析当前 Kernel/Host 对 Corner Cases 的适配程度，确认后**统一改 Host、集中运行测试**。这不是 GPU 验收结果；没有修改 learner-owned Kernel，也没有新 raw-run。当前动态任务仍以 `CURRENT_STATE.md` 和 `S04_START_CARD.md` 为准。

## 审查依据和边界

- Source: `runs/p3_c04_sparse_main_learner/sparse_main_experiment.py`，Kernel / Host / Fixture；`src/msa_lab/contracts/support.py`；冻结 `gathered_sparse_gqa` / `masked_dense_gqa`；C03 的 `triton_index_blockmax` 和 `triton_select_blocks`。
- S03 已确认：B1/N34/G2 和 B1/N256/G8 两套 Host-fixed support 的 O/LSE mismatch=0；没有任何 B2、G16、Ksel3、dynamic producer、full-support 新实验的 PASS。
- 按 C04 Gate 缩范围：正确的 selected-only O/LSE，合法 canonical support，GQA/tail/causal、动态 Producer→Consumer，必要的 full-support Dense 语义对照。非连续/任意 dtype/任意 block_size/生产级参数泛化不是当前必做目标。必须显式拒绝会静默写错的未支持组合。
- 每个条目先给 **适配判断→理由→最小测试/Host 改动→是否纳入最终测试**。只记录真实审查结论；未经 learner 同意不预写完整 patch/测试结果。

## Corner Case 总表（初步分类，待逐项审查）

| ID | 情况 | 静态判断 | 现有证据 | 待决定 |
|---|---|---|---|---|
| C1 | B>1，Batch 地址/输出所有权 | Kernel 所有七类指针均含 `b_id * stride_b`；Grid 含 B | B1 正确性；B2 无 GPU 证据 | 用 B2 统一测试 |
| C2 | GQA 组大小 G=1/8/16/>16 | G≤BLOCK_M=16 逻辑可覆盖；G>16 不会处理所有 Head | G2/G8 GPU PASS | G=1/16 是否各测一次；G>16 在 Host 明确拒绝 |
| C3 | Ksel=1、2、3+；valid_count 和 -1 尾部 | Kernel 运行时遍历 `valid_count`，未硬编码 Ksel2；当前 Fixture Builder 限制 Ksel2 | Ksel2、count1/2 已 PASS | 增加 Ksel1 与 Ksel3 或 Full Support 复用 |
| C4 | N<16、N%16!=0、q在 Block 边界及序列尾部 | `k<N` 与 `k<=q` 分别 mask；N34 已覆盖 tail | N34 GPU PASS；N<16 未测 | 最多一组短序列变形，不重复 N34 |
| C5 | Query/KV Head/Batch 使用不同选块 | Kernel metadata 地址按 (b,q,hkv)，N256 随 q/hkv；B2 可触发 batch 差异 | N256 q/hkv 差异 PASS | B2 合并验证 |
| C6 | Full Support 退化 Dense | 理论上可使用 `Ksel=Nb`，每 q 选全部过去及当前 block；需新 Host metadata | 未测 | 用小 N（如 N34, Ksel3）核对 Dense 与两份 Oracle |
| C7 | C03 Index→Selection→C04 Main 真实元数据 | C03 `ids/count` int64 且 Shape 符合 C04 Host，直接接口可连；输出仍需实际检查 | C03、C04 分别有各自证据 | 统一跑真正的 producer→consumer GPU 路径 |
| C8 | 非法 metadata / 空 row / -1 padding | Host 校验正整数 count、有效前缀、单调 IDs、包含 local、-1尾部、合法 ID 范围；不应让非法状态进入 Kernel | 已有校验源码；本次无负测 | 选一两个 Host reject 测试即可，禁止扩大为防御矩阵 |
| C9 | block_size!=BLOCK_N、D>BLOCK_D、G>BLOCK_M | `ktoken_ids = blk_id*BLOCK_N+n_slots` 不使用 `block_size`，D 与 M 物理宽固定；直接 Host 没有全部上限 guard | 当前 D64/block16/G≤8 PASS | 当前窄合同明确 guard；若需拓展则单独设计，不能假装可直接 PASS |

## C1 · Batch>1（已完成静态分析；待 GPU）

- Learner 判断：`program_id` 已通用解码 `b/q/hkv`，所以 B>1 不应改 Kernel。只读代码复核该结论。
- `b_id=program_id//(N*Hkv)`，`qtoken_id=(program_id//Hkv)%N`，`hkv_id=program_id%Hkv`；Q、K、V、block_ids、valid_count、O、LSE 的地址表达式都包含各自 Batch Stride；Host Grid 是 B*N*Hkv。
- **状态：理论支持 / 未实测。** 推荐与 C5 合并：仅在 `n256` 的既有 G8、block16、Ksel2 配置把 B1→B2，检查全 Tensor O/LSE 两份冻结 Oracle，并在输出样例补 batch 1。原 Kernel 不改。

## C2 · GQA 边界（审查中）

- `num_heads_per_group=Hq//Hkv`，`hq_ids=hkv*G+m_slots`，`hq_valid=m_slots<G`；M 轴固定 `BLOCK_M=16` 行。故 `1<=G<=16` 在逻辑 Head ownership、Load/Score/Store mask 上可覆盖；G<16 会有 Padding Head，但已有 `m_safe/l_safe`。
- **G=1 或 16** 尚无 GPU 证据；现有 G2/G8 均已 PASS。静态不能保证新 G 的编译性能或数值误差。
- **G>16** 超出当前物理 M Tile：第 17 个以上真实 Head 既不加载也不写回；现有 `validate_sparse_main_inputs` 只检查 Hq%Hkv==0，未检查 G≤BLOCK_M（Fixture 构造有该检查，但直接调用 `sparse_main_forward` 可绕过）。应视为**静默错误风险**，若不计划扩大 Tile，则在 Host 入口明确拒绝。
- **讨论待定**：将 G1/G16 是否作为最终矩阵的两端变形，以及对 G>16 只验 Host Reject、不扩大 Kernel 设计。

## 当前停止位置

仅建立审查总表并完成 C1 静态分析、C2 首轮静态判断；尚未开展 C3–C9 的 learner 逐项 Review（表格为待审案），未修改 Host/Kernel、未跑 GPU。后续按 learner 反馈逐条更新，全部确认后统一执行测试。
