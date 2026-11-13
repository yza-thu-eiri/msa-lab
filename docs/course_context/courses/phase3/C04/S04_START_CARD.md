# P3-C04 S04 · Generality / C03 Integration — Start Card

> **正式启动：2026-11-13（learner 完成 R1/R3/R4 后明确要求继续）。** 当前任务是 S04 设计与最窄正确性验证，不是 S04 PASS，也不是 Chapter Gate PASS。动态状态只认 [CURRENT_STATE](../../../CURRENT_STATE.md)。

## 目的与已有证据

S03 已有一个 learner-owned Triton Sparse Main Kernel 与两份可回查的固定支持集原始证据：`n34`（B1/G2）和 `n256`（B1/G8、按 Query/KV-group 变化的 support）O/LSE 均与两份冻结 Oracle 对齐，exit code=0，源码与 raw-run 在 `runs/p3_c04_sparse_main_learner/`。不再重复实现 Kernel，不改变冻结 P2 Oracle、C02/C03 learner-owned Kernel。

S04 回答三个尚未验证的问题：

1. **Generality**：当 `B>1`（及至少一个有信息增益的其他边界配置）时，CTA 到 batch/query/head、Stride、metadata 和输出是否仍然一一对应？
2. **Dynamic producer**：真实 C03 Index→Selection 生成的 `block_ids/valid_count` 能否作为 C04 Consumer 输入，且在**同一批真实 metadata** 上与冻结 Oracle 对齐？
3. **Full-support 对照**：选中全部因果可见 Block 时，Sparse Main 能否与 Dense 数学语义一致？禁止拿慢 Python Reference 当性能基线。

## S04 学习/工程责任分界（2026-11-13 纠正）

**S04 的主要产物是集成与正确性证据，不是新的 learner-owned Kernel 实现。** 此前导师要求 learner 决策 C03 main block_size=64 与 C04 BLOCK_N=16 的兼容策略、逐项设计 G/Batch/Ksel 等 Corner Case，混淆了教学任务和工程准备，应当停止。

- **导师/助手负责**：回读 C04 TASK，收敛最少必要 Case；全面静态核对 C03/C04 接口和数学 block_size 合同；选择无需改写 learner-owned Kernel 的安全共同配置（优先 block_size=16）；决定 Host Adapter / Fixture / Oracle / raw-run 设计；组织 Codex 仅补机械脚手架并审阅 diff；记录测试合同、错误与证据。
- **Codex 在授权范围内负责**：Host glue、合法 metadata 与 Full Support Fixture、测试入口/日志，以及必要的 Host 参数拒绝校验；不能擅自改 P2 Frozen Oracle、C03 核心、learner-owned Sparse Main Kernel，不能代替 learner 预先宣称 GPU PASS。
- **Learner 负责**：理解并能解释（a）Selected Support 在 C03→C04 两侧必须同义，（b）为何同一 metadata 下对冻结 Oracle 的 O/LSE parity 是有效正确性检查，（c）Full Support 为什么应等价 Dense Causal；运行/审阅真实结果、就真实 mismatch 作初步排障判断，最终 Review S04 是否收口。**不要求亲自设计 Host API、拼接 Python 调用、构造所有 Fixture 或决策 block_size 兼容修复**。
- **顺序**：导师先提供技术方案与已核对边界；只有具体机制对 learner 有教学价值时才提出一个小问题；不为了形式化参与让 learner 审批每个机械配置。最终统一准备 Host、再由 learner 执行真实测试。

## 当前执行说明：按原始课程 Case 先分析，最后统一测试

**2026-11-13 learner 修正执行顺序**：此前将 B>1 作为首个独立实验，并延伸 G1/G16/Ksel 多组合，偏离了原 C04 TASK。以下 B>1 设计题属于历史准备方案，**不再是当前必须先完成的动作**。现统一以 [S04 Course Case Audit](S04_CORNER_CASE_AUDIT.md) 的课程原定 Case 为准；已有 n34/n256 的支持集/Mask/GQA 证据先审查是否足够，真正未完成的是 C03 动态生产者集成与 Full Support→Dense，B>1 可根据是否提供新信息合并进同一批最终测试。当前只讨论设计，不写代码或运行 GPU。

历史 B>1 准备步骤（供对照，不作为执行顺序）：

- 复用 `runs/p3_c04_sparse_main_learner/sparse_main_experiment.py` 中单一 `sparse_main_forward`；它的 Grid 已是 `(B*N*Hkv,)`，Host/Fixture 目前只有 `n34` 与 `n256`、均为 B1。
- 先由 learner 说明 `B>1` 时一个 CTA 的 Program ID 应如何还原成 `(b,qtoken,hkv)`，以及哪些 Q/K/V/metadata/O/LSE 访问必须包含 Batch Offset。再由 Codex 提议**最小 Host Fixture 扩展**，不能借此重写核心 Kernel。
- 第一批建议以现有 `n256` 参数仅提高 B 为 2，保留 `D=64,block_size=BLOCK_N=16,G=8,Ksel=2`；Host Fixture 的 remote block 生成逻辑已经把 batch 纳入模式，能检验跨 Batch 访问。测试前检查可用 GPU 与用户本地工作区。
- 仅在该测试有真实 raw-run/parity 后，才称 B2 Correctness PASS；任何静态核对不得代替实际结果。

## 当前执行入口 · Step 5

Step 1–4 的机制/正确性证据边界练习已完成（Step 4 learner 指出假 Full Support 未验证 Selection）。按 [S04_CODEX_HANDOFF.md](S04_CODEX_HANDOFF.md) 交给**原本地 checkout 的 Codex Local**，由 Codex 先完成 Host/Fixture/Runner 的准备和差异报告，并在任何 GPU 运行前停止。后续真实原始测试由 learner 执行；导师负责技术核查、审查及 Git 学习归档。不再追加新的 Corner Case 练习矩阵。

## 后续步骤（依次进行，不一次铺开）

- **C03 动态链路**：复用只读 Host API `triton_index_blockmax(q_idx,k_idx,block_size,block_k)` → `triton_select_blocks(midx,block_size,k_sel)` → `sparse_main_forward(q_main,k_main,v_main,ids,count,block_size)`。注意 C03 Qidx/Kidx 与 C04 Qmain/Kmain/Vmain 是不同语义输入；`ids/count` 的 Shape、int64、连续性和 support 前缀合同需检查。对**同一个 ids/count** 构建 P2 两份 Oracle，比较 O/LSE。不要求 C03 的 FP16/FP32 Midx 路径产生与 P2 Index bitwise 相同的选块。
- **Full-support 边界**：选择单个合法小配置，将 `Ksel` 覆盖所有有效 Block，核对 Sparse 输出对 Dense；只在必要时扩展 Host 支持，不擅自变更 Kernel 的 `BLOCK_N=block_size` 窄合同。
- **S05 后置**：不在本单元跑 benchmark、Profiler、TTGIR/PTX、NCU、性能调参、Backward 或模型集成。

## 学习与权限

- 导师负责完整接口、Fixture 与测试方案；learner 主要复核关键语义与证据解释。仅针对真实机制缺口安排最小学习问题，不把 Host 工程决策作为 learner 考题。
- Core Kernel 由 learner 所有，未经单轮明确授权不可改写；机械 Host Fixture、文档与 runner 可按授权处理。
- Test/Profiler 默认由 learner 亲自运行，保留真实 command、environment、源码快照、stdout/stderr、exit code；没有原始证据绝不记 PASS。
- 每次出现重要错误、复习反馈或教学问题，及时写入 `docs/learning/phase3/` 或章内 findings/progress，提交、推送与远端回读。已有复习记录：[S03 error review](../../../../learning/phase3/C04_S03_LEARNER_ERROR_REVIEW.md)。

## S04 完成条件（仍需 learner review）

- 固定 Fixture 的最小必要一般性测试真实 PASS；
- 真实 C03 Producer → C04 Consumer 的 O/LSE 对两份冻结 Oracle 的真实正确性结果可回查；
- Full-support/边界语义已核对；
- 明确仍未经验证的性能与实现边界，才可讨论 S05。
