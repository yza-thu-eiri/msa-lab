# W02 · CLAIMS：逐条来源与整合结论

本账本是从固定 learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282 的历史文档与代码进行的文档整合；历史测试数值均属原始报告，并非本轮复现。

| ID | 提炼后的机制主张 | 固定源 | 不可遗漏的限定 |
|---|---|---|---|
| W02-01 | Qidx [B,N,Hkv,didx] 和 Kidx [B,N,1,didx] 计算缩放点积；Kidx head 轴向 Hkv 广播。 | [源文 L57](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) | Index K 单 head 共享不代表 Main K/V 只有一个 head。 |
| W02-02 | token score 上先以 k≤q 填 future=-inf，然后按 key block 取 max；partial 尾块 padding=-inf。 | [源文 L57](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) | 必须先 mask 后 BlockMax，否则未来 token 会污染最大值。 |
| W02-03 | C01 的 Midx 输出 [B,N,Hkv,Nb]，Nb=ceil(N/block_size)；此章不做 top-k/KL/Kernel。 | [数学合同 L57](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) · [C01 Gate L262](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L262) | 透明 Reference 复杂度不等于 GPU 实测延迟。 |
| W02-04 | C02 输入 Midx 输出 block_ids [B,N,Hkv,k]、valid_count [B,N,Hkv]；local 恰好一次且占 k 内名额。 | [源文 L7](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L7) | visible block 数不足 k 时 valid_count 可小于 k；不是 k+1。 |
| W02-05 | 临时 ranking score 把 local 设为 +inf，stable 降序打破 relevance tie 时低 block ID 优先。 | [源文 L46](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L46) | forced local +inf 是合法槽，不能按 nonfinite 判为 invalid。 |
| W02-06 | selected value=-inf 表示 invalid；非法 ID 先换 Nb sentinel、按 block ID 升序，再换 -1 padding 尾部。 | [源文 L46](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L46) | 先用 -1 排序会使 padding 跑进有效前缀。 |
| W02-07 | C02 内部只持续要求与几何有关的必要校验：block_size>0、1≤k≤Nb、Nb 匹配 ceil。 | [源文 L76](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L76) | 这是该透明 Reference 的 validation budget，非所有 API 通用规则。 |
| W02-08 | C02 producer 要求 valid prefix 升序；Phase1 support validator 只要求合法范围/无重复/尾 padding，不强制升序。 | [源文 L9](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L9) | producer 严于消费者是设计差异而非冲突。 |
| W02-09 | C03 将已独立正确的 Index、Selection、Main 封成单层 Attention Module；关键是 ownership/接口/消费者。 | [源文 L30](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L30) | 不能把“helper 单独正确”当作 integration 自动正确。 |
| W02-10 | 同一层注册 Main q/k/v/o 与 Index Q/K projections；Index 在 x_attn.detach() 后计算。 | [源文 L119](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119) | C03 detach 是设计意图，梯度效果要到 C04 probe 才成立。 |
| W02-11 | real 和 fixed selection 的 producer 在 block_ids 处汇合，同一个 Main consumer 接收统一合同。 | [源文 L190](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L190) | fixed control 隔离 Index/Selection，绝非第二套训练算法。 |
| W02-12 | raw block IDs 需展开为 token 候选并按序列上界及 causal token≤q 筛选，才能得到 effective support。 | [源文 L112](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L112) | 不能把 selected block 数当作有效 key-token 数。 |
| W02-13 | Attention 公共输入和输出均 [B,N,d_model]，Main O [B,N,Hq,D] flatten 后再 o_proj 供 residual。 | [源文 L119](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119) | 内部 head 和 metadata 不改变 TransformerBlock 的合同。 |
| W02-14 | C03 历史报告 real-to-fixed replay exact equal；all-visible sparse-to-dense O/LSE 最大偏差分别 4.47e-8/2.38e-7。 | [源文 L564](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L564) | 旧测试报告非本次复跑；不能据此证明 Router 学习、resume 或 Kernel 加速。 |
| W02-15 | C03 closure 记录简单 aux；当前 msa_attention.py 增加 full/sparse、KL/diagnostics 和 return_aux 控制。 | [源文 L70](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L70) | 不同历史成熟时点，不能说 C03 当时已完成训练控制。 |
| W02-16 | P2 API Notes 保存 permute/broadcast/mask/pad/max/scatter/stable sort/isneginf 的真实教学例子与错误模式。 | [源文 L77](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md#L77) | 历史有学习记录不等于现在无提示熟练。 |
| W02-17 | Production 映射可由 Q-outer q2k selection 转成 K-outer/CSR scheduling 以复用 KV；数学 support 保持。 | [源文 L427](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L427) | 未来结构示意非 C03 实际部署；SM100 不可称已在 A4000 复现。 |
| W02-18 | 固定 k/Bk 时 Main 理论项可随 N 线性，Index 理论为二次；未计 Top-k/元数据/IO/launch。 | [源文 L626](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L626) | 教学 FLOPs 数字不是 GPU latency benchmark。 |
| W02-19 | C03 路由控制 forward；离散 top-k 不等于 LM loss 对 Index 连续监督；C04 后续才补 teacher/student KL。 | [源文 L668](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L668) | 在 C03 历史收尾时 C04 仍准备中。 |

## 四个最容易被整理错的边界

**D1 · producer 比 consumer 更严格。** C02 输出要求 canonical 升序；Phase1 validator 只要求有效且 padded-tail，不会对未升序 metadata 一律报错。不可据此放松 C02 的输出合同，也不能伪称 Phase1 强制升序。

**D2 · 时间切面不同。** C03 Closure 只证明单层 forward integration；当前源码包括后续 Full/Sparse 和 Routing-KL。不要把代码后续功能倒填为 C03 已验收的结论。

**D3 · block count 不等于 token count。** valid_count 统计合法 block 槽；边界 partial block、local causal prefix 和 padding 决定实际有效 token 集。

**D4 · learning record 不等于 retention test。** API Notes/C03 Closure 证明历史学习和设计困难已经记录，不证明当前可以无提示独立写出这些内容。

## 去重与使用

已存在成熟的 [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) 和 [P2 API Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md)，不重写全文。跨章恢复入口见 [REVIEW_CANDIDATES](REVIEW_CANDIDATES.md)，本次一致性抽检见 [QA](QA.md)。
