# W02 · QA：原文—整理稿一致性与独立工作包退出检查

> 本 QA 仅验证 **W02 新写的 SOURCES / CLAIMS / REVIEW_CANDIDATES 相对于固定历史源是否准确**。不验证旧实验真假、不重跑 pytest/GPU、不对用户当前熟练度作评分。所有链接以 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 固定。

## 1. 主张级逐条对照（全查 19/19，而非仅抽查 8 条）

| ID | 原文位置 | 原文中的判据/条件 | 对提炼文本的逐条检查 | 结果 |
|---|---|---|---|---|
| W02-01 | [c1 L57](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) + [idx L64](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py#L64) | 点积除 sqrt(didx)；Qidx 按 Hkv group，Kidx singleton head 广播 | 只保留 Index K head 的共享，不误称 Main K/V 单头 | PASS |
| W02-02 | [c1 L57](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) + [idx L99](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py#L99) | causal mask 在 BlockMax 之前；未来 -inf，尾块右补 -inf | 保持顺序，不将先块最大后 mask 误作等价 | PASS |
| W02-03 | [c1 L262](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L262) | C01 Gate 之后输出 Midx 与 N² materialization/complexity | 明确历史 Gate、透明 Reference 非性能实测 | PASS |
| W02-04 | [c2 L7](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L7) + [sel L20](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L20) | local 严格占 k，总预算内出现一次，valid_count 数有效 block | 没有改成 k+1 或固定 k 个有效 | PASS |
| W02-05 | [c2 L46](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L46) + [sel L79](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L79) | local ranking +inf、stable sort，score tie 时较小 ID 优先 | 没有把 +inf 当非法，也没有说所有 tied block 必选 | PASS |
| W02-06 | [c2 L46](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L46) + [sel L113](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L113) | invalid -inf；Nb sentinel 后排序，最后才转 -1 | 没有误将 -1 提前排序或将 score order 当最终 ID order | PASS |
| W02-07 | [c2 L76](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L76) | C02 特定 Reference 的 minimal validation：geometry 和 k 预算 | 保持课程 Reference 的预算限定，不扩大成所有 production 接口通则 | PASS |
| W02-08 | [c2 L34](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L34) + [sup L9](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L9) | C02 产出 valid prefix 升序；Phase1 validator 允许有效 ID 任意顺序 | 保留 producer 和 consumer 强弱差异，不制造冲突 | PASS |
| W02-09 | [c3 L30](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L30) + [c3 L65](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L65) | C03 的学习痛点是 Module 接线、ownership 与 consumers | 没有把 C01/C02 数学当 C03 新发明；不臆断当前记忆 | PASS |
| W02-10 | [c3 L139](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L139) + [model L25](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L25) | Main/Index projection 归 Attention module；x_attn.detach 边界 | 没有把 C03 intended detach 说成当时梯度 probe 通过 | PASS |
| W02-11 | [c3 L190](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L190) + [model L119](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L119) | fixed/real producers 合流 block_ids，Main 使用相同消费语义 | 固定注入是调试隔离，不是长期第二种 attention 算法 | PASS |
| W02-12 | [sup L112](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L112) + [c3 L216](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L216) | raw block IDs 展开并 causal 截断才形成 token support | 不把 valid_count（块数）等同真实 selected token 个数 | PASS |
| W02-13 | [c3 L119](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119) + [model L220](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L220) | public input/output [B,N,d_model]，Main head O flatten+Wo | 没有把中间 Index metadata 泄露为 TransformerBlock 输入 | PASS |
| W02-14 | [c3 L581](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L581) + [c3 L590](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L590) | 历史 real→fixed equal；all-visible O 4.47e-8、LSE 2.38e-7 | 保留历史特定条件与数值；不冒充本轮执行 | PASS |
| W02-15 | [c3 L234](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L234) + [model L70](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L70) | C03 原始 aux/forward 合同与当前含 full/sparse、KL 路径的实现不同 | 标注版本时间切面，不倒填 C03 成熟度 | PASS |
| W02-16 | [api L77](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md#L77) + [api L164](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE2_NOTES.md#L164) | API Notes 确有 permute/matmul、scatter/sort/padding 的历史教学记录 | 区分记录过的操作与今日掌握水平 | PASS |
| W02-17 | [c3 L427](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L427) | q2k→reverse k2q/CSR 是 production 运行布局规划 | 不宣称 C03 Reference 已运行 SM100、也不改 selection 语义 | PASS |
| W02-18 | [c3 L626](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L626) | C03 Index/Main FLOPs 账本和教学 N=16/128 参数 | 不从 N² vs linear 推出真实 GPU 时延 | PASS |
| W02-19 | [c3 L668](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L668) | 离散 selection 不直接让 LM loss 连续训练 Index；C04 再补 routing loss | 不把 C04 后续完成状态倒填到 C03 Closure | PASS |

## 2. 整合价值与去重 QA

- **C01**：源 TASK 中已有手推 score/BlockMax 教学；本包只保留评分与 selection/effective support 的跨章接口，不复制 C01 全套数学教学。
- **C02**：Selection Task 与 PyTorch API Notes 已保存步骤和 scatter/sort/sentinel 最小例子，本包用一张短卡解释 ranking→canonical 的两种排序目的。
- **C03**：原 Closure 已有 11 大节及 shape/production/evidence，因此没有重建第二份 C03 教材；本包只新增横跨 C01–C03 的最小恢复链、producer/consumer 非对称性和版本切面说明。
- **学习真实性**：历史 C03 §3.1 有真实 learner 设计困难的归档，API Notes 是学习过的语法；没有无提示跨周抽测证据。Review 候选只保留相关提取题，不声称已掌握。

## 3. 来源覆盖与仍然缺少的证据

- 本任务固定必读源 **5/5 全文读取**；另外核查 Index BlockMax、Selection、Phase1 effective support 3 份实现。全部以 SOURCES 登记；本 QA 检查的是核心命题和跨来源歧义，没有逐行独立重新解释所有实现注释。
- 原始 GPT 项目对话全文归 W08；本次没有从 TASK/Closure 倒填用户新回答。
- 旧 Gate 数字属于 source-reported evidence；本轮**没有运行**旧测试、没有更改历史源码或 checkpoint。
- 生产 Kernel/未来 P3/P4 只作概念迁移，不作实现级事实判断。

## 4. 完成状态（远端 GitHub 实际核验结果）

- `material_quality`: **PASS（限 W02 本次整合文本）**。19/19 主张逐条对照，未发现原意、数字、否定或来源范围的错误改写；不是运行验证。
- `source_coverage`: **COMPLETE_WITHIN_W02_FIXED_SOURCES**（5 必读 + 3 额外源）；历史原始对话和全课程归档不在此承诺范围。
- `legacy_code_or_gpu_reproduced`: **NO**。
- `learner_long_term_retention`: **UNKNOWN**。
- `worker_merge`: **NOT_MERGED**；W90 和正式课程分支均不修改。

## 5. 最终合格条件

- [x] 远端分支相对 W00 仅添加 `docs/knowledge/workstreams/W02/`，共 4 份文件；0 项越界修改。
- [x] 四份交付文件同时存在；全部 7 个相对链接无断链，74 个 pinned source blob URL 均指向冻结源提交下存在的路径。
- [x] W00 HEAD 为 `f533c6411a0b5c4b16f5eac7087618a733769321`；learn/phase3 HEAD 为 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，与启动时一致。
- [x] 已按固定源文与分支差异完成 W02 的文档层自审；**STOP**，交由用户独立验收。
