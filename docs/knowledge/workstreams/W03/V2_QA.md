# W03 · Round 3 来源核对与自审

**核验对象**：[Probe](V2_STATE_AND_GRADIENT_PROBES.md) 与 [相对比较](V2_COMPARISON.md)。本轮只检查**文字与已读取冻结来源是否一致、反事实是否内部一致、链接是否正确**。**没有执行 PyTorch test、没有重新跑 GPU/本地 Codex**，也没有对用户进行无提示复习测试。

- Work：`W03`；执行分支：`knowledge/w03-p2-training`；公共基线 `knowledge/dispatch-base@f533c6411a0b5c4b16f5eac7087618a733769321`。
- 历史源文：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；早期课程 packet 仅作历史方案版本参考，不覆盖最终实现。
- 写入约束：本轮**仅创建三份 `V2_*` 文件**，未覆盖 `REVIEW_CANDIDATES.md`、`CLAIMS.md`、`SOURCES.md`、旧 `QA.md`、`V2_DISPATCH.md`、原始课程文件或其他 WID。

## 1. 证据分层：不要将三种性质写成一种

| 等级 | 这次实际持有的依据 | 允许的措辞 |
|---|---|---|
| **S：冻结源码/合同直接核对** | 已读取 `routing_kl.py`、`msa_attention.py`、`mode.py`、`checkpoint.py`、C04/C05 Task/Findings 的相关部分 | “函数定义/控制流实现/冻结合同如此规定” |
| **H：冻结测试源码 + 历史 Progress 报告** | 已读取 `test_routing_kl.py`、`test_msa_routing_integration.py`、`test_msa_exact_resume.py` 的关键断言，C04/C05 `progress.md` 的 passed/fault 记录 | “当时已有测试并在历史记录中报告通过”；**不能写本轮重跑通过** |
| **C：本轮构造的反事实预测** | 四情形 gradient ownership 表、warmup=2 时间轴和 wrong restore A/B/C 逻辑 | “若注入该故障，预期出现的可观察问题”；**不是新 stdout** |
| **U：不可直接证实** | 原始历史 Codex sessions、当时所有 stdout、local run/checkpoint、跨时段无提示保持 | `unverified / not checked`，不得升级为个人能力或重新复现 |

## 2. 九项关键主张逐项核对

| ID | Probe 断言/设计 | 可追到的真实来源 | 审核及限定 |
|---|---|---|---|
| **Q01** | Teacher GQA 先逐 head softmax，组内平均概率；Student 使用同 support 的 Index token logits | [C04 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C04_ROUTING_KL_DESIGN_TASK.md)、[routing_kl.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/routing_kl.py) | **S / PASS**。不能把 Index BlockMax 排序分数当 student |
| **Q02** | `teacher_prob.detach()` 截断 KL→Main Q/K；`x_attn.detach()` 截断 KL→共享 backbone，但 Index Q/K 可导 | [routing_kl.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/routing_kl.py)、[msa_attention.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py) | **S / PASS**。两处 detach 在不同模块；只能按当前 KL 路径断言 |
| **Q03** | 同时保留两个 detach 时，KL-only Main q/k 和叶子 input 的 grad None，Index q/k 在非退化输入下非零 | [test_msa_routing_integration.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_routing_integration.py) | **H + C / PASS（条件已写）**。历史测试固定 support，明确要求非零；**不是**任意参数/样本必非零 |
| **Q04** | 去 teacher detach 令 Main Q/K 可收 KL 梯度；去 Index input detach 令 shared input 可收 KL 梯度 | [test_routing_kl.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_routing_kl.py)、[integration test](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_routing_integration.py)、[C04 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/progress.md) | **H + C / PASS**。历史是两项**单因素受控测试**；本轮四格表的 None/zero/nonzero 一般化是有条件的推导 |
| **Q05** | 固定 `fixed_block_ids` 仍需要 Index scorer 做 KL；`LM loss + 0·KL` 的 zero Tensor 不可与 KL-only 的 None 混淆 | [msa_attention.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py)、[integration test](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_routing_integration.py) | **S + H / PASS**。`zero_grad(set_to_none=True)` 前提已写；LM-loss 在主 probe 中不得参与 backward |
| **Q06** | `global_step` 表示完成更新数，`s=1` 为 FULL，`s=2` 首次 SPARSE（W=2） | [C05 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md)、[mode.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/mode.py)、[exact-resume test](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_exact_resume.py) | **S + H / PASS**。适用于冻结的 scheduled warmup 语义；不是后来额外的 full_only/fixed_per_layer policy |
| **Q07** | `save_checkpoint` 保存 model/optimizer/scheduler/scaler（若有）、config、TrainerState、global RNG、data generator；`load_checkpoint` **内部恢复 global RNG**，调用方恢复 generator | [checkpoint.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py)、[exact-resume test](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_exact_resume.py) | **S / PASS**。probe 没有虚构 API；早期设计中“mode 存入 checkpoint”与冻结终版冲突，已分版本说明 |
| **Q08** | C05-D 的 `split_step=[1,2,3]` 比较 uninterrupted 和 reload，要求模式序列、model、optimizer、scheduler、state、RNG、generator state exact 一致 | [exact-resume test](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_exact_resume.py)、[C05 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md) | **H / PASS**。测试 `scaler=None`；不能写成这次验证了非空 scaler 或多卡 checkpoint |
| **Q09** | 错误恢复：提前恢复 RNG、只加载权重、独立 mode 冲突，使下一随机量/optimizer 状态/执行模式可能分叉 | [checkpoint.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py)、[C05 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md) | **C / PASS（归类为未运行的构造反例）**；历史 Progress 只明确报告 skipped RNG restore / reset cursor 两个 fault |

**遗漏/边界**：不提供 C04/C05 新 benchmark；不引入 W01 的稠密 backward 全推导、W02 的选块 producer 机制、W06 的多层支持状态。原始 run payload 不能直接访问，故“历史通过”仅指报告层。

## 3. 时间线与故障链的一致性检查

在 `warmup_steps=2`、`global_step=已完成 optimizer updates` 的定义下：

| 对照 | 形式化检查 | 结果 |
|---|---|---|
| 未中断：`s=0/1/2/3` | mode `FULL/FULL/SPARSE/SPARSE`；每完成一次更新后 s 增 1 | **自检通过**；与 `main_mode_for_step` 及历史测试的 mode list 一致 |
| `s=1` save/reload | 重新构造对象 → `load_checkpoint` → restore TrainerState/data generator → s=1 的下一次仍 FULL | **自检通过**；不重跑第 1 次 optimizer step |
| `s=2` save/reload | 恢复后立即是首次 SPARSE；mode 由 step 与兼容 warmup 配置派生 | **自检通过**；不重启 warmup |
| 提前恢复 global RNG | 若后续构造过程消费随机数，下一随机操作会与未中断分叉 | **条件性反事实**；并非每种对象构造都会消费同一 RNG |
| 只加载模型参数 | Adam moments/step、scheduler/step、data/RNG 不确保一致 | **条件性反事实**；与 model-only initialize 的合同吻合 |
| 保存冲突的独立 mode | s=2 若仍执行 FULL，会与 derived SPARSE 不一致 | **设计反例**，不是现行实现中真实存在的额外 mode 字段 |

**注意配置/精度**：历史 exact-resume 用单层 `CausalMSAAttention`，CPU/float32、AdamW、四步合成训练，检查的是 step safe point；不延伸到 GPU 长训、多层/分布式 crash-safe 或其他模型结构。历史单层代码中的 `scaler=None` 不等于实测 GradScaler 状态能独立恢复。

## 4. 公式与梯度断言的前提

- `∂KL/∂z_idx = P_idx − P_teacher` 用于**同一有效 support 上、固定 teacher、student softmax logits** 的每行梯度；对多行均值还会乘有效行的归一化系数。它不表示每个 Index projection 的参数梯度恒非零。
- `grad is None` vs zero Tensor 需要指定 `zero_grad(set_to_none=True)`、没有旧梯度、仅对 KL backward；非叶子 `x_attn` 不直接读 grad，除非 `retain_grad()`。
- ②/③ 的泄漏条件是**计算图连通**，并非所有具体输入都有非零梯度。只有历史受控非退化样例才能要求 `abs().sum()>0`；对此 Probe 的矩阵已明确用“可非零”。
- 本轮没有给 C04 新增数值/shape 公式，也没有从 loss 下降推导 Router 的 global support 选择能力。

## 5. 五轴复核、去重与停止状态

- [x] 主类型 S 的“owner→状态时间线→错误注入→最小断言”闭环；辅助 I 只给简短伪代码，不制造新完整测试。
- [x] [Main v2](REVIEW_CANDIDATES.md) 保持唯一主手稿；[Probe](V2_STATE_AND_GRADIENT_PROBES.md) 是专项；[Comparison](V2_COMPARISON.md) 对历史三卡/v2/probe 做 F/T/R/X/N 0–3 评价并解释了三个可迁移场景。
- [x] 三项恢复任务完整：grad-leak、warmup boundary、resume RNG/data cursor。
- [x] 两处 detach、KL row 平均、fixed support 与版本界限均有冻结来源；不从“有计算图”推导全输入必非零。
- [x] 原 `CLAIMS.md`、`SOURCES.md`、`QA.md`、主手稿均不覆盖；`ROUND3_FINISHING_DISPATCH.md` 原样保留。
- [ ] 历史 local runs / 原始 Codex stdout / 用户延迟记忆表现**未核验**；不得以文档分数替代它们。
- [ ] 由独立 reviewer/用户对 Main + Probe 的实际好用程度做最后验收；本次不替用户裁决。

**验收语义**：

- `source_fidelity = PASS_WITH_SCOPE`（本轮已读 GitHub 冻结源码、Task、Progress 与断言范围）
- `source_coverage = PARTIAL`（原始本地工件与完整对话未拿到）
- `type_fit = S_MAIN_I_SUPPORT / SELF_CHECKED`
- `recoverability_self_check = PASS (document-only; no learner test)`
- `user_acceptance = PENDING`
- `learner_retention = UNCONFIRMED`
- `merge = NO`

**Git 退出检查**：写入前已检查分支 `knowledge/w03-p2-training` 与 W00 公共基线；提交后需要重新核查 HEAD、W03 独占路径、三个文件与原稿内容未变、链接完整，最后停止。