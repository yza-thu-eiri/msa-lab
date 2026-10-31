# W01 · V2 QA：机制恢复稿的来源与技术核查

**审阅对象**：[V2_MAIN_REVIEW.md](V2_MAIN_REVIEW.md)；旧 [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md) 与旧 [QA.md](QA.md) 已按 V2 派工恢复，不覆盖。固定材料版本 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 关键主张与证据核查

| # | 核查内容 | 证据/定位 | 结果 |
|---|---|---|---|
| 1 | raw block_ids 与 causal effective support、canonical selected[M] 是不同层次；空行应拒绝 | [P1-C01 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C01_SUPPORT_TASK.md) / 新 §1 | PASS |
| 2 | GQA 中 `h=hkv*G+g`，共同 K/V 与独立 Q head；逻辑共享不保证物理 IO 复用 | [P1-C04 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md)、[P1-C05 Freeze](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C05_FREEZE.md) / 新 §2,§6 | PASS |
| 3 | `dP=dO@Vᵀ`、`dV=Pᵀ@dO`、`dS=P*(dP−sum(P*dP))`，轴与 shape 正确 | [P1-C04 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md) / 新 §2 | PASS |
| 4 | `dQ,dK` 包含 `1/sqrt(D)`；共享 K/V 的 G 头贡献汇总且跨 query 需按原 token 索引累加 | 同上 / 新 §2–3 | PASS |
| 5 | 数值练习 `G=2,D=1,M=2` 得 `dS=[[-2.5,2.5],[-5,5]]`、`dV=[1.5,1.5]`、`dK=[-12.5,12.5]` | 新 §3；已单独用数组矩阵乘法重算；**新增教学算例** | PASS |
| 6 | M=1 时 output-only `dS=0`，若 loss 显式消费 LSE 则 `dS+=grad_lse*P` | [P1-C04 Task](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md) / 新 §4 | PASS |
| 7 | 一行内唯一 selected 对应高级索引 `+=` 语义；若同一次 indexed assignment 内含重复索引需更严格 accumulation 实现 | [PyTorch P1 Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTORCH_PHASE1_NOTES.md) / 新 §3 | PASS，工程警告明确不归因于当前重复 slot |
| 8 | Event latency / Profiler self CPU-CUDA / Timeline 不能互换，Reference 的 FLOPs 降低不推出 kernel 加速 | [P1-C05 Freeze](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/P1_C05_FREEZE.md) / 新 §6 | PASS，A4000 小规模 FP32 限定保留 |

## 遗漏、去重与权限

- 旧五卡是有效的**快速唤回索引**；新稿重点修复可手推 C04 和逐步归因 C05，不以长度评优。未复制 P1 Summary 的全阶段记录，也未编写完整 PyTorch API 教科书。
- 没有本轮重新运行 Autograd、CUDA Event、Profiler、真实 C04 代码；上表 PASS 是静态数学/来源核查，非 GPU 运行或用户复习成效。
- `SOURCES.md`、`CLAIMS.md`、原始课程文件、正式 Learner Notes/Wiki、其它 WID 不动。新旧 Review 和 QA 均保留，来源版本固定。
- 不以原 P1 Gate PASS 推定当前记忆绿灯；不同来源若存在无法证实的对话片段仍需 W08/W09 后续回收。

## 结论

- `source_fidelity = PASS`（本轮核查的 8 项数学和历史边界）
- `type_fit = PASS`（主 C 以因果与反例为中心，辅 I 保留张量状态及最小实现）
- `recoverability_self_check = PASS`（文档可依据小算例恢复；**非**学习者延迟测验通过）
- `source_coverage = PARTIAL`（原始完整对话/独立实测资料仍缺）
- `user_acceptance = PENDING`（用户阅读后表示初步无明显问题，尚非完整正式 V2 验收）
- 决策建议 `RESTRUCTURE`，原稿与新稿共存，待 W90 后续选定正式入口。
