# 代码所有权与渐进替代合同

## 最终目标

learner 的长期目标不是只会调用现有训练框架，而是在 active learner path 中亲自
实现所有会改变模型、attention、routing、训练状态或 GPU execution 语义的非平凡
runtime。初始 dense seed 保留在 `seed-v1.0`、历史提交和 stable baseline 分支中，
作为只读差分 Oracle；它不应继续充当 active runtime 的核心来源。

这不要求抹去 Git 历史，也不要求复制一份长期平行模型。每个重建组件在通过证据后
直接 promotion 到 active path；临时外部 worktree 或固定 golden fixture 只服务于
验证，完成后不成为仓库第二条运行路径。

## 当前归属清单

| 层级 | 当前状态 | 最终归属 | 时机 |
|---|---|---|---|
| P1 support、masked-dense、gathered forward/backward | learner-owned，冻结 | 保持只读 Oracle | 仅明确 reopen 时修改 |
| P2 C01 Index/BlockMax、C02 Selection | learner-owned，完成 | 保持 routing Oracle | C03+ 只消费合同 |
| dense GQA backend 与 model core | seed | learner 重建并 promotion | Foundation Interlude |
| MSA integration、aux、KL/ownership | 尚未实现 | learner | P2-C03/C04 |
| mode、resume、训练状态核心 | seed + future extension | learner | P2-C05 |
| routing task、指标语义、训练主路径 | seed + future extension | learner | P2-C06 |
| Index/Main Triton、Hybrid Autograd | 尚未实现 | learner | P3 |
| reverse metadata、worklists、fused sparse backward | 尚未实现 | learner | P4 |

下列项目可作为非核心辅助保留，前提是 learner 理解其调用位置：空 `__init__`、CLI
薄包装、JSONL 写入、manifest、重复配置序列化、重复性参数化回归。它们不得隐藏
算法、梯度、状态转换或 execution 语义。

## 替代与验证规则

每一个 learner-owned core component 都要通过三层证据：

1. learner 亲写一个 hand case、边界例或独立 semantic Oracle；
2. 保持它的上游/下游公开合同，并通过最窄检查与必要稳定回归；
3. 与 `seed-v1.0` 或 frozen Reference 做差分。若行为有意变化，必须写明新旧合同
   的分界，不能把差异解释成“重构细节”。

Core source 的 promotion 必须一次只替代一个完整语义组件。未通过证据，不扩大到
下一个组件，也不激活依赖它的后续 chapter。

测试采用混合归属：learner 为每个新核心机制编写最小可解释 evidence；Codex 可以
协助维持独立 acceptance、参数矩阵与回归运行脚手架，但不得把 Oracle 逻辑塞入
learner source 以换取通过。

## 分阶段边界

Foundation Interlude 结束后才开始 P2-C03。C03 保持 model/block 外部接口，接入：

```text
x_attn -> Index -> Selection -> frozen Main -> O/LSE
```

P2-C04 只新增 routing KL 与 gradient ownership；P2-C05 接管 warmup/mode/resume
语义；P2-C06 接管 routing task、指标和训练闭环。P3/P4 的具体 API 必须等未来 task
card 明确后再共同设计，不能在当前文档中预填 kernel 实现答案。
