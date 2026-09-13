# Foundation Dense Learning Scratch

本目录保存 learner 在 Foundation Interlude 中从零写出的透明 dense core 实现：

```text
foundation_f1_dense_gqa_candidate.py
foundation_f2_attention_candidate.py
foundation_f3_feedforward_candidate.py
foundation_f3_tiny_lm_candidate.py
```

它们的定位是学习证据和语义 Reference，不是第二条 active runtime，也不要求与
`src/msa_lab/` 长期同步。主线代码不得为了方便自动 import 本目录。

默认保持 closed；只在以下真实需求出现时定点回看：

```text
P2-C03：回看 attention/backend 的输入输出与 aux 边界。
P2-C05：回看 module naming/state_dict 差异，但不以 scratch 作为 checkpoint API。
P3：回看显式 score/mask/softmax/P@V 的 Tensor 生命周期，连接 kernel 设计。
learner 明确要求 active promotion：重新评估 validation、LSE dtype、rectangular causal
和 state-dict compatibility，并运行对应 evidence；不得把现有 float32 小样例外推。
```

系统生成的 `__pycache__/` 不属于学习成果，可随时清理。
