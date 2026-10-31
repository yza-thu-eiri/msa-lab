# W03 · 状态与梯度故障探针（按需补读）

**用途**：补充 [W03 主稿](REVIEW_CANDIDATES.md) 的工程可检验性，不重写 KL、训练模式与 checkpoint 教材。主类型 **S：梯度和训练状态工程**；辅类型 **I：最小实现与断言**。本页含**构造反事实**，并非本轮新运行的测试。历史事实冻结于 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## A. Gradient ownership：哪条 KL 梯度不该流入哪组参数？

### A1. 最小对象与数据流

**先明确两条路径**：Main 计算注意力，为 Index 提供要模仿的概率；Index 根据同一次计算允许读取的位置，给出自己的概率。这里的 `x_attn` 是送进这两部分的共同输入；文中所谓“共享 backbone”，就是**在它前面、负责产生 `x_attn` 的网络**。本节要检查的是这项额外训练误差最终可以修改哪一部分，而不是整个语言模型的所有参数。

`effective token support S` 是当前 query/KV-group 能参与这一次 KL 的合法 selected-token 集合。Teacher 和 student 在**相同 S** 上比较概率。固定 `fixed_block_ids` 只替换 support 的来源，**不**取消 KL 所需的 Index Q/K scorer。

```text
                                同一个 x_attn（共享 backbone 输出）
                                 ├── Main Q/K → teacher softmax → P_teacher ─detach─┐
                                 │                                                   ├→ KL-only loss
                                 └── x_attn.detach() → Index Q/K → student logits ────┘
                                                            ↑
                                                     Index 的训练梯度

LM loss: x_attn → Main Q/K/V/O → Main output → language-model objective
         [本 probe 不把这条损失加入 backward]
```

**KL 的 owner**：Main Q/K 生成固定监督目标，Index Q/K 接收 KL 的梯度；共享 backbone 不接收这条辅助损失的梯度。Main V/O 不直接参加 C04 Routing-KL Reference 的概率比较（它们仍受 LM loss 训练）。

一行 token-level Index logits 的梯度为 `∂KL/∂z_idx = P_idx − P_teacher`；要求 teacher 被视为常量，KL 沿有效 token 求和、再对有效 query/group 行平均，student softmax 也在同一 support 内。这并不表示丢失的 block 能被该 KL 直接监督。

### A2. 四种单因素对照：先看图是否连通，再看数值

下面**只对 Routing-KL 标量单独 backward**，每种情形都重新建图、清空旧梯度（`zero_grad(set_to_none=True)`）；假定 `x_attn` 是需要梯度的叶子，若来自 backbone 的非叶张量则需 `retain_grad` 或观察上游参数。所有结果还取决于合法有效 support。

| 情形 | Index Q/K | Main Q/K | `x_attn` / backbone | 图和故障含义 |
|---|---|---|---|---|
| **① 两个 detach 均保留** | 连通；非退化时可非零 | **None** | **None** | 预期正确路径 |
| **② 只移除 `P_teacher.detach()`** | 连通；非退化时可非零 | 连通；可非零 | 可非零（**通过 Main teacher**） | KL 使教师及其上游参与训练 |
| **③ 只移除 `x_attn.detach()`** | 连通；非退化时可非零 | **None** | 可非零（**通过 Index student**） | KL 绕过共享输入梯度屏障 |
| **④ 使用 `fixed_block_ids`，KL 仍开启，两个 detach 均保留** | 连通；非退化时可非零 | **None** | **None** | 跳过选择器，不跳过 Index scorer |

**None / zero / nonzero 三者不可混写**：
- `grad is None`：在 `set_to_none=True` 清空后，没有从当前 loss 连到该叶子参数的 autograd 路径；这与图连通但导数全零不同。
- **已有全零梯度 Tensor**：图中确有可导路径，但该次导数可为零。常见原因是所有有效行仅一个 token，teacher/student 分布一致，或参数梯度恰好抵消。
- **非零梯度**：必须选到至少一个含多个有效 token、非完全匹配的样本并实际检查；仅靠“有一条计算路径”不保证每个参数、每个输入都非零。
- ② 中即便 Index 输入仍 detach，共享输入仍可能经**Main** teacher 收到梯度；③ 中 Main Q/K 不会因此被训练。不能看见 `x_attn.grad` 就武断归因于 Index。
- 混入 `LM loss` 后，Main Q/K、共享 backbone 的梯度本来就合法，无法再据此推断 **Routing-KL** 是否泄漏。

### A3. 极小 PyTorch 断言框架（示意，不生成完整测试）

```python
# 构造合法 fixed support；确保部分 row 至少有两个 token
attention.zero_grad(set_to_none=True)
x_attn = x_attn.detach().requires_grad_(True)  # 新的叶子，避免旧图干扰
_, aux = attention(
    x_attn, fixed_block_ids=fixed_ids,
    compute_routing_kl=True, return_aux=False
)
kl_only = aux["layer_0.routing_kl"]
kl_only.backward()  # 此处绝不加上 LM loss

assert attention.q_proj.weight.grad is None
assert attention.k_proj.weight.grad is None
assert x_attn.grad is None
assert attention.q_idx_proj.weight.grad is not None
assert attention.k_idx_proj.weight.grad is not None
# .abs().sum()>0 只用于受控非退化输入，不能作为全部合法输入的公理
```

**历史测试证据（本轮未执行）**：`test_fixed_support_routing_kl_has_expected_gradient_ownership` 使用固定块验证 KL-only 的 Index 非零、Main 和输入无梯度；`test_fault_without_teacher_detach_makes_main_gradient_eligible` 在受控测试中移除 teacher detach，使 Main q/k 收到非零梯度；`test_fault_without_index_input_detach_reaches_shared_input` 绕过 Index 输入 detach，使 `x_attn` 收到非零梯度。另有 `test_zero_routing_weight_disables_index_update` 使用 `main_loss + 0 * KL`，会看到 Main 梯度和 Index **存在但全零**的梯度，它**不能**冒充 KL-only owner probe。

**诊断时应能回答**：若 KL-only 的 `q_proj.grad` 出现非零，优先查 teacher detach；若 Main q/k 仍 None 但 `x_attn.grad` 非零，优先查 Index 输入 detach；若固定块时 Index grad 为 None，查是否错误跳过了 Index scorer/未请求 KL，之后才排查零梯度的退化输入。

来源： [C04 源码](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/routing_kl.py)、[C04 standalone 测试](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_routing_kl.py)、[C04 integration 测试](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_routing_integration.py) 与 [C04 历史 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C04/progress.md)。

## B. Exact resume：相同权重，下一步训练仍能分叉

### B1. 明确安全点与模式阈值（构造值 `warmup_steps=2`）

`global_step=s` 表示已完成 **s 次 optimizer 更新**。在完整执行 `optimizer.step()`、`scheduler.step()`、`global_step += 1` 后，才能将 model/optimizer/计数与下一次 RNG、数据游标视为同一**安全保存点**。不能在 optimizer 已更新但 step 未递增时保存并声称精确恢复。

| 安全点的 step | 下一次 forward | 再完成一次更新后 | 判别 |
|---:|---|---:|---|
| 0 | FULL | 1 | 初始 warmup |
| **1** | **FULL** | **2** | 从 step 1 恢复后**仍**做第二次 FULL |
| **2** | **SPARSE** | **3** | `step == warmup_steps`：首次 SPARSE |
| 3 | SPARSE | 4 | 切换以后保持 SPARSE |

```text
uninterrupted: s0 FULL → s1 FULL → s2 SPARSE → s3 SPARSE

split/reload:  s0 FULL → [save s1] → 构造对象 → load all state
                                    → 恢复 RNG/data cursor
                                    → s1 FULL → s2 SPARSE → s3 SPARSE

wrong restore:
 A. 先恢复 global RNG → 随机初始化运行对象 → 下一随机量错位
 B. 只加载 model weights → Adam moments/step、scheduler、数据状态未恢复
 C. 将 mode=FULL 作为独立持久状态 → 与已恢复 s=2 要求的 SPARSE 冲突
```

**以上三条 wrong restore 是本轮构造的故障链，不是三个均已历史测试通过的 fault。** 旧版课程包曾提出存储 mode；最终 C05 选择 `mode=f(global_step,warmup_steps)`，这是有版本区别的设计，不可混成一个现行合同。

### B2. 真实源码里“最后恢复 RNG”究竟在哪里？

| 恢复顺序 | 实际保存/恢复合同 | 如果缺失 |
|---|---|---|
| 1. **构造** model、optimizer、scheduler/scaler（若有）、data generator | 让任何可能消费随机数的对象先初始化 | 若先恢复全局 RNG，后续初始化会消耗本应供下一次训练使用的随机序列 |
| 2. **加载** checkpoint，检查 resume-compatible config | `load_checkpoint` 加载 model/optimizer/scheduler/scaler，且**函数内部恢复 global RNG** | 只加载 model 等于新实验初始化；Adam moments、scheduler 不匹配 |
| 3. **恢复** TrainerState 与数据 generator | 从返回 payload 重建 step；外层 `data_generator.set_state(...)` | 游标重置造成下一 batch 不一致 |
| 4. **重新计算** mode | `main_mode_for_step(global_step,warmup_steps)` | 独立 mode 可能过时或与 s=2 冲突 |

准确的时序是**对象构造先于 global RNG 的恢复**，不应误写成 `load_checkpoint` 只返回 RNG、由调用方最后统一恢复；后者与冻结的 `checkpoint.py` 实现不同。`data_generator` 是由外层设置，不能把两个恢复动作写成同一个 API 内完成。

### B3. 必须比较什么，哪些已经在历史测试覆盖？

| 字段 | uninterrupted vs split/reload 的正确预期 | 断言类型及证据 |
|---|---|---|
| 下一批训练数据 identity | 相同 data-generator cursor → 下一随机 batch 一致 | **测试源码**在训练中消费独立生成器；历史受控 fault 会检测游标重置 |
| 实际 mode sequence | `full,full,sparse,sparse`（阈值 2） | **测试源码**通过 forward pre-hook 观察参数，而非只计算 policy |
| Adam optimizer moments/step | 对应参数的状态完全相等 | **测试源码**深度递归比较 state_dict |
| scheduler / scaler | 使用时 state 应一致；当前单层测试 scaler=None | **测试源码**比较 scheduler；不能声称此测试实测 scaler 非空 |
| global RNG | 真正参与训练的 Python/Torch RNG state 一致 | **测试源码**消耗 RNG，并比较最终 state；历史 fault 检测跳过恢复 |
| model/TrainerState | 参数与计数完全相等 | **测试源码**用 `torch.equal` 与嵌套状态比较 |

**历史覆盖**：单层 `tests/test_msa_exact_resume.py` 真实编写了 `split_step in [1,2,3]` 的 uninterrupted/split-reload 比较；历史 C05 Progress 报告 **3 splits passed**，以及 skipped RNG restore 和 reset data-generator 两种受控故障被检测。**不应推导**测试过提前恢复 RNG 的所有顺序错误、model-only init 反事实、独立 mode 冲突。也未证明任意崩溃点、原子写盘或分布式多 rank 恢复。

**可重新执行的判断**：即使相同模型权重，若 optimizer Adam 一阶/二阶动量或 step 被重置，下一参数更新通常会分叉；若 data cursor 重置，下一批数据会不一致；若 RNG 提前恢复后又被模型初始化消耗，后续随机量错位；若 s=2 使用旧 mode=FULL，执行路径直接错。以上是状态因果预测，而非新跑出的 stdout。

来源：[C05 mode](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/mode.py)、[checkpoint](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py)、[C05 exact-resume 测试](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/tests/test_msa_exact_resume.py)、[C05 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/findings.md)、[C05 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C05/progress.md)。

## C. 最少三项再进入任务

1. **Grad-leak**：在 KL-only 中移除任一 detach，先写出 Index/Main/backbone 的 `None / zero / possible nonzero`，再用一个非退化 selected support 验证；不得引用 LM-loss 的梯度作证。
2. **Warmup 边界**：给定 `warmup_steps=2, global_step=1`，先说明下一次 FULL、完成更新后 step=2 才第一次 SPARSE，并指出记录在何时保存才构成一致 safe point。
3. **Resume RNG/cursor**：对连续与 split/reload 的下一 batch、optimizer moments、RNG 和 model state 设计 exact 对照；若只同权重而数据不同，必须判为**非 exact resume**。

**阅读路径**：日常以 [W03 主手稿](REVIEW_CANDIDATES.md) 为 Main；本文件只在需要排查梯度泄漏或恢复时进入。更完整的事实和版本见 [CLAIMS](CLAIMS.md)、[SOURCES](SOURCES.md)。本轮无 GPU 重跑，不记录“学习者已通过无提示测试”。
