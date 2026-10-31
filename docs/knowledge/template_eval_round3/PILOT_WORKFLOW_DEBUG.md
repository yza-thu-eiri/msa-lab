# Template v3 的新材料 Pilot：真实代码调试工作流

> **材料选择**：冻结的 [PYTEST_DEBUG_WORKFLOW.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/PYTEST_DEBUG_WORKFLOW.md)。它未参与 W01–W07 “哪种总结结构更好”的七类归纳；来源原本是工程工作流，而非一份新的 MSA 算法课程。这里不重写源码、不运行 pytest；所有故障场景标为构造示例，不能冒充当时真实失败。 
>
> **类型判定**：**P / 操作流程与排错协议**。读者要重新执行的是“选择测试通道→在真实实现中定位第一处语义错误→缩小证据→让 learner 修正→验证”，不是用数学 M 型或架构 A 型强行代替。Template v3 的开放类型条款因此可以直接接纳本材料。
>
> **唯一 Main**：本文件。没有必要给同样内容再生产 Quick 和 Deep；如需要快速上手，直接从“一个完整案例”开始。

## 1. 为什么还需要这个工作流？

调试中最容易浪费时间的不是“不会写 pytest”，而是三个不同的问题被混在一起：

1. **测试驱动器坏了吗？** fixture、输入、设备与 shape 可能已经错。
2. **真实实现哪一步坏了？** 找到第一个错误的 semantic transition，而不是笼统说某个测试失败。
3. **哪个测试的失败应该算 blocker？** `learning_debug` 的预期失败，与稳定 `tests/` 的回归失败不是一回事。

这就是源文的主要工作合同：**pytest 创建确定性的诊断输入，调用真实 `src/msa_lab/`，调试器断在 learner-owned 函数内，检查 shape/value/dtype/device，定位第一个不正确的转移**。不能为了方便维护 notebook/scratch 中的复制实现并拿它的 PASS 冒充源码 PASS。

## 2. 四条测试通道不能混成一个 PASS

| 测试通道 | 应承担的职责 | 看到失败怎么办 |
|---|---|---|
| `learning_debug/` | 高信息量断点/定向错误定位 | **可以预期失败**，结合断点回到真实函数 |
| `learning_tasks/` | 章节 read-only 语义合同/验收 | 正在实现时可失败，完成该阶段后作为验收门 |
| `tests/` | 稳定基线回归 | 理应保持绿色；这里失败不应用“练习还没写完”掩盖 |
| `learning_transfer/` | 下一层鲁棒性/成熟度检查 | 可选，失败不能自动升级为当前章核心 blocker |

源文还说明：VS Code Test Explorer 默认发现稳定的 `tests/`；其他通道通过命名任务运行。不能根据 Test Explorer 全绿推断章节 active task 通过。

## 3. 一个完整、可复演但尚未运行的故障案例

**构造情境（不是历史事实）**：P1-C01 的 support 生成函数处理 `block_ids`，用户说“有时 padding 的 `-1` 会让 `group_mask` 错误变 True”；稳定 `tests/` 可能仍是绿色的。

```text
symptom
  learning_debug case 指出不该可见的 key 被标 True
  ↓
先验证输入合同
  block_ids 是否合法? -1 是否尾部? dtype/device/shape?
  ↓
断在真实 src/msa_lab/contracts/support.py
  观察 selected block ID → token index → scatter target → bool mask
  ↓
定位第一个错误转移
  假设: -1 被 clamp 到 0 以后忘记使用原 valid flag 过滤写入
  ↓
只改最窄的 learner-owned 实现位置（经过 learner 授权）
  ↓
重跑该 learning_debug driver → 对应章节 acceptance → 稳定 tests/
  ↓
记录真实执行命令/exit code/变化的 key 位置与 invariant
```

对应的调试器 Watch 可以查看 `block_ids[0,5,0]`、`tuple(token_ids.shape)`、`torch.where(group_mask[0,5,0])[0]`、`group_mask.any(dim=-1)`。这些检查点**直接来自源工作流**。

**重要条件**：这里“clamp -1 后未过滤”只是一个有诊断力的**故障假设**；必须实际在断点看到相应中间值，才能认定原因。不要未运行就说历史实现真的存在这个 bug。若原输入 `block_ids` 非法，应先归因输入/fixture，而不是立刻修改实现。

## 4. 从 P1-C01 迁移到 P1-C04：更换对象，不更换调试逻辑

P1-C04 的最小调试单位是**单个 query/KV group 的一行梯度**，不是整套多层训练。

| 先看什么 | 示例对象 | 首次错误应如何定位 |
|---|---|---|
| support 与 selected indices | `selected[M]`、`K/V_sel[M,D]` | 原 token 位置还是 gather-local 位置？ |
| 反向中间量 | `dP[G,M]`、`dS[G,M]`、`dK_sel[M,D]` | softmax 的 key-reduction 轴是否正确？ |
| 原位置写回 | `grad_k[B,N,Hkv,D]` | 多个 query 贡献是否被累计而不是覆盖？ |
| 证据检查 | gradient-row diagnostic → one-token boundary → acceptance | 没到边界任务时不要提前打开全部 acceptance assertions |

**迁移原则**：问题变成梯度，不代表要复制一份新的 Reference 到 notebook。保持真实代码调用，使用 `learning_debug` 的确定性输入和断点观察“第一个语义变坏的状态”。

## 5. 一次 Codex 求助只能带最小有效证据

源文给出的请求结构可以直接沿用：

```text
Current checkpoint:
My intended semantics:
First failing test:
Full traceback:
Observed shapes/values at the breakpoint:
My explanation:
Requested hint level (H0–H5):
```

先说明自己认为发生了什么，再问“第一个真正阻塞 correctness 的问题”。不应因为某个辅助程序失败就让 Codex 整体重写 learner-owned 函数。Source 中也没有要求每次都用最大提示等级。

## 6. 三个新情境：用来检测本协议是否能迁移

**P1｜错误归属**：Test Explorer `tests/` 绿，但 `learning_tasks/` C04 test 红。能否直接宣布 C04 Gate PASS？正确动作是什么？

**P2｜重复实现**：Notebook 中复制的 backward PASS，仓库真实 `src/msa_lab/reference/gathered_sparse_backward.py` 仍失败。哪一份是接受性证据，下一步应该把断点放哪？

**P3｜误用较远成熟度**：`learning_transfer/` 的 FP16 边界例失败，当前 C04 float64/fp32 correctness 已过。是否必须阻止 C04 核心语义冻结？何种事实会改变这个判断？

**自核要点**：P1 不能，仅稳定 baseline 绿而 task lane 红；应按 active Task 定位失败。P2 以真实实现+真实 pytest 为准，复制品通过不替代源码；断点在第一个变坏的中间梯度。P3 视正式 Gate 定义，不自动把可选 transfer fail 变成当前核心 blocker，但应登记未通过的成熟度边界。

## 7. 出口与证据

完成一次调试记录应最少包含：**实际运行的命令**、实际 stdout/stderr/exit code、先后观察到的 shape 与第一个错点、最小 patch 及回归结果。若没有真实运行，就只能标 `CONSTRUCTED_WORKFLOW_EXAMPLE`。

**本 Pilot 的结论边界**：只证明源工作流能按 P 型的“事件→决策→检查点→证据”组织成可复演的学习资料；没有新启动 VS Code、pytest、CUDA，也没有用户在新情境中的作答记录。

**与 W01–W07 的联系**：W01 的 C04 梯度、W02 的 support 合同仍属于各自的数学/算法事实；本 Pilot 只抽取“如何用测试与断点定位真实实现”的**横向工程工作法**，不再复制全部公式和合同。
