# W02 · V2_QA：新版恢复稿来源保真、类型匹配与自审

> 本次核验新 [V2_MAIN_REVIEW](V2_MAIN_REVIEW.md) 相对于冻结源事实及旧 `CLAIMS/QA`。全部数字示例系**手工构造并逐步推演**，不是历史实验输出；本轮不声称运行 `pytest`、`torch`、GPU、训练或真实 learner 无提示测验。

## 1. 关键来源复核（10 项）

| ID | 源位置（固定 commit） | 新稿主张和判别范围 | 自审结果 |
|---|---|---|---|
| V2-01 | [C01 公式](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md#L57) / [Index 实现](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py#L69) | `Qidx[B,N,Hkv,didx]`、`Kidx[B,N,1,didx]`，Kidx singleton 仅指 Index branch | PASS |
| V2-02 | [Index 实现 mask→pad→max](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py#L96) | causal `key≤q` 必须在 BlockMax 前；partial block `-inf` pad | PASS |
| V2-03 | [C02 总预算](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L7) | local 必须恰好一次，且在 `k` 内，不产生 `k+1` | PASS |
| V2-04 | [Selection rank](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L76) | local `+inf` 仅作用于临时 ranking；stable descending score tie 低 ID 优先 | PASS |
| V2-05 | [Selection validity](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L112) | `isneginf` 只把 `-inf` 标无效，`+inf` local 合法 | PASS |
| V2-06 | [Selection canonical](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py#L135) | 先 `Nb` sentinel 再升序、最后 `-1`；有效 ID 升序 | PASS |
| V2-07 | [support consumer](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L110) | 展开 block 内 token，再以 `inrange & causal` 得 exact support；`valid_count` 不数 token | PASS |
| V2-08 | [fixed validator](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py#L5) / [C02 output](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md#L28) | Phase1 consumer 允许任意顺序合法 ID，C02 producer 承诺更严格的 canonical 升序 | PASS |
| V2-09 | [C03 §3](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L119) / [Current model](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/model/msa_attention.py#L95) | Main/Index Parameter ownership、`detach` 是设计边界、fixed/real 于 `block_ids` 汇合 | PASS，C04 才做梯度证据 |
| V2-10 | [C03 §8/§11](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md#L575) | real-to-fixed exact equality，all-visible O `4.47e-8`、LSE `2.38e-7` 为**历史报告**；未等于 Kernel/训练或新测 | PASS（source-reported only） |

## 2. 两行构造样例的独立纸面一致性

**固定 `N=14,Bk=4,Nb=4,k=2`：**

- `q=9`：token score 的未来高分 9.0/9.5/12/13 经 causal 变 `-inf`，`Midx=[0.7,0.7,0.2,-inf]`；local=2；stable rank `ids=[2,0,1,3]`、values `[+inf,0.7,0.7,-inf]`；top ids `[2,0]`；canonical `[0,2]`；`valid_count=2`；support `{0,1,2,3,8,9}` 为 6 个。**与正文一致。**
- `q=1`：`Midx=[0.4,-inf,-inf,-inf]`；local=0；top `[0,1]`、values `[+inf,-inf]`；invalid `[false,true]`；sentinel `[0,4]` → canonical `[0,-1]`；`valid_count=1`；support `{0,1}` 为 2 个。**与正文一致。**
- 新题 `N=11,Bk=3,Nb=4,k=2,q=6`：local=2，`Midx=[0.5,0.5,0.1,-inf]`；top `[2,0]`，canonical `[0,2]`，support `{0,1,2,6}` 共 4 个。**与答案锚点一致。**
- 这是**手工条件演算 QA**，没有执行 `src/msa_lab/reference/index_blockmax.py` 或 `select_topk_blocks`。未来 PyTorch 验证应与源 Reference 输出逐项比对。

## 3. 适配性/去重/缺失核对

- 主类型 **I** 的必要元素：目标/shape ledger → 中间临时表示与 owner → 具体值的全链路 → 每步 invariant → 失败反例与最短测试 → real/fixed 汇合、未来 kernel 迁移 → 新情境题。**已覆盖**。
- 只建立一份 `V2_MAIN_REVIEW`，没有复制 P2 API Notes 的语法条目表或 C03 Closure 的完整章节结构；旧 `REVIEW_CANDIDATES` 仍保留作短入口。
- **事实区分**：C03 关闭时的 intended detach 不等于 C04 gradient probe；后续 FULL/SPARSE/KL 是冻结源码较新的能力，未倒填 C03 历史。
- **历史研究缺口**：没有原始 GPT 逐轮对话、未重跑旧测试/性能、未获取新 Kernel 或用户延迟保持证据。上述 `PASS` 只限材料忠实性和纸面自审。
- **本轮已执行的远端静态检查**：相对 W00 基线只看到 W02 目录下的 8 个新增文件，0 越界；新三份文件共 29 个固定来源 GitHub blob 链接、5 个相对链接，目标文件在相应远端 Git Tree 中均存在。未验证 GitHub 网页锚点在手机端的打开效果。
- **构造算例校验**：另用与 Reference 独立的小型 JavaScript 列表排序/筛选逻辑计算了两个案例，分别得到 q=9 的 canonical `[0,2]`/support `[0,1,2,3,8,9]` 和 q=1 的 `[0,-1]`/support `[0,1]`；这仅是示例一致性检查，**不等于执行仓库 Reference、pytest 或 GPU**。

## 4. QA 结论（不得等同用户验收）

| 维度 | 状态 | 理由 |
|---|---|---|
| `source_fidelity` | **PASS (document-level)** | 10 项重要源合同已对照，构造样例与历史实验数值明确分离 |
| `type_fit` | **PASS (I)** | 有形状、算法中间态、有效 support、fault test 和模块边界 |
| `recoverability_self_check` | **PASS (author self-check only)** | 新旧例子均能从给定值逐步重算；**未由 learner 闭卷验证** |
| `source_coverage` | **COMPLETE_WITHIN_W02_FIXED_SOURCES / PARTIAL_OVERALL** | 旧轮 5/5 必读 + 3 补充实现，V2 对要点再次核查；全量 GPT 和本地 runs 不在 W02 |
| `user_acceptance` | **PENDING** | 用户已认可 W02 旧整理方向，但尚未比较新版长期恢复效果 |
| `test_execution` | **NOT_RUN** | 未启动 pytest/GPU，历史 Gate 只引用原报告 |

**建议决策：`RESTRUCTURE`——保留旧稿速读，增加 V2 主文稿供需要重新实现的读者使用；最终选择由用户/W90 决定。**

## 5. 基于 Dispatch 的再修订 QA（2026-10-31）

本次是**保留原 V2 结构的定点增强**，不是推翻前面的来源核验与 RESTRUCTURE 结论。比较依据：[V2_DISPATCH](V2_DISPATCH.md)、[新版正文](V2_MAIN_REVIEW.md) 和冻结版 [Selection](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/selection.py)、[Index](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/index_blockmax.py)、[Support](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/contracts/support.py)、[Gathered Main](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/reference/gathered_sparse.py)。

| 检查项 | 新增或纠正 | 结论与限制 |
|---|---|---|
| 恢复是否停留在步骤表 | §2 增加 **单行无框架 API 的排序/无效位/规范化伪代码**和 support 转换骨架 | 现在可以从中间态推导控制流；不是仓库 PyTorch 实现替换 |
| Tie 的等价条件 | 用 `(-ranking[j],j)` 显式给出 score 降序 / ID 升序；说明无 NaN、原始块 ID 升序输入等前提 | 与冻结 stable descending 在这些前提下等价；没有宣称任意浮点特殊值都适用 |
| `valid_count` 和 sentinel 顺序 | 先从 top selected score 计算无效性与 count，再对 ID 使用 `Nb` sentinel 和 `-1` 尾部填充 | 符合 `selection.py` 的 C02-A/B/C |
| Support 的数据物化 | 区分教学 `set` 与真实 `block_ids_to_group_mask → scatter_add_ → where → gather`；不把逻辑 token 数当 GPU 读写量 | 与冻结 `support.py`、`gathered_sparse.py` 一致 |
| 故障隔离 | 将 real-to-fixed、known-good fixture、same-support Main/Oracle 三种对照拆开 | 能检测不同故障，但不从 fixed 正确自动推断 Router 最优 |
| 冷启动题答案遮挡 | 将原 §6 的答案从题目后移到文末 | 改善自主作答体验；用户还未实际答题 |

### 真实执行了哪些检查？

在独立的 Python 标准运行环境中，手工抄录正文的**解释性 Python 骨架**，对四组固定输入运行了断言：

| 用例 | 期望 `block_ids/valid_count` | 期望 effective keys | 结果 |
|---|---|---|---|
| `q=9,N=14,Bk=4,k=2`，tie+local | `[0,2]/2` | `[0,1,2,3,8,9]` | PASS |
| `q=1,N=14,Bk=4,k=2`，early invalid | `[0,-1]/1` | `[0,1]` | PASS |
| `q=8,N=14,Bk=4,k=1`，local-only | `[2]/1` | `[8]` | PASS |
| `q=6,N=11,Bk=3,k=2`，独立迁移题 | `[0,2]/2` | `[0,1,2,6]` | PASS |

**执行范围**：这些断言验证的是正文单行逻辑和示例内部一致性；**没有导入或运行 PyTorch Reference、pytest、CUDA、GPU，也没有让 learner 无提示作答**。未来若要提升到代码级 Gate，仍需在可用仓库环境执行原函数对照。

本次 `source_fidelity=PASS (checked source contracts)`；`type_fit=PASS (I)`；`recoverability_self_check=PASS (pseudocode / examples, not learner-tested)`；`user_acceptance=PENDING`；`source_coverage=COMPLETE_WITHIN_W02_FIXED_SOURCES / PARTIAL_OVERALL`。只修改 W02 新版正文及新版比较/QA，不动原 `REVIEW_CANDIDATES`、课程、源码或其他 worker。

## 6. 最终 Dispatch 独立复审与推送确认（2026-10-31）

> 复审对象：当前 `V2_DISPATCH.md`、`V2_MAIN_REVIEW.md`、`V2_COMPARISON.md`、`V2_QA.md`；事实锚点固定 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。本次**重新核读冻结版源代码**而不是仅检查上一轮自评结论。

| Dispatch 强制要求 | Review 的对应位置 | 本次复审 |
|---|---|---|
| 单一主类型 I（算法实现/接口），辅 C 数学 | §1 shape/owner → §2 全链路 → §3 错误测试 → §5 模块边界 | **PASS** |
| 完整示例：causal BlockMax → local top-k → stable tie → invalid → canonical IDs → support | §2 `q=9,N=14,Bk=4,k=2`、早期 `q=1` | **PASS**，样例从原 token score 开始，明确选中值、索引、计数和实际 token 数 |
| 区分 `-inf/+inf/Nb/-1` 以及 producer stronger/consumer broader | §2 标记用途，§4 契约非对称 | **PASS**，与 `selection.py` 和 `support.py` 一致 |
| Parameter/临时 Tensor/metadata/aux 及 fixed-selection bug isolation | §1、§5；real-to-fixed/known-good fixture/same-support Oracle 对照 | **PASS**，保留 C03 detach intended 与 C04 gradient evidence 的时间边界 |
| 从推导到可实现中间变量，不只是流程索引 | §2 单行解释性 Python skeleton 和边界 shape 表 | **PASS**，限定不是冻结 Reference/GPU 内核 |
| 至少三类真实学习目标的恢复/故障题 | §3 7 种失败反例，§6 新 `N=11` 迁移题，§5 同 support 对照 | **PASS**，尚无 learner 独立答题证据 |
| 不复制 C03 Closure，不删旧稿 | 原 `REVIEW_CANDIDATES` 保留，正文重点为手算重建和短错误测试 | **PASS**，新主文稿与旧四卡职责不同 |
| `V2_COMPARISON` 逐任务旧/新相对评估，含 F/T/R/X/N | Comparison §2–§5 | **PASS**，不声称是真实 GRPO 或记忆实测 |
| `V2_QA` 来源锚点和证据级别 | QA §1–§5 | **PASS**，保留原始 source-reported、no pytest/GPU/learner test 边界 |
| W00 共同祖先和唯一写入范围 | W00 → W02 Git diff | **PASS**，仅 `docs/knowledge/workstreams/W02/` 下 8 份新增文件，其他文件 0 修改/删除 |

### 本轮重新运行的最小算法一致性检查

取**与正文相同的** Python `select_one_row`、`effective_keys` 骨架，在独立 Python 解释器分别断言：

- `q=9, N=14, Bk=4,k=2`：`[0,2]/2`、support `[0,1,2,3,8,9]`；
- `q=1, N=14, Bk=4,k=2`：`[0,-1]/1`、support `[0,1]`；
- `q=8, N=14, Bk=4,k=1`：`[2]/1`、support `[8]`；
- `q=6, N=11, Bk=3,k=2`：`[0,2]/2`、support `[0,1,2,6]`。

**4/4 PASS**。这是解释性 Python 代码的单行验证，不是仓库 `pytest`、PyTorch Reference、GPU 或用户真实无提示测验。

### 本轮来源/链接静态检查

四份 V2 文件累计检查 **41 个 Markdown 链接**：其中 **33 个冻结 GitHub blob 引用**、**8 个本地相对链接**。目标源文件 9 个均存在于指定 commit；所有 pinned line anchors 均在对应原文件行数范围内；相对路径均在当前 W02 分支中存在。**未发现断链（0）**。未以浏览器逐一打开 HTTP 链接，不把文件路径存在等同于外部网页可用。

### 复审结论

`source_fidelity=PASS`（当前冻结代码与文档合同）；`type_fit=PASS`（I 类）；`recoverability_self_check=PASS`（文档与四组 Python fixture）；`source_coverage=COMPLETE_WITHIN_W02_FIXED_SOURCES / PARTIAL_OVERALL`；`user_acceptance=PENDING_FOR_V2`；`test_execution=PYTHON_EXPLANATORY_FIXTURES_ONLY`。

**决策：保留 RESTRUCTURE；无需再次整体改写。** 当前分支交付满足 Dispatch 的**文档与静态检查**完成条件，可以停留在 `knowledge/w02-p2-index` 供用户及 W90 审阅；不自动合并或更改正式课程。
