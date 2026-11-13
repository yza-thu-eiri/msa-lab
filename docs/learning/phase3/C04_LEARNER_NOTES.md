# P3-C04 Learner Notes · S01–S03

> 本文件是 learner 的精炼复习入口，不是逐轮聊天记录。S01/S02 机制说明保留其学习时原貌；S03 已有真实 GPU correctness 证据。详细错误诊断与闭卷复习见 [C04 S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md)，进度以 `docs/course_context/CURRENT_STATE.md` 为准。

## S01 · Sparse Main 的系统边界与 Ownership

### 核心模型

~~~
C03 Index:
  Qidx/Kidx → Index QK → causal BlockMax → Midx

C03 Selection:
  Midx → Top-k + local forced + canonicalize
       → block_ids / valid_count

C04 Sparse Main:
  Qmain + block_ids / valid_count
    → selected block → token IDs
    → gather Main K/V
    → Main QK → causal/tail mask
    → per-head online softmax → PV
    → O / LSE
~~~

C03 的 Index QK 与 C04 的 Main QK 是两次不同目的的计算。C04 不消费 Midx，只消费最终 block_ids/valid_count。C04 不重做 Index、BlockMax 或 Selection。

### Ownership

- 第一版一个 CTA 负责一个 (b,q,hkv)。
- 组内 G=Hq/Hkv 个 Query Heads 共享这个 row 的 K/V 和 selected support；每个 Head 有独立 Q、Score、Softmax 状态、O 和 LSE。
- 不同 Query 的 selected support 可以不同，因此不能假设多个 Query 共用一套 K Tile。
- CTA 内可以用循环处理很多 Selected Blocks；CTA 工作量大不等于同时把所有 Key/Score 放进片上。跨 Selected Block 的 Online State 依赖决定首版顺序更新。
- CTA 内的 Tile/warp/lane 映射不是由逻辑 Tensor shape 或 num_warps 单独推断出来；S03 实现、S05 编译证据再核对。

### 延后假设

KV-outer 可能让多个 Query 围绕相同 K/V Block 组织，改善 K/V 复用和 dot M 轴填充；但它也需要处理不同 Query support 与结果状态归属。它是后续架构假设，不是 C04 当前 baseline。

## S02 · Sparse Main 的 Tensor/Dataflow 设计

### 最重要的轴关系

对一个 (b,q,hkv) CTA：

- G：GQA group 内的真实 Query Head 轴。
- D：每个 Q/K/V 向量的特征维度。
- BLOCK_N：当前计算轮的 Key Token 轴。

QK 收缩 D：

Q[G,D] @ Kᵀ[D,BLOCK_N] → Score[G,BLOCK_N]

Softmax 对每个真实 Head 沿 BLOCK_N 归约。

PV 收缩 Key 轴：

P[G,BLOCK_N] @ V[BLOCK_N,D] → O[G,D]

### learner 曾经混淆、现已纠正的心智模型

- Attention 权重 P 是对 Key Token 轴的标量权重集合。
- 每个 Key Token 的 V 是一个 D 维向量，不是一个标量。
- 输出 O 是这些 V 向量按 P 加权求和后得到的一个 D 维向量。
- 因此 acc[G,D] 保存的是尚未除以 l[G] 的 Value 加权累计向量；它不是按 Key 位置保存的概率或中间 V 列表。
- m[G]、l[G] 每个真实 Head 各一个标量；acc[G,D] 每个真实 Head 各一个 D 维向量。

### Gather 与 Mask

- metadata slot、block ID、token ID 是三个不同层次的索引。
- Block 内 token 地址连续；Block 之间根据 Query 的 Selection 跳跃。
- 同一 Token-valid 条件同时用于 K/V Load 和 Score Mask；无效 Load 填 0，无效 Score 填 -inf，避免 0 填充值参与 Softmax。
- 首版每轮处理完整 Selected Block；C03 canonical metadata 保证每个有效 Block 至少含一个当前 Query 可见 Token。未来若将 Block 拆成更小 Tile，子 Tile 可能全无效，应跳过而不是执行全 -inf Softmax。

### Online State 与计算表达

- m/l/acc 跨 Selected Block 保留；每轮依照 Online Softmax 公式更新并重标定。
- QK/PV 首选 tl.dot；Softmax 的 max/sum 仍是 reduction。
- D 是 Value 特征轴，所以 PV 后保留 D；Key 轴在 PV 中被归约掉。
- 语义状态是 [G] / [G] / [G,D]。物理 Dot Tile 可使用更大的 M 轴并对非真实 Head 行 padding；padding 行不能写回，也不能造成全 -inf 的 NaN 状态。

## S02 已确认的第一版候选

| 项目 | 候选 |
|---|---|
| CTA owner | (b,q,hkv) |
| 每轮工作 | 一个完整 Selected Block |
| Loop bound | valid_count |
| QK/PV | tl.dot |
| Online state | FP32 m/l/acc |
| GPU Fixture | B=1,N=34,Hq=4,Hkv=2,G=2,D=64,block_size=16,Ksel=2 |
| Dot Tile | BLOCK_M=16,BLOCK_N=16 |
| Warp | num_warps=4 |
| Q/K/V | FP16 |
| O/LSE | FP16 / FP32 |
| C03 metadata | block_ids/valid_count 均为 int64 |

上述 Tile、Warp 与精度路径是待编译和正确性验证的首版候选，不是性能结论。

### 固定支持集主 Fixture

每个 KV group 使用相同的 metadata pattern，Q/K/V 数据保持独立：

| q | block_ids | valid_count |
|---|---|---:|
| 0–15 | [0,-1] | 1 |
| 16–31 | [0,1] | 2 |
| 32 | [0,2] | 2 |
| 33 | [1,2] | 2 |

N=34、block_size=16，共 3 个数学 Block。该 Fixture 覆盖不同 Query support、local 强制入选、-1 padding、causal 与序列 tail。

纸面锚点 N=11,q=9,block_size=4,block_ids=[0,2,-1]：Block 0 展开 [0,1,2,3]；Block 2 展开 [8,9,10,11]；因果后有效 Token 为 [0,1,2,3,8,9]。

## S03 · 已验证的学习结果（2026-11-12）

- Learner 自己完成 CTA `(b,qtoken,hkv)`、GQA Head 映射、Selected Block Gather、QK/Score Mask、FP32 Online `m/l/acc`、PV 和 O/LSE Store；没有交由 Codex 重写核心算法。
- `n34`（G2）与 `n256`（G8、不同 Query/KV group 的 support）在 A4000/SM86 上两份 Oracle O/LSE mismatch 都是 0、Kernel O/LSE mismatch 都是 0，exit code 均为 0。源码、环境和完整日志见 `runs/p3_c04_sparse_main_learner/`，归档提交 `56a3fad`。
- 最重要的复习点不是再手写整个 Kernel，而是能脱离代码重建：固定 Query Token 时 M 轴是 Query Heads；Slot→Block→Token 的索引；Load Mask 的 0 与 Score Mask 的 `-inf`；空 Head 的 `m_safe/l_safe`；`alpha[:,None]` 的广播；O 与 LSE 的不同 Shape。
- **学习问题必须入 Git**：具体错误与成因、导师引入的混乱、R1–R8 闭卷题、复习间隔和评分口径均在 [S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md)，不能只留在对话里。

## 当前证据边界与下次入口

S01/S02 设计已完成，S03 固定支持集 **correctness PASS**。但真实 C03 producer 的动态集成、`B>1`、full-support 对 Dense、Profiler/TTGIR/PTX/资源与性能均未验收；C04 Chapter Gate 未通过。2026-11-13 的 R1/R3/R4 已复习并记录到 [S03 Error Review](C04_S03_LEARNER_ERROR_REVIEW.md)，其中 R4 无提示 PASS；S04 已启动设计，但尚无 B>1 或真实 C03 动态集成的 GPU 正确性证据。当前从 [S04 Start Card](../../course_context/courses/phase3/C04/S04_START_CARD.md) 与 [task_plan](../../course_context/courses/phase3/C04/task_plan.md) 继续。
