# Round 3 · 七类知识、21 道新条件任务

> 这是**冻结后的新参数/新组合**，不是严格 OOD 或人类延迟测验。原 W01–W07 不可针对题目再训练/修订。题目答案见 [ANSWER_KEYS.md](ANSWER_KEYS.md)，后续真人测试将另出题。

## W01 · 数学/梯度

### M01｜共享 KV 的新 GQA 组合

单组 G=3、M=2、D=1；三个 Q head 的 P 为 [0.2,0.8]、[0.5,0.5]、[0.6,0.4]，dO=[1,2,-1]。计算两个 selected V 的 dV；为什么跨 query 的相同原 token 仍须累加？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### M02｜单 key 的 O 与 LSE 双路径

单个有效 key，S=[2]，P=[1]，dO=3，另有可选 grad_lse=2。写出仅 O 路径和同时启用 LSE 路径的 dS，指出 dQ 是否必非零。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### M03｜原 token 写回冲突

两个 query 都选到原 token 5；再假设单次 advanced index 出现重复 token5。哪些 += 可以按顺序累加，哪些不能默认正确？给安全替代。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W02 · 算法/接口

### I01｜新的 local/tie/invalid 组合

N=11、Bk=3、q=7、k=4，Midx=[0.6,0.6,0.1,-inf]，local=2。求 ranking top-k、canonical block_ids、valid_count 和实际 support。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### I02｜BlockMax 先裁 causal 的必要性

q=6,Bk=4，未来 key7 的分数=100，key4–6 全都小于1。若先取 block max=100，再对最终 metadata 做 causal 裁切，为什么不等价？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### I03｜Real/Fixed 故障隔离

Real support vs masked-dense 不同；known-good fixed support 时 Main vs masked-dense 一致；另一个 same-support Main/Oracle 又不一致。如何分别定位 selection、Main、contract 问题？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W03 · 梯度与状态

### S01｜同时去掉两次 detach

KL-only 下同时去掉 teacher probability detach 和 Index x_attn detach；Main Q/K、Index Q/K、共享 x_attn 是否可连通？零梯度是否代表断链？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### S02｜warmup=3 新边界

warmup_steps=3，checkpoint 于 global_step=2 的 optimizer safe point 保存。恢复后下次 forward mode？该次更新后 s=3 再下次 mode？独立保存 mode=FULL 有何风险？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### S03｜同权重非 exact resume

同模型权重但重建 AdamW、重置 data generator、global RNG 恢复后又随机初始化。列出最先分叉的量和 uninterrupted/split 断言。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W04 · 实验诊断

### D01｜KL 平台的竞争解释

Index 参数动、train KL 平台，但 full-pool eval 轻微下降且 teacher 变化。列至少三个竞争假设、最窄优先 probe，以及不同结果如何更新解释。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### D02｜8-row vs 32-row objective 错配

A 在8-row训练 KL=0.10；B 在32-row eval KL=0.20。能否由此说 A 优于 B？怎样匹配比较条件？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### D03｜seed 和 precision 的推断权限

旧记录 train seed=2026，代码似乎 generator seed=train seed+1；BF16 平台与 FP32 frozen-weight replay 不同。哪几项是已证，哪几项要查原始运行配置？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W05 · 数学功能实证

### MD01｜同 dropped mass、不同 Value

固定 query/scores/support，m=0.2。分别令 μS=4, μdiscard=-1 与 μS=μdiscard=4，求 O_sparse−O_full，并解释为何不能直接预测 NLL。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### MD02｜Coverage 更高但 NLL 恶化

相同预算和 mandatory local，A Coverage=.95、B=.97；目标 label0，A logits=[2,1]、B=[1,2]。能否认为 B 的 NLL 更低？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### MD03｜same-θ gap 与 cross-θ gap

θA full1.30 sparse1.50；θB full1.40 sparse1.45。求 g(θA),g(θB)；为何 sparse(B)-full(A) 不是执行差距？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W06 · 系统状态与决策

### A01｜同 step 双 checkpoint

两个 step20000 checkpoint 主参数与 Adam moments 不同。能否合并状态？若只要 layer0 Index 初始化，怎样保持唯一权威而不冒充 exact resume？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### A02｜四态连续交互

同 checkpoint/样本/precision，FF=1.400,SF=1.420,FS=1.390,SS=1.415。求 I=SS-SF-FS+FF；support 不变能否否定连续层间传播？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### A03｜新 schedule 累计代价

同步到目标Q用100步×2 units；分阶段60步×1.5加40步×1.3，第二跳较小。计算两成本，说明仅凭第二跳能否选择。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

## W07 · GPU 执行

### H01｜8-lane 子组 Shuffle

逻辑宽度8、lane0..7 输入1..8，按 delta4,2,1 reduction max，写出 lane0 每轮来源集合；为什么原32-lane mask 不应直接照搬？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### H02｜Hillis–Steele 旧读新写

x=[1,3,0,2]，推距离1、2 后 inclusive scan，指出两个 barrier 分别阻止什么。

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

### H03｜Blelloch down-sweep 写入顺序

x=[1,2,1,2] 求 exclusive scan；如果先改写 left 再取 old left-sum，哪种结果会错？

**答题要求**：给必要中间步骤和限制条件，不能只列最终数字。

