# Round 3 · 新条件任务的来源约束与判分要点

> 数值为本次构造的题设，不冒充原始 run。来源锚定 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。下列是 reviewer 答案规则，不表示 learner 已答对。

## W01 · 数学/梯度

### M01｜共享 KV 的新 GQA 组合

**必要答案要素**：dV=P^T dO=[0.6,1.4]；先沿 G 收缩，再按原 token 在不同 query 的路径累加。

**冻结源码/文档出处域**：P1-C04 backward；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### M02｜单 key 的 O 与 LSE 双路径

**必要答案要素**：仅 O 的 softmax dS=0；LSE 传入梯度时 dS=2；dQ 是否非零还要看 K。

**冻结源码/文档出处域**：P1-C04 LSE；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### M03｜原 token 写回冲突

**必要答案要素**：跨 query 多次明确相加可按逻辑累积；一次高级索引重复写入不保证正确，使用 index_add_/scatter_add_；未选位置始终零。

**冻结源码/文档出处域**：P1-C01/C03/C04；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W02 · 算法/接口

### I01｜新的 local/tie/invalid 组合

**必要答案要素**：临时 local=+inf；ranking IDs [2,0,1,3]；无效 block3 经 Nb=4 sentinel 排尾；canonical [0,1,2,-1]；count=3；support 0..7。

**冻结源码/文档出处域**：P2-C01/C02 selection.py / support.py；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### I02｜BlockMax 先裁 causal 的必要性

**必要答案要素**：必须 token score 先 mask key>q 再 block max，否则未来 token 错误提升 relevance、影响跨块排序；后置 metadata 裁切不可逆。

**冻结源码/文档出处域**：index_blockmax.py；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### I03｜Real/Fixed 故障隔离

**必要答案要素**：real→fixed replay 区分 producer/consumer；known-good fixture 固定合法元数据；same-support differential 比同 support O/LSE；不能推断 Router 最优。

**冻结源码/文档出处域**：P2-C03 Closure；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W03 · 梯度与状态

### S01｜同时去掉两次 detach

**必要答案要素**：两条路径均可导；Main 通过 teacher、Index 通过 student、共享输入通过两者；图连通≠必非零，None≠zero，单独 KL backward。

**冻结源码/文档出处域**：routing_kl.py / msa_attention.py；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### S02｜warmup=3 新边界

**必要答案要素**：s=2 下一次 FULL；完成更新到3后下一次 SPARSE；由 global_step 推导、不要保存冲突 mode，不在半次更新保存。

**冻结源码/文档出处域**：mode.py / exact-resume test；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### S03｜同权重非 exact resume

**必要答案要素**：Adam moments/step、下一 batch、RNG、scheduler/mode sequence 等可能分叉；比较参数不够，要比较全状态和下一步。

**冻结源码/文档出处域**：checkpoint.py / exact-resume test；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W04 · 实验诊断

### D01｜KL 平台的竞争解释

**必要答案要素**：区分有无有效梯度、moving teacher、局部过拟合、函数输出/row-level抵消；优先 frozen teacher、同 pool/precision/step 的 matched replay。

**冻结源码/文档出处域**：C06 B2.5 Findings；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### D02｜8-row vs 32-row objective 错配

**必要答案要素**：不能，不同 measured objective；共同 pool、teacher、样本、dtype、训练曝光量/optimizer steps 与 seed 条件需要核对。

**冻结源码/文档出处域**：C06 R6/R8；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### D03｜seed 和 precision 的推断权限

**必要答案要素**：代码关系不直接证明旧 run 实际 generator seed；固定权重 FP32 replay 不是 FP32 全程训练；严格区分配置报告、实物、测量协议。

**冻结源码/文档出处域**：C06 seed/precision limitations；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W05 · 数学功能实证

### MD01｜同 dropped mass、不同 Value

**必要答案要素**：第一种差=1，第二种差=0；依赖 Value 条件均值差与后续 logits，要求同 scores、0<m<1。

**冻结源码/文档出处域**：C06 token effects / W05 v4.1；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### MD02｜Coverage 更高但 NLL 恶化

**必要答案要素**：不能；A NLL=log(1+e^-1)，B=log(1+e^1)，B 更差；构造对照不声称历史模型实际生成该 logits。

**冻结源码/文档出处域**：C06 Oracle/NLL；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### MD03｜same-θ gap 与 cross-θ gap

**必要答案要素**：gA=.20,gB=.05，差减少.15；sparse(B)-full(A)=.15 同时改变权重与执行条件；训练适应归因还需完整起点对照。

**冻结源码/文档出处域**：C06 stage100/trajectory5；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W06 · 系统状态与决策

### A01｜同 step 双 checkpoint

**必要答案要素**：不能因为步数相同就合并 optimizer；声明唯一权威，Index model-only init 与完整 resume/mode intervention 区分。

**冻结源码/文档出处域**：C07 authority；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### A02｜四态连续交互

**必要答案要素**：I=.005；interaction 非加性，不能由符号直接断言放大；support 不变仍可有 activation 连续扰动。

**冻结源码/文档出处域**：C07 four-state；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### A03｜新 schedule 累计代价

**必要答案要素**：200 vs142 逻辑成本；只有同目标Q、相同 eval/precision/horizon 才公平，不能把 proxy 当 GPU wall time。

**冻结源码/文档出处域**：C07 schedule；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

## W07 · GPU 执行

### H01｜8-lane 子组 Shuffle

**必要答案要素**：{0,4}→{0,2,4,6}→{0..7}，最终8；实际 mask/width 与参与线程合同需核查，其它 lane 不等于都得到完整 max。

**冻结源码/文档出处域**：P3 S08 warp reduce；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### H02｜Hillis–Steele 旧读新写

**必要答案要素**：[1,4,3,2]→[1,4,4,6]；阻止覆盖尚未读取旧值、阻止下一轮读取尚未完成的新值。

**冻结源码/文档出处域**：P3 S08 scan；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

### H03｜Blelloch down-sweep 写入顺序

**必要答案要素**：[0,1,3,4]；先 t=old left sum，再 left=parent prefix，right=parent prefix+t；否则右分支前缀少一段。

**冻结源码/文档出处域**：P3 S08 Blelloch；需要更强事实结论时应另在固定 SHA 下核对具体文件/函数/原始记录。

