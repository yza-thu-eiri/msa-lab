# Raw Block Selection 与 Effective Causal Support

**核心命题（math / code-contract）**：raw block IDs 只是被选的块元数据；实际读取的 token 必须进一步经过块展开、序列边界和 causal visibility 交集。

`Index score → causal BlockMax → top-k（local 占 k 内一个名额）→ canonical block_ids / valid_count → effective token support → selected K/V → Main O/LSE`。

**关键约束**：有效 block ID 无重复且升序，-1 只在无效尾部；相同 raw block 在不同 query 下可能有不同的可见 token 子集。Selection 的排序目标和运行时物理调度目标并不相同。

**相关**：[执行成本](execution-cost.md)解释支持集大小怎样影响真实 IO；[Routing 证据](routing-evidence.md)解释在同一有效支持集上对齐 teacher/student。

**Policy vs objective 的证据边界（source-reported offline counterfactual）**：强制当前 local block 能避免刚过 block boundary 时只有很少 causal local token 的 recency hole；然而在 C06 的冻结 layer1、top_k=2、block16、单层离线对照中，forced/unforced Coverage 分别为 0.957631/0.961279，NTP loss 为 1.656358/1.653112。结构约束有动机，不等于当前质量目标最优；同预算的 mass-Oracle 更高 coverage 也不能自动降低 NTP。参见 [Router 证据](routing-evidence.md) 和 [Router 主案 V](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L721)（`source-reported offline counterfactual`）。

**来源**：[P1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md)（`math`）；[P2-C02](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C02_SELECTION_DESIGN_TASK.md)（`code-contract`）。