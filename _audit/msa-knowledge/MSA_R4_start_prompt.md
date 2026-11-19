# MSA 历史知识资产审计 · Round 4：工程链路与原始证据

仓库 yza-thu-eiri/msa-lab，正式 learn/phase3；审计产物仅写 audit/msa-knowledge-20261119 的 _audit/msa-knowledge/。先读取临时 README、R1/R2 原件、R3 教学承接矩阵/残余表/报告，核对正式远端 HEAD 固定 SHA（R3 30a03c751590f88d86da14ac001e875ecd20dbfd）；只查变化相关项。读 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、AI_INFRA_CURRICULUM，分开三代编号。不得改正式课程/源码、激活任务、运行 GPU、读取泄露当前 learner 目标设计的官方实现。历史论文可恢复机制定位；官方 repo 只能验证已授权/已冻结的公开合同，对未授权实现保留 gap，不偷看。

## 工程核查（只读、逐路径、逐 claim 证据等级）

1. R1 E-01–E-06，R2 K37–45/K53–64/K81–82/K88：现行 raw selection vs canonical（shape/dtype/ordering/-1/valid_count/duplicates/effective support）；冻结 reference caller、adapter、Layer/Index/Selection/Main、backend factory/dispatch；实际 stride/layout/shape/device/mask/precision，fallback、错误合同、execution marker，区别现行已运行与未来 P4 logical position/Nq≠Nk paged state。保留 frozen oracle。C05 只读教学合同和 C04 已冻结代码/证据，不做目标设计。
2. K01–03/K04–20/K45：原始论文 IO Eq13–16 assumptions/2-byte/OBuf/有效与 tile FLOPs，actual counter 与理想 bytes；反向 exact cover/CSR/descriptor/count-scan-scatter/histogram/slot count/unique writer、static chunks vs persistent dynamic claim。有无已实现 integrated analog？如不在树中，不断言无历史分支；P1 unsplit O/LSE/grad_lse vs split gradient 等价；uint/int、overflow、invalid/empty/duplicate/omitted/permutation、FP16/BF16/float64；区分 stable combine 与 dKV partial reduction。标清现行实现、partial contract、未来缺口，不能先给目标实现。
3. K16–19/K23–25/K63–74：实际 routing_kl score/prob/teacher detach、valid-row/group/layer reduction、BlockMax 与 per-block LSE 差别；重建同-support probability、KL 标量仍需；现行 trainer state/optimizer/RNG/scheduler/data/exact resume vs autograd saved tensors；hybrid 尚未激活只查可信冻结 backward、接口与未验证状态。确认旧早期 value-head 论文 B.2 与 C.3 证据定位，用增量注释而非修改 R2 CSV。
4. K47–52/K55/K60/K61/K74/K89–91：C01 coalescing raw run 20261031_215115_6701 的远端可达/本地-only、C02 learner raw S02/S03/S04、C03 learner N9/N1024 vs Codex B2/N130、C04 fixed/dynamic/full-support 及六配置独立 baseline 的 logs/source/manifest/TTGIR/PTX/SASS/NCU、频率/预热、native crash exit139 后续状态、原始文件与 derived median/compared scope、Joint vs sum、cache eviction attempt vs cold；核 actual artifact paths/sha/owner，不重新跑。测试日志并非独立学习证据。真实 profiler/tool availability 仅由记录证实。
5. K26–33/K65–70/K85/K87：P2 Gate 77 tests 记录、single switch +100 single seed、7×4 population、checkpoint hashes、paired raw 和 local-only 历史；核远端 tree 存在、内容或 LFS pointer vs 权重不可读；旧 Handoff “未 push”仅历史快照；不可据目录推完整复现。模型回访 R、CPT、分布式/通信/拓扑/DP/FSDP/TP/CP/remote selected blocks/metrics/per-rank resume，实际已有证据 vs 计划；现有独立工程证据需真实可读才抵扣。
6. R1 S-01/S-02/S-03、R3 残余表：核 source provenance 旧 e2ebe7656649f619af0ad1d457b534283034655e、paper/public repo/local analog 三源（官方实现只到不泄题的授权范围）；实际 call-path/marker/negative/rollback；66 逐源残余中 superseded P3 三章、旧 Gate/审计/模板内技术断言尤其复核到对应知识 ID；导航/图不需要伪造技术项。原始 ZIP 可用；若未读，留未核标记。
7. P2 retrospective 个人证据由 R3 处理，R4 不重新判个人掌握；K23 论文纠偏、R3 提案、R2 建议不当正式 authority。未读路径/不可达 raw/use conditional explicitly。不得用假设代替工程结果。

## 交付
- R4 工程证据矩阵：Knowledge ID/claim、路径+固定 SHA+行/原始运行、actual owner、代码合同、实测边界、缺口/风险、未来消费者、是否需要 learner 决策；关键链必须可回查。
- Raw evidence inventory：文件/运行/sha/作用/remote tracked vs local only vs LFS/未读/权限边界；不得伪造跑过。
- R4 residual delta（66 源技术残余逐项覆盖/未核实、可能新增技术 ID；保持 R2 矩阵不覆盖），R4 结论及 R5 独立启动 Prompt。
- R5 做迁移建议/owner/最小 diff/去重，不实际修改正式课程；R6 做一致性与最终授权准备。写回同一临时目录并更新 README NEXT_ROUND，返回真实 commit SHA。勿自动合并/删除分支。直接开展检查，不复述任务。
