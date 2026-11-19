# R6 CURRENT_STATE 冷移审查（只拟制）
固定正式 HEAD 30a03c751590f88d86da14ac001e875ecd20dbfd，CURRENT_STATE blob e91a9f93b27137f9f9fc4c97de6075bcc77f5185。以下为行区间归属审查，不是可应用删除 diff；原文件178行、YAML不更动。对于没有核全的独特事实，全部保持。
| 原文位置 | 现行内容及 owner | 判定 |
|---|---|---|
| 3–38 | YAML 状态/硬件/所有 Gate，唯一 authority | 保留原字节 |
| 40–46 | 唯一真源/C04 closure/C05 S00与S01启动授权 | 保留 |
| 48–53 | C04 S01–04历史、设计选择、n34/n256证据、R1/R3/R4个人复习；C04 Handoff L23, Learner Notes及progress | 保留；尤其R3首答看错与R4无提示未逐句匹配 |
| 54 | Case E/F历史、N1024 exit139/exit0；C04 progress L259–263有preflight原记录 | 候选冷移；保留原历史的未push状态及失败根因未知 |
| 55–57 | Stage A / 10s/fixed order；C04 progress L274–299及所链三份Review | 候选冷移；数值/下一步历史已过时，但需对账不删原失败 |
| 58–60 | ABBA/单对象、单配置Harness、N8192人工放行；C04 progress L305–328及protocol | 候选冷移；当时未实跑不可当现状态 |
| 61–65 | B0/B1/B2/B3/B4 实际run及指标；C04 progress L331–368 | 候选冷移；保留1.7%不确定与组间漂移，需逐句核原 Review |
| 66–69 | B5–B8 smoke/正式计时/SSH故障；C04 progress L371–401 | 候选冷移；Smoke非性能、手动恢复必须保留 |
| 70–71 | 六组FLOPs/Headroom和历史owner，C04 progress L413–415/理论报告 | 候选精简；非硬件实测，保留引用 |
| 73–82 | 正式路线、R、共享A6000边界、Handoff导航 | 保留 |
| 84–116 | P1/P2/C04 known evidence、KL plateau/83,616/58/mass-Oracle/7×4；Router playbook、P2 plan、P2 Handoff | 保留；逐数字未核完，尤其备份状态必须追加dated correction不得覆盖 |
| 117–138 | C01 Gate及 coalescing、P2 push历史、C06重开条件 | 保留；C01 Handoff 已有原事实和历史local-only声明待 dated update |
| 139–151 附近 | 2026-10-29 TensorBoard snapshot与290k；C06 progress L11及L304–305，findings L377–382、Router playbook L359；C07 port6009及同一时刻无进程尚未匹配完整原证据 | 290k可定位，整个段仍保留；核实精确行界、同一快照所有端口/进程再拟迁移 |
| 152–178 附近 | 冻结 Oracle、读取规则、C02/C03/C04历史导航 | 保留；不能为了缩短丢失约束或改变唯一authority |
结论：C04 S05 大部分重复历史具有 owner 路径，已找到具体锚点。**未给删除授权、未证全文一致，不删除任何行。** 若后续认为冷移收益不值其风险，D7可以单独拒绝 state 压缩而不妨碍D1–D6。迁移验证须对照整篇段落事实、YAML hash、链接可达、保留历史 snapshot 和 dated update。