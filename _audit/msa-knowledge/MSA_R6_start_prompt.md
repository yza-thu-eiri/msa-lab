# MSA 历史知识资产审计 · Round 6：跨轮一致性与最终授权准备

读取临时 README 与 R1–R5 全部产物，核最新正式 learn/phase3 HEAD 并固定。R5 基准 30a03c751590f88d86da14ac001e875ecd20dbfd；R5 提案不生效。只读正式课表/源码/原始证据，产物仅写 audit/msa-knowledge-20261119/_audit/msa-knowledge/。不改 active task、不测试/GPU、不读未授权官方目标答案、不 merge/删分支。

1. 逐项核 R5 130 主键＝R1 38 issue + R2 92 K，R3 44、R4 31 工程组全有 trace 或显式未映射原因；核 195 inventory/62 section/195 trace、66 open 源逐项，优先旧 audit/模板/历史 Gate 独特技术条款（原附件可读）。有真正新增机制增量登记 K93+，不覆盖历史表；重复无新增不等于全文核过。每项记录实际读取级别、文件路径、残余、owner、恢复条件；未核完不能宣称穷尽。
2. 审 R5 proposed patch plan 每条与正式原文比对：已有同义条款去重；三代编号 V1.5→dbe2d49→当前，实际 ref/path 链接；D1 integrated split-forward/gradient 不能由 unsplit/dKV 或 tree-only 抵扣；D2 KL LSE 必讲/专用条件；D3 C06 dispatch/fallback/marker/resume/scaler、P4 position/Dv；D4 通用/专项；D5 CPT vs R；D6 anchors/个人复盘/真实框架/三源；D7 冷档和治理。逐段检查 CURRENT_STATE 的可冷移历史是否已有 owner，未知原文/独特证据保留，YAML、checkpoint、active/task 不变。实际补丁只拟制，不应用。
3. R4 raw inventory 2682 逐等级检查；R5 不重算。维持 C01 已读、六组 C04 720 samples 重算、P2 77 report/权重 absent 边界；其他 raw/NCU/IR/clock/source hash、外部工程、旧 official snapshot、历史分支 analog、远端 archive bytes 只在可访问且影响迁移决策时优先补查，未证不可称 PASS、不能不当抵扣。
4. 对 R5 ledger 每条做一致性 verdict、明确风险、是否需要正式 diff/仅保留/条件候选/待证，输出 R6 consistency matrix、residual disposition、最终审批 packet（按 D1–D7 分组，原文锚点/新增文本/依赖、风险、验证与回滚，不引入第二套状态或新 Gate）。列出尚未核实的具体边界并说明对审批的影响；如果尚有实质缺口保留 R6 follow-up，而不是自动宣告完成。
5. 更新临时 README：下一步如 R6 达到授权准备，只写 NEXT_ROUND=LEARNER_APPROVAL，附独立审批提示；有实质缺口则留明确下一轮。仅提交审计目录，返回真实 SHA。实际迁移必须另行 learner 批准，迁后验证并经 learner 确认可删临时分支；不整体 merge，正式内容不得依赖即将删除的 ref。
