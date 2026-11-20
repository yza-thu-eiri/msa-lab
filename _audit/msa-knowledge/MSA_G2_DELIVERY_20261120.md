# G2 · 热状态与历史文档治理交付（2026-11-20）

**状态：`PATCH_READY / 已在固定基准原生检查 / 未应用正式分支`。**

- 正式基准：`learn/phase3@bb88956f8b54419ba18baaacaa704bf27d95eed8`
- 临时审计分支：`audit/g2-20261120`
- 原始 UTF-8 Unified Diff：`_audit/msa-knowledge/G2_HOT_CONTEXT_HISTORICAL_GOVERNANCE_20261120.patch`
- Patch Git blob：`6f0313860951c856f433a073c24da9446f0c4113`
- Patch SHA-256：`2ea7d0e4850764c54869461b067ff3550821bb53d9839d38e22a7e422e51ef22`
- 实际内容差异：7 files，`+36/-118`

本交付只实现 G2 已批准范围；没有重新审计或改写 G1/P1/P2，没有调整模型分工，没有修改 `src/` / `tests/` / `runs/`，没有执行 GPU、ZIP 校验或分支删除。

## 精确文件清单

1. `docs/course_context/CURRENT_STATE.md`
2. `docs/TINY_ROUTING_TASK_SPEC_DRAFT.md`
3. `docs/PLANNED_API_MIGRATIONS.md`
4. `docs/learning/TASK_REPORT_TEMPLATE.md`
5. `docs/course_context/PHASE1_SUMMARY.md`
6. `docs/course_context/DOCUMENTATION_CONSOLIDATION_PLAN.md`
7. `docs/course_context/GPT_CODEX_KNOWLEDGE_CONSOLIDATION_PLAN.md`

## CURRENT_STATE 折叠结果与出处

- YAML fenced block 保持原字节，SHA-256 前后均为 `6ebec3493e589953d22e7bd157feedf8edd6dd16fb551d582fdddbe2c6844359`；`learning_branch` / active phase/chapter/task/planning / checkpoint / status / prepared next 与全部冻结字段未变。
- 正文从 177 行折叠为 85 行；删除 C04 S01–S05 逐轮流水、P3-C01 重复实验数字和 2026-10-29 的 6007/6008/6009 瞬时端口快照，不迁移这些瞬时端口。
- 当前 C05-S01 权限、正式 P3→P7 路线、模型回访 R、A6000 每轮 preflight、冻结 Oracle 与默认读取顺序保留。
- C04 详细过程统一指向 `courses/phase3/C04/HANDOFF.md`；保留 hot same-address Graph 非 cold/train、S04 E/F 中仅两份 stdout 被实读/其余 tree-only、首次 native exit139 根因未知、R1/R3/R4 非跨周保持证据等边界。
- P2 历史统一指向 `courses/phase2/GATE_P2/HANDOFF.md` 和 Router 调查笔记；保留 `77 passed` 不升级、`+900` 未启动、`0.1x decay` 最后 checkpoint 290000 / 日志至 291740 / 无 final / 非安全停止、`.pt/.pth` 未备份的限定。
- C01 历史 working-memory 指针已改为 P2 中实际归位后的 `courses/phase3/C01/{findings,progress}.md`，不再指向根目录。

## 历史文档治理

- Tiny routing draft：标为 Phase 2 前的 historical draft；单一 remote anchor 只是可选诊断，不是默认训练方案。
- Planned API migrations：标为 historical sketch；不再作为当前 API 规范或时序清单。
- Task report template：全树无活跃消费者，但依 G2 默认策略保留并标为 optional historical sample，不删除。
- Phase1 Summary：只加 frozen handoff 头注，原机制、Gate 结论、证据和未证正文不改。
- 两份 consolidation plan：标为 historical/superseded；保留未勾选项作历史原文，明确它们不是当前 TODO，也不倒填为当时已完成。

## 未证与本轮边界

- 未重跑 P1/P2/P3 代码测试、GPU Benchmark、Profiler 或训练；本轮只能声明文档、引用与 Git patch 的静态验收。
- 未执行历史 ZIP 外层 SHA/CRC/13 成员校验；不属于 G2。
- 未重算 C04 六配置、未逐件复验 E/F 全部成员，未定位 native exit139；这些未证边界仅从已正式验收的 Handoff 保留。
- 未删除 audit、integration-staging、W08 或任何其他分支。

## 原生验收结果

- Patch 与 7 个目标文件的 `git diff --full-index --binary` 逐字节一致。
- 当前工作树反向 `git apply --check`：PASS。
- 基于 `bb88956...` 的独立 temporary index 执行 `git apply --cached --check`：PASS。
- UTF-8 重编码检查：PASS；`git diff --check`：PASS。
- 7 个目标文档的相对 Markdown 链接：`0 missing`。
- `src/` / `tests/` / `runs/` tracked diff：0。

## 执行记录中的两个工具性错误

1. 原始 patch 写入后，统计脚本调用了当前 V8 isolate 不提供的 `TextEncoder`；文件已成功写入，后续先检查存在性并改用 `wc` / `sha256sum`，没有重复创建。
2. 首个 temporary-index 验收命令因含 `rm -f` 被安全策略在启动前拒绝；改为 `mktemp -d` 下的未存在 index 路径并由系统回收，随后原生 apply check PASS。

下一步是 GPT 对本 patch 做一次定点验收。未经 learner 后续授权，不将它应用到 `learn/phase3`、不提交正式分支、不推送正式分支。
