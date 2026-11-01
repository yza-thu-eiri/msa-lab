# W09 · CLAIMS：可核验的工程证据归属主张

> **20 条**。本表的 PASS 是“新摘要与历史文档/本次远端核查一致”，**不是实验新运行**。部分事实为本轮实际 GitHub tree/API 检查和上传 ZIP entry 检查，已与 source-reported 明确区分。

| ID | 命题 | 经过边界限定的提炼 | 必须保留的反例/限制 | 具体来源 | 自查 |
|---|---|---|---|---|---|
| 01 | Git source closure 与 artifacts 的备份是两回事 | Gate 2026-10-29 记录本地 commit 2371cda 尚未 push；较新 CURRENT_STATE 记录它与 2f4f205 已 push；本轮 Github API 已解析两者 | 历史时点不同；不能说截至本轮仍未 push，也不能说 runs 同步成功 | [GATE_P2/progress.md:L51](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L51) / [course_context/CURRENT_STATE.md:L114](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L114) | PASS |
| 02 | 固定 Git 树可复查 | 冻结源有 257 tracked blobs：src 49、tests 13、scripts 34、configs 29、runs 0 | 这证明远端 source/contract 的存在性，不证明历史测试本轮执行 | [course_context/CURRENT_STATE.md:L1](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L1) / [Git tree](https://github.com/yza-thu-eiri/msa-lab/tree/be0f2c8df17592b4a000fc71f8e7c85b79a5c282) | PASS |
| 03 | Git ignore 合同 | gitignore 排除 runs/、*.pt、*.pth、profiler trace *.json、runtime/ | 忽略规则不等于文件不存在，且不自动证明已在其它位置备份 | [.gitignore:L1](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/.gitignore#L1) | PASS |
| 04 | Gate 历史测试 | Gate 文档记载 77 passed in 9.96s、exit0；2026-10-29 有 61-file closure commit | 是当时运行记录，不是 W09 实际执行 pytest | [GATE_P2/progress.md:L21](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L21) / [GATE_P2/progress.md:L51](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L51) | PASS |
| 05 | Gate 审计对齐 | Phase 2 semantic/training closure 被记录为 PASS，源资产具有语义 Oracle 和审计入口 | Gate PASS 的 tiny/transparent Reference 范围不包含生产 kernel 或长上下文 | [GATE_P2/HANDOFF.md:L1](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L1) | PASS |
| 06 | C06 训练停止证据 | Dense 到 step320716；B2 到138900；frozen-main1×到84509；10×到245550 | 这些都是 HANDOFF 的 source-reported 时间点，未在本轮恢复 metrics.jsonl | [C06/HANDOFF.md:L20](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C06/HANDOFF.md#L20) | PASS |
| 07 | R0–R8 路径与 run state | Playbook 附录列 R0–R8、R4-pre 与配置哈希/目录，并说明原图来自 metrics.jsonl | 不能将路径引用或 config hash 解释为本轮读取了本地 run | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1085](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085) / [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1106](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1106) | PASS |
| 08 | R4-pre vs formal 区分 | R4-pre 在 step20273 停止，正式 R4 step218111，分别属于预跑和 matched control | 不能在恢复日志时将 pre-run 曲线拼成 formal 连续训练 | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1085](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085) | PASS |
| 09 | R5 非安全停止 | Playbook R5 末见291740，当前状态记最后 periodic checkpoint step290000、无 final | 不能根据终点 step 推断 final checkpoint 安全保存 | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1085](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1085) / [course_context/CURRENT_STATE.md:L130](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L130) | PASS |
| 10 | Run manifest 字段很薄 | manifest helper 仅写 command、python/platform/torch、cuda_available、git_commit | 未捕获 git diff/untracked snapshot，不能由 manifest commit 精确复原 dirty runtime | [utils/run_manifest.py:L15](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/utils/run_manifest.py#L15) / [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1198](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198) | PASS |
| 11 | 已知 dirty-source 风险 | Playbook 附录报告多 run 共享 base b8164e5，但运行时源码有未提交更改、未保存完整 patch | source run-time reproducibility 未经证实；后续 local git/session 只读寻找补救材料 | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1198](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198) | PASS |
| 12 | Checkpoint 两种用途 | checkpoint.py 包含全状态 save/resume 与仅模型权重 initialize；后者不沿用 optimizer/RNG/step | 读取代码只能证明当前设计合同，不能说历史特定 checkpoint 新加载成功 | [training/checkpoint.py:L13](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L13) / [training/checkpoint.py:L54](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/training/checkpoint.py#L54) | PASS |
| 13 | C06 Token/Support 证据格式 | Playbook 附录 C 索引 CSV/JSON、producer scripts，含 token/cohort/odd-flips/oracle/forced-local | 本轮未取 raw bytes，不声称重算 83616/58 等统计 | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1134](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1134) | PASS |
| 14 | C06-D 本地恢复入口 | Playbook 列 paired FULL/SPARSE 的 audit JSON 和5-step support_trajectory | 不能从两条路径名称推断完整 metrics/恢复日志可用 | [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1185](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1185) | PASS |
| 15 | C07 三个 anchor/schedule/population hash | Gate Handoff 列 dual-FF checkpoint、population summary、schedule analysis 的历史 SHA256 | 这些是待校验 expected hashes，本轮未对原机文件计算 sha256 | [GATE_P2/HANDOFF.md:L51](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L51) | PASS |
| 16 | C07 中途和终局状态 | Gate 汇总最终7×4 population；旧 C07 progress 曾有 SIGILL 未聚合阶段 | 应同时保存时序，不以早期失败否定终局，也不从最终汇总推断本轮重算 | [GATE_P2/HANDOFF.md:L13](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L13) / [GATE_P2/progress.md:L31](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L31) | PASS |
| 17 | Profiler trace 的语义和存储 | Profiler Chrome trace JSON 是本地易变证据，被 Git 排除；正式 latency 由 CUDA Event benchmark 负责 | trace 可解释执行结构，不可替代可靠延迟 benchmark | [profiler_traces/README.md:L1](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/evidence/profiler_traces/README.md#L1) | PASS |
| 18 | 课程早期归档不是原始 run | 当前上传 P2/Local Codex/Full skeleton ZIP 只含课程合同与配置式文档，没有 Oct 2026 C06/C07 run logs | 扫描其 ZIP entry 不代表查过其它设备或所有个人归档 | 本轮上传 ZIP 路径扫描（见 SOURCES §C） | PASS |
| 19 | 复现等级不互相替代 | Tracked code / reported-local / observed-local / recomputed-from-log 是不同证据层；W09 目前只到前两层 | 不将一次实验说明升级为原始资料均已拿到 | [GATE_P2/HANDOFF.md:L83](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/HANDOFF.md#L83) / [learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md:L1198](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1198) | PASS |
| 20 | 更近的动态状态优先于旧文件时态 | CURRENT_STATE 记录已推送的源 commit，GitHub 实际可读取 2371cda/2f4f205 | 只更新 commit object 的远端可见性，不推断当下本机工作树 clean | [course_context/CURRENT_STATE.md:L114](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md#L114) / [GATE_P2/progress.md:L51](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/GATE_P2/progress.md#L51) | PASS |

## 一条必要的证据图谱

```text
Git tracked code / config / test / script  ← 已在远端观察
                  ↓
 source-reported run / metrics / checkpoint ← 仅历史文档提及
                  ↓
 local file actually found + size + SHA     ← 等原机 Codex
                  ↓
 log metrics recalculated with same window  ← 只读原始 logs 才可升级
                  ↓
 full run replay / reproduced GPU outcome  ← 本任务明确不执行
```

不要把上图看成总有严格可升级的单一路径：Git 代码本身可在静态层核实，而每个历史 run 可能存在 dirty patch、配置差异、CUDA nondeterminism；即便日志可重算，也未必能逐位重演旧训练。每一条结论必须有**来源 SHA / artifact 身份 / 运行条件**，以及可表达 `unknown` 的字段。

## 审查 W04/W05/W06 时的用法

当出现“R4 KL 0.205”“C06 58 odd flips”“C07 28/28”“Gate 77 passed”时，W09 应当回答**它们所指的原始 CSV/JSON、config、代码版本和可恢复等级**，而不重新给出 Router 数学或双层机制解释。已经有人做好的 C06/C07 技术解释只需链接，不生产并行知识正文。
