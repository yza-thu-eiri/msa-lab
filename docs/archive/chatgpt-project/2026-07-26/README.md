# 历史 ChatGPT 项目资料 — 2026-07-26

**ARCHIVE ONLY / 非现行教学合同。** 本目录保存旧项目 13 份附加资料的归档入口与校验清单。旧版课程、启动指令、编号、代跑规则和 Gate 不作为当前教学、进度或权限来源。现用项目指令见 [PROJECT_INSTRUCTIONS](../../../course_context/PROJECT_INSTRUCTIONS.md)；课程与状态以该入口指向的当前 Git 合同为准。

原始文件以一个无损 ZIP 归档，目标文件：`MSA_LEGACY_PROJECT_ARCHIVE_2026-07-26.zip`，4,017,553 bytes，包含 13 份原始附件（共 4,026,575 bytes），其中旧 MSA 论文在 01_ALWAYS_ACTIVE.zip 内。原始成员的 SHA-256 见 `ORIGINAL_FILES_SHA256SUMS.txt`，外层 ZIP 的 SHA-256 见 `ARCHIVE_SHA256SUMS.txt`。原 ZIP 及内部成员在准备阶段已通过完整性及逐字节校验。仅当目标 ZIP 实际存在于当前 Git tree 且校验一致，才算完成原件的远端归档；清单本身不等于已存原件。

验证（在本目录执行）：

```bash
sha256sum -c ARCHIVE_SHA256SUMS.txt
unzip -t MSA_LEGACY_PROJECT_ARCHIVE_2026-07-26.zip
```

若需核验全部原始成员，可解压至独立临时目录，将 `ORIGINAL_FILES_SHA256SUMS.txt` 复制入该目录后执行 `sha256sum -c ORIGINAL_FILES_SHA256SUMS.txt`。不将解压的旧指令加入当前项目的主动知识。

## 历史三代编号语义对照（非执行计划）

中间版本见 [dbe2d49 旧总纲](https://github.com/yza-thu-eiri/msa-lab/blob/dbe2d49d87bc86fd48020b17492c581b9c638a3c/docs/learning/AI_INFRA_CURRICULUM.md)；现行唯一[课程总纲](../../../learning/AI_INFRA_CURRICULUM.md) 的 §7 映射该版，而非直接映射 7 月 V1.5。下表只为准确找回历史原件。

| 2026-07 V1.5 | dbe2d49 前代总纲 | 现行承接（语义，不激活旧任务） |
|---|---|---|
| P2-C07 optional CPT | P2-C07 多层回访语境 | CPT 独立研究候选；正式回访 R 单独保留 |
| P3-C04 per-head / C05 group-fused / C06 hybrid / C07 tuning | P3-C04 fixed/dynamic；C05 reuse；C06 hybrid | P3-C04–06；真实消费者决定调优 |
| P4-C01 reverse / C02 worklist / C03 skew chunk / C04 stable combine | P4-C01 reverse/worklist；C02 backward | P5-C01–03；同等实际 P4-C03 消费者可复用 |
| P4-C05 backward / C06 KL LSE | P4-C02 backward；后续 runtime | P1 冻结梯度语义；P5-C02 GPU backward / C03 KL，专用核按实际 P6-C04 瓶颈深化 |
| P4-C07 production mapping / E01 小k | P4-C03–05 DAG/persistent/fusion | P6 runtime / P7-C04 框架整合；小k 按候选 |
| 旧 optional P5 陌生实现迁移 | P5 decode/scheduler/TP/papers | P4 cache、P5 完整训练、P6 runtime、P7 distributed/真实框架 |

## V1.5 原件导航（外层 ZIP 中的原始附件与内部相对路径）

- `02_PHASE_PACKETS_P2.zip!/P2/08_P2-C07_OPTIONAL_CPT.md`：旧 CPT。
- `02_PHASE_PACKETS_P4.zip!/P4/`：`02_P4-C01_QKV_OUTER_REVERSE_CSR.md`、`03_P4-C02_WORKLIST_GATHER.md`、`04_P4-C03_CHUNKING_SCHEDULING.md`、`05_P4-C04_PARTIAL_STABLE_COMBINE.md`、`06_P4-C05_MANUAL_BACKWARD.md`、`07_P4-C06_KL_LSE_FUSION.md`、`11_PHASE4_SUPPORT_BUNDLE.md`。原 `10_GATE_P4.md` 是历史验收，不是现行 Gate。
- `01_ALWAYS_ACTIVE.zip!/01_ALWAYS_ACTIVE/MSA_PAPER_2606.13392v2.pdf`：旧论文快照，用于历史引文的精确版本核查。
- `06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip!/06_FULL_COURSE_ARCHIVE_LOCAL_ONLY/MSA课程_V1.5_学习者全程模拟审计版.zip`，其 `msa_course_skeleton_v1_5/` 中的 `00_MASTER_INDEX.md`、`03_COVERAGE_MATRIX.md`、`manifest/course_manifest.json`、`phase4_support/QKV_OUTER_IO_AND_COMBINE.md`、`execution_readiness/PHASE4_MINIMAL_PRODUCTION_ANALOG.md` 和 `gates/GATE-P4.md` 用于历史对照。图示 P3 五章与 V1.5 manifest 七章为旧版本差异，不擅自改原件。

2026-11-20 审查已核上述本地原件入口与清单；远端外层 ZIP 实际 bytes/CRC 和13成员 SHA 仍需从真实正式 checkout 校验。不可据路径存在或清单推定可恢复，更不因此删除历史原件。
