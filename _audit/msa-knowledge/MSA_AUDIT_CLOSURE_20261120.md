# MSA 知识资产与教学体系整改最终收口 · 2026-11-20

**CLOSED — G1/P1/P2/G2 正式落地，Wave 2 只读验证通过。** 不再开启实施、交叉审计或新的课程 Gate。分支保留/清理是单独的可选仓库维护，不阻塞学习。正式 [learn/phase3@58817a7](https://github.com/yza-thu-eiri/msa-lab/commit/58817a7f8406fb4c838852acf8a0d9ba879f2a79)；仍为 P3-C05-S01 active，未完成 learner 设计、未授权目标 Kernel/GPU/S02。

| 包 | 正式 commit | 内容差异 |
|---|---|---|
| G1 | 2d26239a40605ed9d5a783187077991d5b0fca68 | 8 docs +44/-46 |
| P1 | 7276aa2a487c7d9451a77ea12274f0b2c8e37d97 | 3 docs +24/-9 |
| P2 | bb88956f8b54419ba18baaacaa704bf27d95eed8 | 6 edits +2 pure renames +59/-13 |
| G2 | 58817a7f8406fb4c838852acf8a0d9ba879f2a79 | 7 docs +36/-118 |

GPT 独立回读：相对正式旧基准 30a03c751590f88d86da14ac001e875ecd20dbfd 恰好四个提交、26变更路径（24文档修改、2纯rename），+163/-186，全部 docs，未改 src/tests/runs。G2 原目标7/7 blobs 精确相同，最终 patch blob 7de9056088b5d841c0b62defd0b4dc1c904f51dc，CURRENT_STATE fdad0e6d394786c57efd23be19a086004958c74f，YAML 与 bb88956 完全一致，177→85行（含 YAML）。Codex 实际报告：native apply/reverse apply、diff check、相对链接、原始文件保护、正式远端回读通过；YAML SHA256 6ebec3493e589953d22e7bd157feedf8edd6dd16fb551d582fdddbe2c6844359。没有重跑训练、GPU/Profiler、代码测试；FP16 技术债尚未修代码，未证的个人保持和工程结论依然未证。平台 PROJECT_INSTRUCTIONS 需 learner 手动同步，尚无完成证据。

## Wave 2 archive

Codex 从正式远端归档实际 bytes 验证 [ZIP](https://github.com/yza-thu-eiri/msa-lab/blob/58817a7f8406fb4c838852acf8a0d9ba879f2a79/docs/archive/chatgpt-project/2026-07-26/MSA_LEGACY_PROJECT_ARCHIVE_2026-07-26.zip)，4,017,553 bytes，blob 8d8f6ae0fe1a86f1649038c546418601d2bb0e6b，SHA256 5c895710bb1f068a639d410ef97d74cbc55c73342dd9dd804f21c3c367bc3d18，CRC 13/13、解压成功、精确成员路径集合及原件 SHA256 13/13，通过 Python zipfile 等价实现，无额外安装或仓库写入。GPT 独立回读目录 metadata 的 blob/size 与两份 SHA 清单（外层 SHA 一致，原件13条），未独立下载并重验二进制 ZIP。此关闭的是此前远端 bytes 未核的 blocker，不意味着历史内部各原件的每项科学结论复验。

## refs disposition

GPT 确认四个 ref 实际存在，并核 W08 相对 integration-staging ahead8/behind40。Codex 本地全树 grep 与 git reachability 报告：正式树零 audit 依赖；4固定链接到 371e5ff，W08十文档同 blob；8个 W08独有 commit 仅原分支可达，无PR head保持；主 audit 分支在收口记录写入前有51独有commit，G2草案分支1个独有commit。新增本收口/README 提交后主 audit 独有数会增加，以实际 ref 为准。

- knowledge/integration-staging@371e5ff0614ab5f90fba251c62a9807a045e1689 必须保留，正式历史知识 owner。
- knowledge/w08-gpt-dialogs@1a57a7150de3d029eab54a66243a21ace8edfc69 保留，不能把最终文件同 blob 等同于提交历史同祖先。
- audit/g2-20261120@b43bd1d708af33b344f477b3109d0bf2b540e156 可作为可选删除候选；为保全草案过程/此前固定链接，若清理建议先建立持久 archive tag 并回读。 
- audit/msa-knowledge-20261119 保留此次完整审计与验收闭环；若减少活跃分支，可由 learner 明确授权后建立持久 tag 指向**本收口记录和 README 均写入后的最终实际 tip**，验证 tag 可达并备份再删除 branch。不要只 tag 旧 0ff23ba。未获批准不创建 tag、不删 ref，不对其他分支作一揽子结论。

无 branch 被删除。四个已有本地修改按 Codex 报告保持原状。本次结束无需再派发 Gemini 或 Codex 审计任务。学习入口以正式 CURRENT_STATE、COACHING_PROTOCOL、C05 S01 Start Card 和真实停点恢复。若用户希望清理分支，则单独授权和核验，不重开本审计。
