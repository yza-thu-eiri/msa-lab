# W06 Codex 私有交接

- 状态：`DONE_WITH_GAPS`。
- anchor/mode/intervention hashes：6/6 matched。
- SF→SS：switch 20010，和同步 SS 在 20100 比较；FP32 held-out gap -0.000433181，Main pairs ratio 1.093333。
- FS→SS：20100 endpoint fallback，必须延长到 20200 与同步 tail 比较；FP32 held-out gap -0.000169369，Main pairs ratio 1.466667。
- population 28/28 本地 JSON 实存；checkpoint-mean support changed-row range 0.227865%–0.488281%，centered-logit interaction/FF RMS 1.067805%–1.454145%，mean loss interaction abs max 0.001164079。
- 训练内 endpoint eval 是 FP32 code path；standalone BF16 是不同 code path。checkpoint model exact equality只在文档报告，未因本轮 hash 检查而升级。
- 原 SIGILL direct log 与 Gate pytest stdout 不可用；分别保持 `DOCUMENT_REPORTED`。本轮不复跑。
