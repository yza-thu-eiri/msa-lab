# Round 3｜候选冻结清单

> 冻结时间：2026-10-31。本清单来自 GitHub 各分支当时的 HEAD；下游**一律以完整 SHA 读取原文**，不得随浮动分支更新重评。评估不修改候选、课程、W90 或本地实验。

| Work | 知识主类型 | 冻结 SHA | 候选对照（同 Work） | 主用途 |
|---|---|---|---|---|
| W01 | M 数学/梯度 | `f7fedbaccc91ffac686ed8bcd54efbecb460b19c` | `REVIEW_CANDIDATES.md` / `V2_MAIN_REVIEW.md` | 数学→shape→scatter-add→实现 |
| W02 | I 算法/接口 | `6e9c1cb7290b9f316a8f3e708fd2b318792d802d` | `REVIEW_CANDIDATES.md` / `V2_MAIN_REVIEW.md` | causal selection、canonical IDs、support |
| W03 | S 梯度与训练状态 | `47da436e313d08f55cb429b56ad7f2c03f92c3d0` | 历史三卡 `168a5d1e5444d085f7a03bb5644a2535adf7f437` / 现 `REVIEW_CANDIDATES.md` / `V2_STATE_AND_GRADIENT_PROBES.md` | ownership、safe point、exact resume |
| W04 | D 训练诊断 | `006f158ed0ec4c9eeef8c029c842dd4e01e025a5` | `REVIEW_CANDIDATES.md` / `FINAL_REVIEW.md` / `V2_QUICK_RECALL.md` | 竞争假设、判别实验、审查口径 |
| W05 | M+D 数学功能实证 | `a69958e519a6f79f8d92a1a295299b14e8441981` | 历史三卡 `b557fc74cffca1e7a2cbcb757c782411a0e08a4e` / `REVIEW_CANDIDATES.md` v4.1 / 全章 Router Review | Value 传播、Oracle、轨迹与 NLL |
| W06 | A+S 系统状态/决策 | `c632e0d39fe4519e3f6ae9e487b5a1838cb5d7cd` | `FINAL_REVIEW.md` / `INTEGRATED_STUDY_GUIDE.md` / `V2_QUICK_RECALL.md` / 两份 Deep | 四态因果、schedule 成本、Gate |
| W07 | H GPU 执行 | `65a4d388e8dad78402de8755159fee204fff8121` | `REVIEW_CANDIDATES.md` / `V2_MAIN_REVIEW.md` | lane/warp、reduction/scan、barrier |

**冻结事实源**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`；比较/样例涉及的历史课程合同、Reference 和测试以该 SHA 为准，不能把新版总结中新增的解释当成先验事实。

**固定 GitHub URL 拼接约定**：`https://github.com/yza-thu-eiri/msa-lab/blob/<SHA>/docs/knowledge/workstreams/<WID>/<filename>`。严格以本表完整 SHA 替换；不要链接浮动分支 HEAD 当证据。

## 候选不等价：禁止强行总体排名

- **Quick** 以短时唤回、答案可遮挡、检索成本为目标。
- **Main** 以忘记后恢复中间推理为目标。
- **Deep** 以反事实、失效条件、状态/算法复现为目标。
- **Source** 以逐条事实、样本分母、源码/原 stdout 真实性为目标。

旧短卡可能是 Quick 正样本而不是 Main 失败品。对同一道题，只有在**同使用场景、相近可读信息预算**下的候选才进行直接 winner 比较；否则写“分工互补/不可比”，不得给一个虚假总冠军。

## 原始证据边界

- W04 R4/R5/R8 三份末窗日志在历史 `knowledge/local-codex-extraction@2aba84c2` 确为空；该缺陷后来已由 Codex 在 `f4b84858` 修复、由 ChatGPT Reviewer 在 [R3](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/local-codex-extraction/docs/knowledge/local_extraction/review_handoff/REVIEWER_FINDINGS_STAGE_G_R3.md) 对远端完整 JSONL 独立复算并关闭。**这里只更新证据状态，不修改任何 W01–W07 冻结版本或将实验解释升级为重跑验证。**
- W05 Stage G 已核对原始聚合 JSON 的分母与主要值，**不是**全 token 行独立重算。
- W06 Stage G 已对 7×4 batch 中 21 个均值进行重新聚合，**不是**重训或 GPU parity。
- W08 ChatGPT 历史导出缺失不妨碍本次文档版型评估；但用户真实延迟记忆没有被任何 worker 证明。

**七个分支已封存为评估输入，后续写入全部只在 `knowledge/template-eval-round3` 分支。**
