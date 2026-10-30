# C07 实施脚本与证据自校验审计（只读）

> 审计日期 2026-10-30；从 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 读取历史源文件与 C07 Progress、Findings、Router 查账版。该审计验证**代码写出的合同与已记录的操作过程是否相符**，没有运行 CUDA、重新加载 checkpoint、读取未跟踪的 `runs/`，因此所有历史数值仍为 `source-reported`。不构成新的 Gate。

## 已从源码核对的合同

| 历史声明 / 工程问题 | 当前可见源码机制 | 判断及边界 |
|---|---|---|
| C06 FULL→SPARSE 改的是 policy，不是模型/优化器状态 | [prepare_c06_d_switch.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/prepare_c06_d_switch.py#L54) 构造干预 checkpoint，对 `optimizer/scheduler/scaler/trainer/RNG/data_generator` 与模型作嵌套 exact 比较，并写 source checkpoint SHA | 代码提供了检测手段；历史 smoke/run 是否完成取决于当时产物和 progress |
| C07 双层共同起点不能拼接两个独立 Adam state | [prepare_c07_dual_anchor.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/prepare_c07_dual_anchor.py#L62) 按参数名迁移 layer1-authority optimizer，layer0 Index 只移植 weights，故意不引入另一条训练轨迹的 Adam moments | 设计符合 C07 Findings 对 authority 的说明；历史 `runs/` 不在远端，此次未检验任何原 checkpoint |
| C07 FF/SF/FS/SS 模式是同模型的 execution state | [prepare_c07_mode_branches.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/prepare_c07_mode_branches.py#L54) 复制同一个 dual-FF checkpoint，仅改变 `train.main_modes`，重载后检查 preserved_keys exact，并写 manifest/source SHA | 当前代码路径支持这个合同，不能据此代替历史训练运行的确认 |
| Schedule 使用相同 horizon 比较 work/quality | [analyze_c07_schedules.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/analyze_c07_schedules.py#L37) 使用 common step 与 source-mode prefix+SS continuation，计算 Main pair、forward-only proxy 与同步 SS 同 horizon 的 ratio，注明不是 convergence declaration | 源码算法边界与文档一致；`time-to-convergence` 若缺共同冻结的收敛阈值，仍只能报告 fixed-horizon proxy |
| 7 checkpoints × 4 batches 的 population | [run_c07_postanalysis_queue.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/run_c07_postanalysis_queue.py#L102) 每个 checkpoint 计划循环四个 batch，并可 `--population-only` 续跑；[aggregate_c07_interaction_audits.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/aggregate_c07_interaction_audits.py#L97) 对每个已存在的 `batch_*.json` 计算均值/min/max | progress 报告 28/28 成功；但**独立调用 aggregator 时没有 assert 每个 checkpoint 恰为 4 个 batch**，不能仅靠其输出证明人口完整 |

## 三个实际可复现性缺口（与历史技术结论分开）

1. **Git HEAD ≠ 完整运行源码**。[run_manifest.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/src/msa_lab/utils/run_manifest.py#L13) 的 `write_run_manifest` 仅持久化 HEAD、命令、Python/Torch/平台和 CUDA availability，没有记录 `git status`、dirty diff/hash 或源码 snapshot。Router Playbook [ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md#L1197) 明确报告历史执行时工作树有未保存完整 patch。故仅由旧 base commit 无法字节级重建当时运行代码。
2. **Population 聚合的自我完整性**。[aggregate_c07_interaction_audits.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/aggregate_c07_interaction_audits.py#L97) 发现 checkpoint 子目录下有至少一个 `batch_*.json` 就聚合，不检查预期 checkpoint 名称、每个 checkpoint 4 份不同 batch、batch index 连续/唯一、probe dtype 是否与汇总 `CUDA BF16` 标签逐个匹配。该标签写在聚合结果的固定字符串里。真实 28/28 的证据来自 [C07 Progress](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/progress.md#L260)，不是该聚合脚本本身的强制不变量。
3. **训练“恢复”与横截面“稳健”不是同一证据**。[analyze_c07_schedules.py](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/scripts/analyze_c07_schedules.py#L155) 明确声明共同 horizon eval 不是正式 convergence；C07 Findings [findings.md](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md#L378) 说明只有 train 5-step 轨迹及少量完整 held-out endpoint，没有同 cadence 的 held-out recovery trajectory。将 population BF16 固定点与 FP32 training eval 混为一条恢复曲线会过度推断。

## 后续 Codex 只读核验步骤（无需 learner 介入，除非访问本地机器受到限制）

- 先固定本地 `git branch --show-current`、`git rev-parse HEAD`、`git status --porcelain=v1`。对缺失于远端的历史 `runs/` 只读检查 `path/size/manifest/SHA`；严禁清理、覆盖或自动 `git reset`。
- C07 的 `population_interaction_summary.json` 核对七个 source checkpoint ID、**每个 4 个不重叠 batch**、每个 `3,072` sparse-active token、共 28 份合法 JSON；若缺失，保持 `source-reported only`。
- 核对每份 raw audit 的 config、checkpoint hash、运行 dtype/设备/输入分片；比较 `run_manifest.git_commit` 与是否存在可保存的 dirty patch。若没有 patch，标注 `partial-reproducible`，**不要补造历史源码**。
- 对 schedule 重新计算时保证 source checkpoint、FP32/BF16 evaluator、horizon、训练预算和 final-quality 指标都对齐；聚合时不要把有限 held-out 描述性结果变成种子级置信区间。
- 将来若单独授权修改实验基础设施，可给 `run_manifest.py` 添加 dirty patch hash/source snapshot，给 aggregation 添加 `expected_checkpoints/expected_batches/unique batch index/dtype` assert，再以新 run 验证；**本次不修改 learner-owned 源码或旧数据**。

## 非目标

本文件不是新复习卡、不复制 C06/C07 的数值表，也不升级 P2 Gate。想快速恢复研究结论，请继续使用现有 [Router 阅读版](../learning/MSA_ROUTER_REVIEW_GUIDE.md)；想核验该结论如何被实验淘汰，见 [Router 查账版](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md) 和 [七案索引](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)。实际 raw artifacts 的远端可见性见 [P2 工件审计](P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md)。
