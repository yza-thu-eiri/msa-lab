# P3-C04 S05 · Stage B N8192/Ksel32 Smoke Review（2026-11-13）

> **决策：N8192/K32 Smoke（资源/Correctness/Graph）PASS，准许单配置正式计时。未生成任何性能样本，不等同于性能、语义等价或 C04 Chapter Gate PASS。**

## 证据与 Git 边界

- 本次 learner 在初始一键脚本第4步 `git fetch` 遭遇 SSH 代理连接中断 `198.18.0.59:443`，GPU Smoke 已完成但未自动归档；恢复网络后由 learner 手动执行 Git 同步、仅本次运行目录 Commit/Push，且本轮已从远端核实成功。**不需要重跑 GPU Smoke**。
- 完整源证据：`runs/p3_c04_s05_performance/stage_a_20261113_232714_isolated_n3REWA/`；执行时源码 Git commit `bcce238a2253ecd12c4b1943eb36be7bdeaa5847`。本次 `learn/phase3` 相对执行 Commit 只新增36份文件，全部位于本次 run 目录；`benchmark_isolated.py`、`benchmark_isolated_suite.py`、`run_stage_a.sh`、`run_stage_a_and_push.sh`、C03 Index/Selection、C04 Main 七份关键源码快照逐文件与执行 Commit 完全一致，未变更 learner-owned Kernel 或 Frozen Reference。
- 命令 `--n 8192 --k-sel 32 --objects index,selection,main,joint,dense --smoke-only`。外层 `exit_code.txt=0`，五个独立Python/CUDA子进程均returncode 0，suite状态 `SMOKE_PASS_PERFORMANCE_UNREVIEWED`。

## 五对象执行与资源检查

| Object | Correctness | Graph nodes | PyTorch peak reserved | GPU free after Graph |
|---|---|---:|---:|---:|
| Index | PASS | 1 | 184 MiB | 14.66 GiB |
| Selection | PASS | 1 | 230 MiB | 14.67 GiB |
| Sparse Main | PASS | 1 | 226 MiB | 14.66 GiB |
| Full Joint | PASS | 3 | 226 MiB | 14.66 GiB |
| Dense Flash | PASS | 1 | 286 MiB | 14.59 GiB |

- CUDA Graph全部通过 Sentinel overwrite、单逻辑调用 Graph Capture和同地址输出检查。GPU总显存 `17170956288` bytes；表中Reserved是各**独立Python进程中PyTorch allocator迄今峰值**，不是整个设备峰值，也不能跨进程相加。A4000显存容量对于该具体Smoke不是障碍；不保证正式10s预热/长期热状态不出现其他问题。
- Correctness范围：Index 6条独立selected Query/Hkv BlockMax行；Selection全张量 `block_ids/valid_count` 因果/局部/填充/有序合同检查及6条独立selected-row对照；Sparse Main和Joint另通过9条O/LSE reference spot；Dense通过9条causal GQA selected rows。N8192与此前K8同样**未进行完整Frozen Selection Reference或全N输出逐元素校验**，因此仅有界Smoke正确性验收。
- Smoke不进行10秒Graph自预热，也没有3×20 GPU Event计时：所有对象manifest均是 `smoke_only=true,prewarm_seconds=0,rounds=0,samples_per_round=0`，未生成正式latency/speedup数据；不能因此宣布Joint/Dense性能结论。

## 稀疏度

- 本次 `effective_support_density=0.11937019228935242`，即**11.937% causal denominator**，有效Token对总数 `16023552`，全causal对总数 `134234112`，max有效Token/query `512`。
- 之前N8192/K8 density `0.02920175716`（2.920%），将Ksel8→32使支持密度扩大约4.09×，但比Full Dense仍明显稀疏。此前N4096/K32 Selection/Main/Joint成本随预算增大显著上升，故N8192/K32是否有端到端性能收益必须由正式benchmark直接判断。
- Dense只输出O，Sparse另计算LSE且两路径数学Support不同；本课程对比只表示当前Attention计算成本而非模型质量/同语义替换。

## Review决策与下一命令

- **资源、编译/Kernel执行、独立有限正确性、Graph、证据链全部PASS；单配置正式计时已获本轮Reviewer放行。** 不重复Smoke，不额外增加跨运行重复Gate。
- 下一条唯一 GPU 命令（不带 `--smoke-only`）：

```bash
bash runs/p3_c04_s05_performance/run_stage_a_and_push.sh \
  --n 8192 --k-sel 32 \
  --objects index,selection,main,joint,dense \
  --acknowledge-large-n
```

- 正式计时将为每个对象独立Python/CUDA进程执行自己的10s Hot Graph prewarm、3轮×20 GPU Event samples（每样本10次Graph replay摊销），共预期300条原始样本。执行后Review三轮中位数/组内阶跃，关联此前N8192/K8与N4096/K32，**仅接受描述性加速与不同支持集的界限**。由于曾出现Git SSH代理失败，若第4/5步再次失败，应保留已经成功GPU运行的目录，只恢复Git归档，严禁为了Push重跑GPU。
- 之后Stage B原定6配置矩阵即可收口，选择性能瓶颈进入Stage C（TTGIR/PTX/NCU）、做Mechanism解释并由learner Review最终S05及C04 Gate；**本Smoke不自动关闭这些Gate**。
