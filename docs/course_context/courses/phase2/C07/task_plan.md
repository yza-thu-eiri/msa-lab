# P2-C07 Plan — 最小两层稀疏交互

## Goal

在不重开 C06 单层考古的前提下，建立两层独立 mode、逐层 KL/diagnostic ownership，获得
FF/SF/FS/SS 的层间交互证据和一段可恢复的 SS 短续训。

## Current checkpoint

```text
status: P2-C07 complete; planning workspace frozen
done: dual-layer integration; all schedule training; sync SS control tail; endpoint eval; schedule analysis
now: C07 complete; population audit and token correctness evidence preserved
next: Gate P2 review; do not add another C07 experiment arm
```

## 2026-10-29 — Investigation notebook restructuring

- [x] 把 Router 调查笔记改造成可从头回顾的案件档案，而不是继续按时间追加。
- [x] 每个排查阶段统一为：现象/问题 → 竞争假设 → 判别实验 → 关键数据 → 判断更新 → 边界 → 下一步。
- [x] 增加总览因果链、阶段索引、假设状态表与已知/未知边界；保留精确 artifact 入口。
- [x] 核对重组后所有数值、章节引用、Markdown 与 artifact links；不启动实验、不编辑 learner-owned 源码。

## 2026-10-29 — External-share PDF

- [x] 从探案笔记生成带封面、目录、中文字体、表格/图片分页和 MathML 公式的 A4 PDF。
- [x] 外部版移除本机 artifact 路径，保留互联网参考链接与证据名称。
- [x] 核对页数、A4 MediaBox、8张图片加载、正文滚动高度和多处视觉样本。

## 2026-10-29 — Reading edition and evidence ledger split

- [x] 新建面向快速回忆/学习的阅读版：普通语言术语、四个核心问题、关键数字、已知/未知和下一步。
- [x] 将完整探案笔记明确标为查账版，不再承担快速教学职责。
- [x] 泛化 PDF renderer，分别生成带不同封面与篇幅边界的阅读版和查账版。
- [x] 对两份 PDF 做页数、图片、链接、正文提取与视觉抽查；阅读版11页，查账版40页。

## Phase 1 — Architecture and ownership

- [x] 读取当前 model/config/engine/checkpoint 的 mode 与单 MSA-layer ownership。
- [x] 画出两层 producer/consumer/state flow，确认两层均为 dual-path MSA，mode 由逐层切换时刻产生。
- [x] 确认固定层数下 KL sum/mean 只是 `lambda` 重参数化；逐层 KL 必须保留，共享有效系数。
- [x] 冻结固定 per-segment mode state 的最小接口；schedule 由 segment/intervention orchestration 拥有。
- [x] 共同冻结 layer1 local-vs-cumulative diagnostic definition。
- [x] 冻结 synchronous / upstream-first / downstream-first 的共同 anchor、共同 horizon quality 与总成本口径；
      明确共同 horizon 不是长期 convergence 证明。
- [x] 冻结最小路径集合：FF→FF control、FF→FS→SS、FF→SF→SS、FF→SS。
- [x] 逐层方案在中间态达到稳定判据后切下一层，不使用任意固定等待窗口。
- [x] Offline hindsight 粗稳定规则冻结为：相对 FF 的 paired loss gap 在首次冲击后至少减半，且
      从候选 checkpoint 到 pilot 末端持续不再越界；绝对容差下限0.002。若无点满足，保守退回
      step20100并显式标注 fallback。它不是最终收益最优 timing search。
- [x] 粗估没有显示值得追求的收益，因此 online prefix-causal detector 未触发，不进入 C07 backlog。

停止边界：到这里以前不编辑 learner-owned 核心实现、不训练、不创建四组合长跑。

## Phase 2 — Minimal integration

- [x] learner 实现或明确授权实现两层构造与 per-layer mode。
- [x] 最窄 parity/ownership/checkpoint compatibility evidence。
- [x] 准备共同 anchor；layer0 Index 采用已训练权重 initializer，并明确不移植另一 trajectory 的 Adam state。

## Phase 3 — Four-mode replay

- [x] 冻结正式 checkpoint 集合：common anchor、两个 hindsight switch points、同步 SS step20100、
      两条 sequential SS step20100；先做 CUDA BF16 固定多 batch，异常时再补 FP32 precision split。
- [x] 重放 FF/SF/FS/SS，报告 loss interaction、逐层 local/cumulative error、layer1 support change
      与四状态 token correctness；28/28 population batches 完成。

## Phase 4 — SS short continuation

- [x] 冻结共同 horizon/quality 比较；三种 schedule 共享数据/状态起点，逐层中间阶段计入总成本；
      不把短 horizon 冒充长期 convergence。
- [x] 验证 mode、gradient/KL aggregation、state save/resume，并记录累计 Main pairs、forward proxy
      与当前 Reference wall time；长期 final-SS convergence 不属于本次已证明范围。
- [x] Hindsight arm 使用完整 pilot 曲线，每个顺序只选一个大致稳定点；结果明确标注为粗估而非最优上界。
- [x] 因 hindsight compute-to-quality 无有意义收益，未激活 Online arm；未来若重开，仍须遵守 prefix-causal state 合同。
- [x] learner review 后关闭 C07；深层传播与 train/held-out 同 cadence 动态按触发条件登记到回访 R。

### 已排执行队列

```text
FS stage100 完成
-> 自动验证20个 paired samples 与 step20100 final checkpoint
-> 选择 SF/FS hindsight-stable checkpoint
-> exact-preserving mode intervention: SF/FS -> SS
-> SF->SS continuation 100 steps
-> FS->SS continuation 100 steps
-> 人工分析共同 final-quality 与 cumulative compute（不自动宣称 convergence）
```

队列状态：`runs/c07_prepared/sequential_queue_status.json`。
选择与 intervention manifest：`runs/c07_prepared/sequential_continuation_manifest.json`。

### Post-analysis queue boundary

- [x] 在两个 switch checkpoint 上做切换前/后 zero-update replay，分开瞬时冲击与首5步适应。
- [x] 汇总同步/两种逐层路径在相同 global step 的 paired loss、恢复点、完整 held-out loss 与累计
      Main pairs / forward proxy / sampled Reference wall time。
- [x] 对冻结 checkpoint 集合完成固定多 batch interaction audit；7 checkpoints×4 batches，
      每个 checkpoint 3,072 sparse-active tokens。
- [x] 修正 standalone evaluator：dual-layer checkpoint 必须从 config 解析 per-layer modes，不能继续
      使用旧 scalar `main_mode_for_step`。
- [x] 若 hindsight point 为 step20100 fallback，则补同步 SS 到共同更长 horizon；否则不新增训练。

FS 实际只在 pilot 最后一个点进入阈值，缺少未来持续样本，按修订后的至少3点 persistence 合同
视作 endpoint fallback。已触发同步 SS `20100→20200` control tail，供 FS→SS 在相同数据游标比较。

## Deferred research opening — depth-aware scheduling

- [ ] 若 C07 显示层间 amplification/恢复差异，或进入 P3 后四层回访，比较统一阈值与逐层归一化
      readiness；候选量为 local error、support/margin stability、downstream gain、recovery time
      与 compute saving。
- [ ] learner 的待验证假设：增大 `d_model` 可能因更大的表示冗余与扰动分散空间而抑制相对切换
      影响；增加深度则更可能引入长传播路径、更多同时 intervention 与 support-boundary 级联。
      当前 C07 不扩展 width/depth sweep，进入正式深层任务时先测同步切换的规模效应，再决定是否
      重开分组/逐层 schedule。
- [ ] 只有未来 controller 允许 SPARSE→FULL 回退时，研究 hysteresis/minimum dwell time 防止 mode
      flapping；当前 one-way FULL→SPARSE schedule 不增加该机制。

## Errors encountered

| Date | Error | Resolution |
|---|---|---|
| 2026-10-23 | 无 C07 runtime/source error；C06 closure 首个跨文件 patch 的落点失败已留在 C06 plan。 | C07 设计审计继续使用逐文件、只读检查。 |
| 2026-10-23 | learner correction 的首个跨文件 patch 把 progress 文本误作 task-plan 锚点，写入前整体拒绝。 | 拆成 task/findings/progress 文件级 patch；没有部分写入。 |
| 2026-10-23 | 稳定阈值修订补丁引用了已被上一轮删除的旧 task 文本，写入前整体拒绝；随后一次重试又因同一 patch 对 task-plan 使用两个 update operation 被拒绝。 | 先读回实际段落，并把同一文件的修改合并为一个 update operation；两次均无部分写入。 |
| 2026-10-29 | 恢复审计的首个 planning patch 因 progress 锚点中漏掉一个空格而整体拒绝。 | 读回三个文件尾部后使用精确锚点重试；没有部分写入。 |
| 2026-10-29 | post-analysis queue 在首个 CUDA BF16 population audit 上以 exit `-4`（SIGILL）失败。 | 保留已完成产物；同参数单项重放及后续28/28 batches 均 exit 0，按未复现的瞬态 native/runtime failure 关闭。 |
| 2026-10-29 | PDF 首次渲染时 Playwright Chromium exit 127，缺少 `libnspr4/libnss3/libasound`。 | 将三个 Ubuntu runtime 包只解压到临时目录，通过局部 `LD_LIBRARY_PATH` 完成渲染；未修改系统或项目环境。 |
| 2026-10-29 | 第二轮 PDF runtime 直链下载停滞，且首次 `apt-get download` 因 login shell 落到 home 而非指定临时目录。 | 停止停滞的本轮下载，使用已完整下载且校验来源明确的 deb，只解压到 `/tmp` 后完成两份渲染；项目 Python 环境未变。 |
