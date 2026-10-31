# W05 本地来源审计

状态：`DONE_WITH_GAPS`。所有数值来自 W09 catalog 指向的本地 JSON/CSV 或本轮对其重算；checkpoint 仅做 bytes hash。

## S1：token effects / cohorts / odd flips

- `token_effects.csv` 实际 83616 行；summary 也是 83616。top-1 changed 实际 3951。
- 四个专门 cohort 从 membership 逐行重算为：large-internal/small-task 2021、small-internal/large-task 112、FULL-correct/SPARSE-wrong 1175、FULL-wrong/SPARSE-correct 691。
- odd flip 是 30 个 C 与 28 个 D；replay 另含 8+8 个 control，所以 records 总数 74，不能把 74 当 odd-flip 数。
- token CSV 的 NTP 恒等式重新检查最大误差 3.6129915e-07；summary 的历史检查值因浮点计算路径可略有不同。

## S2：selection / policy

- Oracle raw table 83616 tokens × 2 groups；重算 Router/Oracle mean Coverage 为 0.957630857 / 0.962351275。
- 58 个 odd flips 中 42 个 Router/Oracle support identity，16 个 mismatch；只对后者存在 oracle mismatch replay。
- morphology：167232 group rows，Peak/Total non-local block 一致率 0.958793772。
- recency：local 进入 Peak/Total top-2 的比例 0.955660400 / 0.948102038。
- forced-local 只影响 4681/83616 tokens；全体 forced/unforced Coverage 0.957630813 / 0.961279213，NLL 1.656358 / 1.653112。当前平均净值偏向 unforced，但这不是未来深层系统的普遍定理。
- 没有尝试恢复已记录删除的 SIGSEGV 不完整 CSV。

## S3：C06-D stage100 与 trajectory5

- stage100 FULL/SPARSE 两条 run 共享 step-20k baseline hash `46c0cdc81a7456fb4bf5cd2d3a543f7aac9e4834b0f1dab5924df0f20c2140ce`；endpoint 分别是独立 checkpoint hash `a6290b5362f57f0dad8c6e75c73aab32ac3d522c3bdf02102075e29a1d9e977d` / `8a73f7d78adc62cea81e34d02a2e7c9b5b997176b23873a7e9c0a987162a8546`，实际 bytes hash 均匹配。
- stage100 paired audit：FULL-trained endpoint sparse-minus-full NTP 0.013903370；SPARSE-trained endpoint 0.004663325。它们是不同训练分叉，不是同一 trajectory 的两个采样点。
- `trajectory5` 是从同一逻辑 step-20k source 各自重新运行的两条 dedicated run，每 5 step 保存一次，20005–20100 共 20 点/branch；它不能与先前 stage100 run 当成同一条 trajectory。
- preliminary 与 formal JSON 使用同一 dedicated trajectory5 数据和同一端点；preliminary 是较早分析格式，formal 增加累计 ABA/return 指标，不是又一条训练。
- 四条 run manifest 都只报告 commit，未保存 dirty-state；当时源码 dirty 状态为 `UNKNOWN`。

## 来源身份

- token summary SHA `2ed3e42b80a294212d49d788df6f680718664c98fbc7e640ec0cd2545d2489bc`。
- oracle summary SHA `b6a3a99adb87bf0bc98da25cdb671312785fb32844392e514b46d918b9b6fbbd`。
- forced-local summary SHA `ac4814833eb13fca00fd723c4fe229aa8482b58d0aebff4e1fa9a64d9f7d2290`。
- formal trajectory summary SHA `2fb28b92a5ab3fe323d6452479e106bd75d0bee89a97d6f5c14cb941473fb776`；preliminary SHA `174c1c3300466c6d9639810762371d02aa013939aa0e7c31e0648b6962a2c353`。
