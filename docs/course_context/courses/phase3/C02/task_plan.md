# P3-C02 S02 收口、Run 归档与同步计划

## 目标

依据 learner 已完成的本地 S02 Kernel 与原始运行证据，正式收口 S02、将适合公开仓库的 `runs/` 原始产物纳入 Git，并安全提交推送到 `origin/learn/phase3`；不运行 GPU、不启动 S03、不宣称 C02 Gate 完成。

## 当前阶段

全部完成；下一学习动作由 CURRENT_STATE 指向 S03 Reduction 设计。

## 阶段

1. [complete] 核对分支、工作区、S02 代码与 raw run；盘点 `runs/` 的体积、文件类型、现有 tracked/ignored 状态及敏感风险。
2. [complete] 决定最简单的 `runs/` 跟踪/排除策略，记录证据边界。
3. [complete] 最小更新 Learner Notes、TASK、CURRENT_STATE、COACHING_PROTOCOL、`.gitignore` 与 planning 记录。
4. [complete] 静态验证文档一致性、准备提交文件清单、秘密/大文件检查；不重跑实验。
5. [complete] commit、非强制 push，并从远端核验提交与重要文件。

## 关键边界

- 不覆盖、裁剪或重写任何原始 Run。
- 不运行 Python/GPU、benchmark、Profiler 或 S03 实验。
- S02 可关闭；C02 Gate 保持未完成。
- `CURRENT_STATE.md` 继续是唯一动态进度真源；planning 只保存执行轨迹。
- 默认完整跟踪 Run；只排除凭据、敏感信息、极端体积权重/数据或明确平台限制对象。

## 决策记录

| 决策 | 理由 |
|---|---|
| 使用 C02 chapter-local planning workspace | 根目录三文件属于已关闭的 C01，不覆盖或跨章节复用；当前工作确实是复杂多步收口。 |
| 默认跟踪所有非 checkpoint Run | 约 300 MiB、无单文件平台限制且敏感扫描无候选；符合原始证据优先偏好。 |
| 继续忽略 `*.pt` / `*.pth` | 1245 个训练 checkpoint 合计约 3.19 GiB，属于明确应排除的大型权重集合。 |

## 错误记录

| 错误 | 尝试 | 处理 |
|---|---:|---|
| 敏感扫描的 shell 正则包含冲突引号，命令提前结束 | 1 | 未改动仓库；改用不含嵌套单双引号的简化正则重新扫描。 |
| 全量 staged whitespace check 命中历史 raw CSV/命令日志原有行尾空格 | 1 | 按“原始 Run 不得重写”保留；改为要求 docs/.gitignore 单独通过，raw 用范围、哈希、敏感项与大小检查。 |
