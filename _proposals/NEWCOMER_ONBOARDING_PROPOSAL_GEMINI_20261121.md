# MSA-Lab 面向「从零跟学型新人」的探路者沉淀与引导架构方案

- **日期**：2026-11-21
- **起草方**：Gemini（供 GPT 独立分析后交叉审查）
- **状态**：`PROPOSAL_ONLY`（位于隔离提案分支 `chore/newcomer-onboarding-proposal-20261121`，未改动 `learn/phase3`、`main` 或已关闭的 `audit/*` 分支，不修改当前 `P3-C05-S01` 激活状态）
- **核验基准**：`learn/phase3@58817a7f8406fb4c838852acf8a0d9ba879f2a79`、`main`、`learn/phase1` 真实文件与目录树

---

## 一、从「零背景新人」视角实走的 5 个真实开箱卡点

直接按外部新人从仓库主页进入的默认路径核验后，当前仓库对原作者续学高效，但对从零跟学的新人存在 5 处结构性阻断：

1. **默认分支 `main` 停在 7 月旧版，与活跃学习线断层**
   - `main:README.md` 仍停留在 `msa_lab seed v0.2`、`Phases 1–4`、`pip install -e .[dev]`，未提及已演进至 Phase 3 的 `learn/phase3` 或新版课程总纲。
   - `main:LEARNER_DASHBOARD.md` 写着 `formal_learning_started: false`、`course_baseline: V1.5-seed-hardened`。
   - `main:AGENTS.md` 为早期简化版 `Codex Rules`，未指向 `COACHING_PROTOCOL.md` 与 `CURRENT_STATE.md`。
2. **「空白代码骨架」与「新版教材/验收测试」分居两个分支，切去 `learn/phase3` 直接剧透**
   - `main` 拥有干净无剧透的 Dense GQA 骨架（`src/msa_lab/{contracts,reference,kernels,sparse_metadata,backward,integration}/` 均为空包），但缺少 `learning_tasks/`、`learning_debug/`、`docs/learning/P1_C01..C04_*_TASK.md`、`docs/learning/hints/`、`COACHING_PROTOCOL.md` 与 `AI_INFRA_CURRICULUM.md`。
   - `learn/phase3@58817a7f` 拥有最新教学协议与全部 P1–P3 任务卡/测试，但 `src/` 已填满原作者完成的 P1–P2 源码，且 `runs/` 包含数千个历史运行目录（仅 `runs/p3_c04_s05_performance/` 即超过 2600 项），直接剧透并拉高克隆与检索噪音。
   - `learn/phase1` 则停在 P1-C04 做到一半的历史快照，并非从零起跑线。
3. **控制面与 AI 指令强绑定原作者个人存档**
   - `learn/phase3:docs/course_context/CURRENT_STATE.md` 锁定在 `active_chapter: P3-C05`、`active_task: S01_START_CARD.md`。
   - `PROJECT_INSTRUCTIONS.md` 与 `LEARNER_CURRICULUM_PROFILE.md` 深度绑定原作者的研究方向、阶段进度与历史错题画像。新人若直接喂给 AI 导师，导师会把新人误判为“已完成 C04 的原作者”。
4. **依赖锁死与硬件/克隆门槛未分层**
   - `main:pyproject.toml` 为跨平台配置（`requires-python = ">=3.12"`、`torch>=2.5`、`pytest>=8`）；但 `learn/phase3:pyproject.toml` 强锁定了 `requires-python = ">=3.12,<3.13"`、`torch==2.11.0`、`cuda-bindings==12.9.4` 及 `https://download.pytorch.org/whl/cu128` 显式索引——非 CUDA 12.8 / macOS / 纯 CPU 新人执行 `uv sync` 会直接受阻。
   - `learn/phase3:README.md` 默认给出 SSH 克隆地址（`git@github.com:yza-thu-eiri/msa-lab.git`）并以 RTX A4000 为背景；而实际上 **P1–P2 的语义、梯度与路由训练逻辑在纯 CPU 上即可完整跑通**，P3 才需要任意支持 Triton 的 CUDA GPU。
5. **治理密度高，缺少「3 分钟分流入口」**
   - 新人进门立即面对 `AGENTS.md`、`COACHING_PROTOCOL.md`、Oracle/Gate/raw-first 等内部术语与多层目录，缺少一页按目的分流（“观摩原作者进展” vs “从 P1-C01 亲手开写”）的极简起步卡。

---

## 二、核心架构：「探路者沉淀（Pathfinder Distillation）」双轨解耦

### 设计硬约束
- **不拖慢主线**：原作者日常在 `learn/phase3` 推进 C05 及后续章节时，**零额外双份同步负担**。
- **不污染真源**：`learn/phase3` 继续保持原作者个人学习与实验的单一真源，不掺杂通用新人模板。
- **无剧透、真可跑**：新人拿到的起跑工作树里，待手写模块必须真正为空、验收测试可直接运行、AI 导师起点必须干净。

### 双轨职责与沉淀节奏

| 轨道 | Git 载体 | 职责定位 | 包含资产 | 显式排除 |
|---|---|---|---|---|
| **探路主线（Author Track）** | `learn/phase1..3`（未来 `learn/phase4..`） | 原作者个人探索、真实试错、实验证据与课程演化真源 | 全量 `src/`、个人 `CURRENT_STATE` / `PROFILE` / `LEARNER_NOTES`、`runs/`、`evidence/` | 无 |
| **新人起跑线（Starter Track）** | 独立分支 `starter/phase1`（未来可按大版本打 tag，如 `starter-v1-p3`） | 面向从零跟学者的干净无剧透教材与 AI 引导包 | `main` 的空白 Dense 骨架 + 跨平台 `pyproject.toml`；通用版 `AGENTS.md` / `COACHING_PROTOCOL.md` / `AI_INFRA_CURRICULUM.md` / `CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md`；空白 `CURRENT_STATE.md`（初始 `P1-C01`）与去个人化 `PROJECT_INSTRUCTIONS.md`；`P1`（后续逐 Phase 增补）任务卡、`learning_tasks/`、`learning_debug/`、`hints/` 与导师侧错因库；1 页 `START_HERE.md` | 作者已写的 MSA `src/`、`runs/`、机器绑定 `evidence/`、作者个人 `LEARNER_NOTES` / `ERROR_REVIEW` / `PROFILE` |

### 低摩擦沉淀机制（挂钩 Phase Gate，严禁日常同步）
- **日常学习中**：原作者按现有规则正常写 `findings.md`、`LEARNER_NOTES` 和错误复盘，**不做任何面向新人的额外同步**。
- **每个 Phase Gate 收口时（批量下沉）**：每完整走通一个大阶段，一次性做 30–60 分钟的“探路沉淀”——将本阶段稳定下来的协议更新、环境排雷、导师侧错因线索以及新 Phase 的无剧透任务卡/验收测试，打包同步至 `starter/phase1`。
- **为何选独立 `starter/phase1` 分支而非单分支塞双目录**：单分支方案虽然省去跨分支同步，但新人 clone 时会拖下几千个历史 `runs/` 文件，且 `src/msa_lab/` 里已经摆着完整答案，无法真实复现“从空文件写起 → 跑 `learning_tasks/` 验收 → 维护干净 `git status`”的完整工程闭环。由于沉淀只在 Phase Gate 低频触发，独立分支的同步成本完全可控。

---

## 三、经验与避坑的「三层剧透边界」（核心教学设计）

原作者踩过一遍路后，最大的诱惑是把所有笔记直接喂给新人，但这会把“主动建构”退化成“看标准答案”。划界只需一条核心判据：**踩这个坑，能不能帮新人重塑关键的系统/算法直觉？**

### Layer 1 · 动手前必读（直接给标准解，消除零收益噪音）
- **环境、依赖与硬件排雷**：
  - 明确分层硬件门槛：P1–P2 纯 CPU 即可完整通过，P3 起需支持 Triton 的 CUDA GPU（不绑定 RTX A4000）；
  - 显式分离 CPU 与 CUDA 安装命令（HTTPS 克隆、不锁死 `cu128`）；
  - 提前沉淀纯环境雷区（如 WSL/Windows 下 Nsight Compute 的 `ERR_NVGPUCTRPERM` 权限问题、不盲目升级驱动/Toolkit）。
- **陌生表示与工具起步锚点**：复用 `CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md` 与 `PYTEST_DEBUG_WORKFLOW.md`，在接触 TTGIR/PTX/NCU 前先给最小语法与局部锚点，避免 blind-first 过载。
- **清晰题面与机械脚手架**：把非核心 Host plumbing、输入输出契约和稳定命名铺平，确保认知预算留在核心机制上。

### Layer 2 · 故意留白、踩完再对照（核心直觉建构坑，严禁前置剧透）
- **Math → Ownership → Tensor/Axis/Mask/State 映射坑**：例如把全局内存合法（`hq_ids < Hq`）混成 CTA 归属、漏 `[:, None]` 广播、混淆 `slot` 与 `block_id`、混淆 `other=0` 访存补值与 `-inf` Score Mask。这类坑只有让新人先按 `COACHING_PROTOCOL.md` 的四行语义契约亲手写、被独立 Oracle 拦下后，再对照复盘才能真正内化。
- **硬件与实验反直觉陷阱**：例如“源码循环外 `tl.load(Q)` 仍在循环内出现 `LDSM`”、“假 Full Support 测不出 Selection 正确性”、“跨步访问 L1 sectors 8× 但 DRAM 流量持平”。这些必须保留为机制讲授中的预测点或实验反例，严禁提前写成“避坑清单”。

### Layer 3 · 仅给 AI 导师看的「隐性错因与自检线索库」（高杠杆差异化资产）
- 沿用仓库既有的渐进披露设计（`docs/learning/hints/` + `P1_C01_SUPPORT_TASK.md` 要求“先手算再看 hint”），新增一份明确标为**导师侧按需参考**的文件（例如 `docs/learning/hints/COACH_PITFALLS_GUIDE.md`）。
- **每条只记 4 项**：`所属章与机制` / `原作者历史高发错因` / `触发后的最小反例切片` / `可迁移的一句话自检线索`。
- **防投影红线（极关键）**：文件顶部必须硬性规定——**这些条目仅代表原作者的探路样本，绝不预设新人会犯同样错误**。AI 导师**禁止**在新人动手前剧透，也**禁止**把原作者的 P0 短板强安在新人身上；仅当新人实际暴露同类错误时，才调用对应最小反例与自检线索，把探路经验转化为精准的“按需拦截网”。

---

## 四、克制的分阶段落地路线（不打断当前 C05-S01）

### Stage 0 · 最小路标（可选现做，约 15 分钟；也可延至 P3 Gate 后与 Stage 1 合并）
- **仅改 `main` 顶层导航（零代码改动，不破坏 `main` 的 Dense 基准定位）**：
  - 在 `main:README.md` 顶部加一段 15 行的「导览与分支说明」，说明 `main`（空白 Dense GQA 基准）、`learn/phase3`（原作者当前活跃探路分支）、HTTPS 克隆方式、CPU/GPU 分层门槛，以及“完整新人开箱分支计划于 P3 Gate 后抽取”。
  - 在 `main:LEARNER_DASHBOARD.md` 顶部加 1 行历史初始快照说明，消除 `formal_learning_started: false` 的误导。

### Stage 1 · 首次抽取 `starter/phase1`（建议锚定在 P3 Gate 收口后，或首位新人入场前）
1. **基于 `main` 切出 `starter/phase1`**，保持 `src/msa_lab/` 干净无剧透。
2. **解耦环境依赖**：保持 `pyproject.toml` 为跨平台依赖（`torch>=2.5`，可选 dev 组；文档单独说明 CUDA/Triton 安装建议，不锁死 `cu128`）。
3. **迁入通用教学与课程资产（仅去个人化版本）**：
   - `AGENTS.md`（去掉原作者本地特定路径绑定，保留核心 learner-first 与冻结 Oracle 规则）；
   - `docs/learning/COACHING_PROTOCOL.md`（直接复用已收口的新版 385 行三档互动内核）；
   - `docs/learning/AI_INFRA_CURRICULUM.md`、`CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md`、`PYTEST_DEBUG_WORKFLOW.md`、`KNOWLEDGE_RETENTION_MATRIX.md`（去个人历史进度列，留空白掌握状态）；
   - P1 任务卡、验收测试 `learning_tasks/phase1/`、调试驱动 `learning_debug/phase1/`、`docs/learning/hints/P1_C01..C04_HINTS.md`；
   - 空白模板：`docs/course_context/CURRENT_STATE.md`（`active_chapter: P1-C01`, `learning_branch: starter/phase1`, `hardware_target: <fill-your-device>`）、`docs/course_context/PROJECT_INSTRUCTIONS.md`（去个人研究方向占位符）、`docs/course_context/LEARNER_CURRICULUM_PROFILE.md`（空白观察模板）；
   - 新增 1 页 `START_HERE.md`（3 分钟上手流程）与首版脱敏 `docs/learning/hints/COACH_PITFALLS_GUIDE.md`（覆盖 P1–P3 实证高发错因，标明防投影红线）。
4. **端到端新人开箱验收**：在干净临时目录从零克隆 `starter/phase1`，纯 CPU 跑通 `pytest` 与 `configs/dense_smoke.json`，验证 `src/` 无剧透、相对链接全部可达、将 `PROJECT_INSTRUCTIONS.md` 喂给新会话 AI 导师能准确从 `P1-C01` 起步。

### Stage 2 · 持续探路沉淀（P4/P5/... 每次 Phase Gate）
- 仅在每个大阶段 Gate 关闭后，将新探清的章节任务卡、验收测试、环境排雷与导师侧错因线索批量合入 Starter 轨道；其余时间 100% 专注原作者自己的研究与学习。

---

## 五、供 GPT 交叉审查的 4 个聚焦问题

1. **分支隔离 vs 单分支维护**：针对“无剧透 + 无 `runs/` 噪音 + 低维护债”，独立 `starter/phase1` 分支（挂钩 Phase Gate 同步）是否是当下最稳妥的解耦方式，还是有更轻的替代架构？
2. **环境与依赖可移植性**：`learn/phase3:pyproject.toml` 对 `pytorch-cu128` / `torch==2.11.0` 的强锁定在 Starter 轨道必须剥离；应如何在不破坏原作者本地可复现性的前提下，为新人提供清晰的 CPU / 任意 CUDA 分层安装路径？
3. **导师侧错因库的边界风险**：引入 `COACH_PITFALLS_GUIDE.md`（Layer 3）来承载原作者踩过的真实高发坑，如何从协议措辞上最大程度防止 AI 导师“提前剧透”或“把原作者画像投射到新人”？
4. **落地节奏**：现阶段是否只做 Stage 0（极轻量 `main:README.md` 路标），还是连 Stage 0 也延后、确保当下 100% 零分心投入 `P3-C05-S01`？
