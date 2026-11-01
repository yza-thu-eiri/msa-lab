# P3-C02 Learner Notes

本页记录 P3-C02 中有长期恢复价值的真实学习过程、机制锚点与证据边界；不是课程合同或逐轮聊天转录。动态 checkpoint 以 [CURRENT_STATE](../../course_context/CURRENT_STATE.md) 为准，章节范围以 [C02 TASK](../../course_context/courses/phase3/C02/TASK.md) 为准。

## S01 · Program/Tile 到真实 `partial_sum` 执行

### 实验场景与原始证据

learner 本人于 2026-11-01 在 RTX A4000（SM86）运行最小 Triton `partial_sum`：

```text
x = torch.arange(256, device="cuda", dtype=torch.float32)
grid = (1,)
BLOCK = 256
num_warps = 4
tl.load → tl.sum(axis=0) → tl.store
```

本地 raw run：

```text
runs/p3_c02_partial_sum_learner/20261101_151553/
```

观察到的原始事实：

```text
Python 3.12 环境
torch=2.11.0+cu128
Triton=3.6.0
device=NVIDIA RTX A4000, capability=(8, 6)
exit_code=0
kernel_out=32640.0
torch_reference=32640.0
exact_equal=True
available_ir=['cubin', 'llir', 'ptx', 'source', 'ttgir', 'ttir']
```

完整 `stdout_stderr.log`、`partial_sum.ttgir`、`partial_sum.ptx` 与 exit code 均原样保留，并在 S02 收口时随非 checkpoint `runs/` 纳入 Git。本页只保存可恢复的解释和路径，不替代原始文件；是否已远程备份仍以对应 push 后核验为准。

### 教学流程的真实失误与修复

最初要求 learner 在没有 IR/汇编背景的情况下直接阅读完整 TTGIR/PTX 并自行找证据，属于教学设计失败。learner 明确说明此前没有读过 LLVM IR、PTX、CPU/GPU 汇编或其他编译器中间表示；因此“先看 raw”不能解释成“没有语法和阅读入口地盲看”。原始文件的存在只证明实验产物可追溯，不证明 learner 已能理解。

有效修复不是退回重讲 `tl.sum` 或 GPU 基础，而是补当前真实 blocker——编译器表示阅读：

```text
TTGIR 单行句型、输入/输出/类型
→ pointer Tensor 的 range/splat/addptr/load
→ loc/callsite 源码映射
→ blocked layout 的元素/线程/warp/CTA 单位
→ tt.reduce 的合并区域与 basic block
→ PTX directive、虚拟寄存器、predicate 与线程私有状态
→ tid.x 到地址与向量 load
→ warp butterfly
→ shared memory + CTA barrier 的跨 warp 交接
→ predicate 控制的最终 global store
```

该顺序下 learner 从“文件完全看不懂”推进到能独立手推局部地址、主动识别跨 warp 桥接设计并指出看似冗余的 lowering。以后进入新的 IR/ISA/Profiler 表示时，应先确认阅读背景并教授最小语法；**raw-first != blind-first**。

### TTGIR：从逻辑 Tensor 到 GPU 布局

TTGIR 的最小阅读句型是：

```text
结果名字 = 操作 输入 : 类型/布局信息  loc(源码位置)
```

`tt.make_range → tt.splat → tt.addptr → tt.load` 把高级表达 `tl.load(x_ptr + offsets)` 展开为：生成 `0..255`、把基础指针扩展到逻辑形状、按 FP32 元素偏移形成 256 个地址、再读取数据。`loc`/`callsite` 只负责把内部操作追溯到 Python/Triton 源码，不参与 GPU 计算。

本次真实 layout：

```text
sizePerThread = [2]
threadsPerWarp = [32]
warpsPerCTA = [4]
order = [0]
```

因此一维 Tile 的映射为：

```text
2 elements/thread × 32 threads/warp × 4 warps/CTA = 256 elements
```

同一个 `#blocked` 布局附着在 offsets、pointer Tensor 与 loaded values 上，表示逐元素数据流沿用同一逻辑位置到线程的分工。`tt.reduce` 的 region 规定两个 FP32 部分值以 `arith.addf` 合并，输入 `tensor<256xf32, #blocked>`、输出 `f32`；这里的 `^bb0` 是编译器 basic block，不是 CUDA Thread Block/CTA。TTGIR 仍描述归约语义，未指定最终 shuffle/shared-memory 指令。

### PTX：从线程地址到 CTA 总和

PTX 中 `.reqntid 128` 与 TTGIR 的 `4 × 32` 对齐。`.reg .b32 %r<32>` 声明 `%r0..%r31` 这组 PTX 虚拟寄存器名字，不是最终每线程物理寄存器占用；后者要看 `ptxas`/CUBIN/SASS 资源信息。

地址与读取路径：

```text
t = tid.x
first_element = 2t
address = x_ptr + first_element × 4 bytes
ld.global.v2.b32 → x[2t], x[2t+1]
add.f32 → 每线程一个两元素局部和
```

`and`/shift 中部分操作在固定范围内可数学化简，但它们来自通用 blocked-layout 坐标公式；PTX 中保留不等于最终 SASS 必然逐条执行，不能把 PTX 直接当成最终硬件成本证据。

warp 内 reduction 使用 `shfl.sync.bfly`，距离为 `16, 8, 4, 2, 1`。XOR 每轮翻转 lane id 的一个 bit：伙伴仍在 `0..31`、配对对称、覆盖范围从 1 份逐轮翻倍到 32 份。`shfl.sync` 负责参与 lane 的交换/同步，新目标寄存器保留下一阶段结果而不覆盖上一阶段源值。五轮后每个 lane 持有本 warp 的 64 元素和，尚不是 CTA 的 256 元素总和。

跨 warp 路径：

```text
四个 warp 的 lane 0
→ 分别把 warp 和写到 shared + {0,4,8,12} bytes
→ bar.sync 0 等待并保证 shared 写入可见
→ warp 0 的 lane 0..3 各读一个 warp 和
→ XOR 2、1 两轮 shuffle 得到 CTA 总和
→ predicate 最终只允许 tid 0 写 out[0]
```

shared 槽位地址的 lowering：

```text
warp_id = tid / 32
byte_offset = warp_id × 4
            = (tid >> 5) << 2
PTX 以等价的 (tid >> 3) & 12 清除 warp 内变化，得到同一 warp 共用的 {0,4,8,12} 字节偏移
```

`%r26` 保存 shared base，`%r25` 保存 warp 槽位偏移，`%r3 = %r26 + %r25` 保存当前 warp 的有效 shared-memory 地址；`%r4` 保存要写入的 warp 和。寄存器中的地址、寄存器中的数据与 `[%r3]` 指向的 shared-memory 位置必须区分。

当前 PTX 在 CTA 总和形成后还包含 `shared store → barrier → shared load → tid 0 global store` 的通用收尾结构；对单标量输出看似可简化，但没有 SASS 证据，不能宣称 A4000 最终原样执行或已消除这些操作。

### Learner 已展示与尚未证明

本轮即时学习中，learner 已能：

- 由 `tid.x` 手推 `x[2t]、x[2t+1]` 的地址与字节偏移；
- 解释 XOR butterfly 为什么不越出 warp、为什么每轮扩大覆盖范围；
- 区分 `shfl.sync` 的 lane 协作与新寄存器对阶段值的保存；
- 识别 shared memory 是跨 warp 桥梁、barrier 解决不同 warp 进度和可见性；
- 区分 shared base、偏移、有效地址、寄存器数据和 shared-memory 槽位；
- 说明 PTX 虚拟寄存器/虚拟 ISA 不等于最终物理寄存器/SASS 成本。

这些是同日、带引导的理解证据。尚未证明：跨日独立保持、无提示阅读陌生 Kernel、SASS/最终资源占用、不同 `num_warps` 的映射、性能、尾块 mask、多程序实例或正式 S03/S05 Gate。

## S02 · Load / Store / Mask

### 实际实现与原始证据

learner 本人完成并运行最小逐元素 Kernel：

```text
y[i] = x[i] + 1
N = 300
BLOCK = 256
grid = (2,)
num_warps = 4
x = torch.arange(300, device="cuda", dtype=torch.float32)
```

实现与 raw run：

```text
runs/p3_c02_tail_mask_learner/tail_mask_experiment.py
runs/p3_c02_tail_mask_learner/20261101_202413/
```

原始目录保存实际命令、合并的完整 stdout/stderr 与退出码。运行环境为 RTX A4000 / SM86、torch `2.11.0+cu128`、Triton `3.6.0`；观察到：

```text
exit_code=0
input_x=0..299
kernel_y=1..300
torch_reference=1..300
elementwise_equal=300 个 True
mismatch_indices=[]
exact_equal=True
max_abs_error=0.0
```

stderr 开头有 Triton launcher C 编译阶段的 `_POSIX_C_SOURCE` 重定义 warning，但没有 Kernel 编译错误、CUDA 错误或数值失败，进程最终正常返回 0。本次 learner 实现第一次真实运行即通过，没有为了得到 PASS 而修改 Kernel；不能虚构“错误—修复”过程。

### 数据所有权、指针与 Mask

两个 Program Instance 先产生各自的 256 个**候选**全局下标，而不是先得到一个有效数量：

```text
program 0: offsets = 0..255，256 个都有效
program 1: offsets = 256..511
           256..299 有效，共 44 个
           300..511 无效，共 212 个
```

`mask = offsets < n_elements` 是与 256 个候选位置一一对应的布尔 Tensor。`x_ptr` / `y_ptr` 是单个带元素类型的基础指针；`x_ptr + offsets` / `y_ptr + offsets` 是与 offsets 同形状的候选指针 Tensor，元素下标在 lowering 时再换算为 FP32 的字节偏移。masked load 只对 mask 为真的地址真实读取，mask 为假的逻辑槽位取 `other=0.0`；所有槽位随后都执行 `+1`，所以 212 个无效槽位逻辑上得到 `1.0`。masked store 再次使用同一 mask，只有 44 个有效尾块结果能写入 `y`，其余计算值被丢弃。

当前 Kernel 只有逐位置算术、比较和访存，没有位置之间的信息合并；`program_id` / `n_elements` 是标量，`local_offsets` / `offsets` 是整数 Tensor，`mask` 是布尔 Tensor，load 后的 `value` / `output_values` 是 FP32 Tensor。Triton 的逻辑 Tensor 不表示为这些中间量额外分配全局显存；编译器后续把逻辑位置映射到线程与寄存器。

### 实际测试边界与证据解释

本次完整打印并对照全部 300 个输入、Kernel 输出和独立 PyTorch Reference，特别覆盖：

```text
i=255: x[255]=255 -> y[255]=256   （program 0 末尾）
i=256: x[256]=256 -> y[256]=257   （program 1 开头）
i=299: x[299]=299 -> y[299]=300   （最后一个有效元素）
```

这证明两个 Program 对 300 个有效输出的覆盖连续、没有可见遗漏或数值不一致，且同步后没有浮现 CUDA 错误。源码中 load/store 都带同一逐位置 mask，结合 Triton Mask 语义，支持 212 个尾部无效逻辑位置不发生真实读写；但仅凭 `y[0:300]` 数值正确，不能单独直接观察输出分配之外是否发生写入。本轮没有使用 canary/guard allocation、compute-sanitizer，也没有读取 S02 自身的 TTGIR/PTX，因此不把这些写成已验证事实。

### Learner 已展示与尚未证明

learner 已能用自然语言先描述每个 Program 的候选位置、逐位置合法性、读取—计算—写回，再亲手转成 Triton；能区分“有效 count”与真正用于访存的逐位置 mask；能解释 `other` 不会自动停止后续计算，Store Mask 仍必需；能区分基础指针、指针 Tensor、数值标量和数值 Tensor，并把 Triton 的 typed pointer element offset 接回 PTX 的字节地址计算。

这些是同日、当前具体 Kernel 上的实现与解释证据。尚未证明：跨日独立保持、陌生形状/多维布局、其他 `N/BLOCK`、S02 TTGIR/PTX lowering、直接越界检测、不同 `num_warps`、性能，以及任何 S03 Reduction、S04 Online Softmax、S05 或 C02 Gate 结论。

## S03 · 两阶段 Reduction 与执行布局

### 实际实现与原始证据

learner 本人设计、实现并运行两个 Triton Kernel：

```text
partial_reduce_kernel:
  x[N] -> partial[ceil(N / BLOCK)]
  每个 Program 只归约自己的输入 Tile，并写 partial[pid]

final_reduce_kernel:
  partial[num_partials] -> result[1]
  只启动一个 Program，归约所有有效 partial 并写 result[0]
```

固定配置为 FP32、`BLOCK=256`、`num_warps=4`；源码与三次不覆盖的 raw run 位于：

```text
runs/p3_c02_two_stage_sum_learner/two_stage_sum_experiment.py
runs/p3_c02_two_stage_sum_learner/20261101_215954/  # Stage 1, N=300
runs/p3_c02_two_stage_sum_learner/20261101_222302/  # 两阶段, N=300
runs/p3_c02_two_stage_sum_learner/20261101_223353/  # 六形状回归
```

三次运行均由 learner 在 RTX A4000 / SM86、torch `2.11.0+cu128`、Triton `3.6.0` 环境亲自执行，exit code 均为 0。最终回归完整打印输入且无 `...` 摘要，原始结果为：

```text
N=1   partial=[0]                  result=0       reference=0       matches=True
N=256 partial=[32640]              result=32640   reference=32640   matches=True
N=257 partial=[32640, 256]         result=32896   reference=32896   matches=True
N=300 partial=[32640, 12210]       result=44850   reference=44850   matches=True
N=512 partial=[32640, 98176]       result=130816  reference=130816  matches=True
N=513 partial=[32640, 98176, 512]  result=131328  reference=131328  matches=True
```

`N=257/513` 分别让新增尾块只拥有 `x[256]` / `x[512]` 一个有效元素，直接暴露第一阶段 Grid、partial 槽位和尾部单位元是否随整块边界正确变化。最终数值与 PyTorch `torch.sum(x)` 的打印值一致；`matches` 使用默认 `torch.allclose`，本轮没有另设零容差 assert，因此 raw 数值仍是必要证据，不能只引用布尔摘要。

### 两阶段所有权与单位元

第一阶段的有效边界属于原始输入：

```text
num_partials = ceil(N / BLOCK)
grid_stage1 = (num_partials,)
Program pid 拥有 x[pid * BLOCK : (pid + 1) * BLOCK]
Program pid 只写 partial[pid]
mask = offsets < N
```

不同 Program 不写同一个地址，因此不需要 atomic；它们也不会在一个普通 Kernel 内自动跨 CTA 合并。Host 先分配 `partial`，把 CUDA Tensor 直接传给 Triton Launcher；Launcher 取得设备存储起始地址，Kernel 内 typed pointer 的 `ptr + offset` 再按元素类型形成具体地址。

第二阶段的消费者是 `partial`，所以有效边界必须是 `num_partials`，不是原始 `N`：

```text
offsets = 0..BLOCK-1
mask = offsets < num_partials
```

若在 `N=300` 时错误使用 `offsets < N`，`0..255` 会全部为真，但 `partial` 只有两个元素，因而会越过 `partial[0:2]` 的所有权边界。两个 Kernel 在同一 CUDA Stream 中顺序提交，Stage 2 会排在 Stage 1 后；实验中的显式 `torch.cuda.synchronize()` 额外建立了清楚的错误/观察边界，并非实现同 Stream 依赖所需的跨 CTA barrier。

两阶段的 masked load 都使用 `other=0.0`，因为 0 是 sum 的加法单位元：Mask 负责不访问无效地址，`other` 负责让已存在的无效逻辑槽位不污染后续 `tl.sum`。这不是所有 reduction 的通用占位值；max 的尾部应按比较语义考虑 `-inf`。

### JIT、编译期形状与运行时有效长度

`@triton.jit` 把普通 Python 函数包装成 Triton Kernel：函数体不是由 CPython 逐行计算，而是在 Launch 时按参数类型和编译期常量生成 GPU 程序。函数签名中的 `BLOCK: tl.constexpr` 表示编译器生成代码时已知的值；普通的 `N` / `num_partials`、设备地址和 `program_id` 是运行时值。

本轮最关键的修正是区分：

```text
BLOCK          -> 决定 tl.arange 和逻辑 Tensor 的固定形状
num_partials   -> 决定固定形状中哪些位置本次有效
```

learner 最初在第二阶段写 `tl.arange(0, num_partials)`；这把运行时有效长度误当成编译期向量形状。修正为 `tl.arange(0, BLOCK)` 后，用 `offsets < num_partials` 产生运行时 Mask。类似地，归约轴、静态 reshape/创建形状和静态展开结构需要编译期可知；数值、地址运算、比较和 Mask 可以使用运行时参数。`num_warps` 则是 Launcher/编译配置，不是 Kernel 函数体内的普通形参。

### 真实卡点、错误分类与教学修复

S03 最初的脚手架把实现步骤直接列成 TODO，提前泄露了 learner 本应自行设计的逻辑；该尝试应视为 `PROMPT_CONTAMINATED / INVALID_FOR_BASELINE`，随后改为只给输入、输出、所有权与禁止事项的函数合同，由 learner 自行盘点核心实现。

实际 Host/API 学习中出现并在运行前静态 review 修复：重复创建 `x` 时漏写 FP32 dtype、Host 侧误用 `tl.cdiv` 而非 `triton.cdiv`、缺少 `kernel[grid](...)` Launch 形式、`partial_ptr` 参数名拼错、单复数变量名不一致，以及漏传 `num_warps`。这些问题说明 learner 当时缺少 Host→Launcher→设备地址的具体 API 模型，不代表两阶段归约概念失败；没有对应的失败 raw run 或 stderr，不能写成实际运行错误。

第二阶段初稿还遗漏 masked-load 的 `other=0.0`；Mask 只阻止非法读取，不能替代后续求和所需的逻辑值。回归循环初稿使用 `for N in test_sizes`，同时在循环前读取 `N` 设置打印阈值，可能触发 Python 局部变量未赋值；该问题也在运行前修复为 `n_elements`，并用 `max(test_sizes)+1` 保证完整打印。

Pylance 对 `triton.cdiv` 的 `ConstexprFunction` 返回类型和 Launcher 的 `num_warps` 缺少完整静态认识；本轮使用显式 `int(...)` 与局部 `pyright` 忽略，保留全局 `basic` 类型检查，从而没有为了消除 Triton 误报而隐藏真实参数拼写错误。

本轮卡点应按层区分，不能统一写成“Reduction 不理解”：

```text
机制理解缺口：运行时有效长度不能决定编译期 tl.arange 形状；Mask 与 other 的职责曾混在一起。
工程边界缺口：起初不清楚 CUDA Tensor 如何由 Launcher 转成设备基础地址，以及 grid/meta 参数如何进入 Launch。
Python/PyTorch API 不熟：torch.full 的动态形状与 NaN 哨兵、f-string 输出、torch.cuda.synchronize、
                    torch.allclose 的容差、torch.set_printoptions 的显示作用、函数局部变量作用域。
教学方问题：初始脚手架提前列出核心步骤，污染了 learner 自主设计基线。
```

其中前两类需要在后续真实 Kernel 中复用验证；第三类是首次接触或 API/语法提取问题，应提供最小语法支持，不能据此推断 learner 不懂两阶段算法。`torch.allclose` 的默认相对容差在 `44850` 附近可允许约 `0.4485` 的差值，因此 learner 进一步确认不能只看 `matches=True`，还要保留和检查 raw result/reference。

### Learner 已展示与尚未证明

learner 已能从自然语言合同推导两阶段数据流，解释 CTA 内 `tl.sum` 与跨 CTA 合并的边界；亲手实现两个 Kernel 的 offsets、Mask、load、sum 与 store；设计 `num_partials`、中间 Tensor、两个 Grid 和 Launch 顺序；区分 Host Tensor、设备基础地址、指针 Tensor、编译期形状和运行时有效长度；并能解释为什么第二阶段必须按 `partial` 的长度 Mask。

当前证据只覆盖 FP32 `arange` 输入、sum、`BLOCK=256`、4 Warp、最多 3 个 partial 和单个 A4000 环境。尚未证明 `num_partials > BLOCK`、任意大 N 的多轮归约、max 的真实实现、不同 tile/warp 布局、数值困难输入、性能、S03 新 IR/PTX、Profiler、Online Softmax、S05 或整个 C02 Gate。单 CTA 第二阶段最多覆盖 256 个 partial，即当前结构只在 `ceil(N/256) <= 256` 的范围内完整；更大输入需要后续多轮方案，但不在本单元扩展。

## 下一自然接口：S04 Online Softmax

S03 已以 learner-owned 两阶段 sum 与六形状回归收口。下一轮先从一段 logits 的数值稳定 softmax 出发，恢复每段需要保存的最大值与指数和，以及新分段到来时旧状态为什么必须重标定；在自然语言、数学与 Tensor 所有权清楚前不写完整 Kernel。当前不自动开始 S04，不进入 benchmark、Profiler、S05 Gate 或 C03。
