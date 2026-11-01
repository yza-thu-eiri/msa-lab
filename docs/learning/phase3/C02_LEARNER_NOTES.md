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

完整 `stdout_stderr.log`、`partial_sum.ttgir`、`partial_sum.ptx` 与 exit code 均保留在该 gitignored 目录；**raw run 未进入 Git、尚未验证远程备份**。本页只保存可恢复的解释和路径，不替代原始文件。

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

## 下一自然接口：S02 Load/Store/Mask

下一步只使用：

```text
N = 300
BLOCK = 256
grid = (2,)
```

先手推两个 program instance 的 `offsets`、第二个 Tile 中 `256..299` 的有效位置与 `300..511` 的越界位置，再确定 `mask = offsets < N` 对 masked load 的填充值和 masked store 的禁止写入语义。数据所有权与不变量达成共识后，learner 再实现并亲自运行最小 elementwise/copy Kernel；不从 S01 直接跳到 benchmark、8-Warp、online softmax 或 C03。
