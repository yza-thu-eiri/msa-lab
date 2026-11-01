# P3-C02 基础概念真源：Kernel / Grid / CTA / Block / Warp / Thread / SM / Triton Instance / Tile

> **使用范围（先固定，不口头反复变动）**：NVIDIA RTX A4000（SM86）；常规 CUDA Kernel；普通 Triton JIT、单 CTA 的 Program Instance（`num_ctas=1`），不使用 Hopper/Blackwell 的 CTA Cluster / Multi-CTA 功能。该范围内“一个 Triton Program Instance 对应一个 CTA”是可以直接使用的确定映射；**Program Instance 与 CTA 是不同抽象层的对应，不是两个词在所有模式下互为同义词**。
>
> 本页专门解决 P3-C02 初期反复出现的“Block 既像数据量又像线程组”“Instance 究竟是不是 Block”“SM 也是线程层级吗”等概念混淆。**如果本页尚未理解，不要继续向 learner 堆 API、offsets 练习、IR 或 Triton Layout 名词**。当前章节任务见 [C02 TASK](../../course_context/courses/phase3/C02/TASK.md)；教学顺序见 [COACHING_PROTOCOL](../COACHING_PROTOCOL.md)。

## 1. 先分四种本质上不同的东西

| 分类 | 概念 | 精确定义 / 对象 |
|---|---|---|
| **程序** | **Kernel** | 可被 GPU 执行的函数（代码定义）；**Kernel Launch** 是调用这份函数并启动一次并行工作；一个 Launch 形成一个 Grid。代码与一次调用不是同一个对象 |
| **逻辑执行组织** | **Grid** | 一个 CUDA Kernel Launch 创建的全部 Thread Blocks；其大小是**工作组数量**，不是 SM 数 |
| **逻辑执行组织** | **Thread Block = CTA** | **完全同义**：CTA = Cooperative Thread Array，是一组执行该 Kernel、可在 Block 范围内协调的 CUDA Thread；一个 CTA 被分配给一个 SM；Block 层的 Shared Memory 与同步范围在这里 |
| **逻辑执行组织 / 硬件调度分组** | **Warp** | SM 组织并调度一组线程的基本单位；在 A4000 上固定 **32 Threads / Warp**。Warp 内各线程有自己的状态，SIMT 共同执行指令；不是一个独立的 CUDA Core |
| **逻辑执行主体** | **Thread** | CUDA Thread 是带独立索引、寄存器状态和执行状态的逻辑执行上下文；不是物理 CUDA Core；程序从它的视角写，GPU 执行它的指令 |
| **物理资源** | **SM** | Streaming Multiprocessor：包含 Warp Scheduler、寄存器文件、执行单元、Shared Memory 等，负责实际执行分配到它的 CTA；一个 SM 能同时驻留**多个 CTA**（若资源允许） |
| **Triton 工作抽象** | **Program Instance** | 同一份 Triton Kernel 逻辑在 Grid 中一次工作实例的执行；由 `tl.program_id` 得到实例的工作编号；**本章单 CTA 模式下，一个 Instance 映射一个 CTA** |
| **Triton 数据抽象** | **Tile** | 一个 Instance 内参与计算的一组**逻辑数据元素**，可以是 1D/2D/多维；不是 Thread/CTA/SM 的另一种名字 |
| **Triton 编译参数** | **BLOCK_SIZE / BLOCK** | 在具体程序中通常给出逻辑 Tile 在某一维的元素数；**不是 CTA 的 Thread 数** |
| **Triton 执行配置** | **num_warps** | 单 CTA 模式下一个 Instance 对应 CTA 中的 Warp 数；在 A4000 上该 CTA 的线程数 = `32 × num_warps` |

**最重要的四个等式/不等式：**

- `CTA = CUDA Thread Block`，这是**术语同义**，不是“大约相当于”。
- `Warp = 32 CUDA Threads`，这是**当前 A4000 的硬件线程分组**。
- `SM ≠ CTA ≠ Warp ≠ Thread`；SM 是硬件，后三者是执行组织；SM 执行 CTA 中的 Warp。
- `Triton BLOCK_SIZE ≠ CUDA blockDim.x`；前者是 **Tile 元素数**，后者是 **CUDA Thread Block 的 x 维线程数**。

## 2. 两张不能混为一谈的层级图

**逻辑执行组织：**

```text
同一份 Kernel 函数（代码）
   │
   └── Kernel Launch（一次调用）
        └── Grid（一次启动的全部线程工作组）
             ├── CTA / Thread Block #0
             │    ├── Warp 0：32 Threads
             │    ├── Warp 1：32 Threads
             │    └── ...
             ├── CTA / Thread Block #1
             └── ...
```

**物理执行：**

```text
GPU（物理设备）
 ├── SM 0：负责执行分配来的一个/多个 CTA，调度内部 Warps
 ├── SM 1：负责执行分配来的一个/多个 CTA，调度内部 Warps
 └── ...
```

Grid/CTA/Thread 是**程序启动与工作的组织**；SM 是**实际硬件执行资源**。不要把 SM 放在 CTA 与 Warp 之间说成某种新的线程分组；也不要把“一个 CTA 分到一个 SM”说成“一个 SM 只能跑一个 CTA”。

## 3. 同一个真实数字例子：彻底分清 256、128 和 4

目标：对 **1024 个数据元素**逐元素运算。

**CUDA 版本**（显式线程组织）：

```cpp
// 启动 8 个 CTA，每个 CTA 有 128 个逻辑线程，合计 1024 Threads。
kernel<<<8,128>>>(...);
```

这不自动保证 1024 个 CUDA Thread 同时物理运行；CTA 由可用 SM 调度。每个 CTA 包含 `128/32=4` 个 Warps。至于每线程负责几个元素，取决于 Kernel 内部代码。

**Triton 版本**（按逻辑数据块组织）：

```python
# 示意：1024 个元素，4 个逻辑 Program Instances。
grid = (4,)
kernel[grid](..., BLOCK_SIZE=256, num_warps=4)
```

此时本章单 CTA 模式有：

- **4 个 Program Instances** → **4 个 CTAs**（Grid 工作组数量）；
- **每 Instance 的逻辑数据 Tile = 256 个元素**；
- **每 CTA 有 4 Warps = 128 Threads**；
- 因而一共创建 **4×128=512 个逻辑 CUDA Threads**，共同处理 **1024 个逻辑数据元素**。

没有矛盾，因为**一个 Thread 可以参与处理多个逻辑元素**；也可能用寄存器保存多个值。不能从 “256 个 Tile 元素” 推出 “256 个实际 Threads”；也不能从 “128 个 Threads” 推出它们各恰好固定处理 2 个数——这个映射还受编译器 Layout 和具体指令影响。

**Program ID ≠ SM 编号**。四个 Instances 有不同的 `pid=0,1,2,3`，但 GPU 可以任意合法调度；不能推断 Program 0 一定在 SM 0。

## 4. Triton 和 CUDA 真正差在什么地方？

- CUDA 常规 Kernel：代码**从一个 Thread 的视角**表达行为；程序员通常明确写出 `threadIdx/blockIdx`、线程各自读写位置与合作方案。
- Triton：代码**从一个 Program Instance 及其逻辑 Tile 的视角**表达计算；编译器要把逻辑数据元素和 `tl.sum` / `tl.max` / elementwise 等运算映射到真实 CTA、Warp、Thread、寄存器、共享存储与指令。
- 在本章目标硬件上，Triton **不会创造新的计算硬件**：最终仍是 NVIDIA GPU 的同一套 SM/Warp/Thread。
- `tl.sum(x)` 是对**当前 Instance 的逻辑 Tensor**归约。若有 4 个 Instances，各对自己的 Tile 求和，就产生 4 个局部和；**它不自动完成 Grid 跨 CTA 全局求和**。全局合并需要设计额外执行阶段或跨工作组协调方案。

## 5. 术语陷阱：同样叫 Block，可能完全不是同一件事

1. **CUDA Thread Block** = **CTA**：一组线程，资源和同步范围。
2. **Triton BLOCK_SIZE / Tile size**：通常是一组数据元素的数量，不代表线程数。
3. **矩阵乘法中的 K-block、Q-block、block sparse 的 block**：算法对输入矩阵或序列的逻辑分块；不自动等同于 CUDA CTA，也不等同于 Triton Program。
4. **`Block` 大小和 `Grid` 大小不是 GPU SM 或 CUDA Core 数量**；它们用于描述一次工作分割，而不是实际拥有多少硬件。

## 6. 哪些明确属于将来，不在 A4000 / C02 基础模型中混讲？

CUDA 计算能力 9.0+ 引入 **Thread Block Cluster（CTA Cluster / CGA）**；Triton/Gluon 也有让多个 CTA 协同完成一个 Program 的 **Multi-CTA** 高级模式。这时“不管怎样一个 Program Instance 永远只对应一个 CTA”就不成立。

**但 A4000 = SM86，且当前课程明确采用 `num_ctas=1` 的普通模式**，因此在本章不需要把高级例外反复插进每个基础定义：**一个 Triton Program Instance → 一个 CUDA CTA**。将来正式进入 Cluster 或 Multi-CTA，才新增那一层关系，而不回头改写基础名词。

## 7. 资料来源与来源边界

上述 CUDA 对象/关系直接核对 NVIDIA 官方：

- [CUDA Programming Model：Thread Blocks / Grids / Warp / SM](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [PTX ISA：CTA 即 CUDA Thread Block](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [CUDA Advanced Kernel Programming：SM 的 Warp 调度与 CTA 资源](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)

Triton 对象/关系直接核对官方：

- [Triton Vector Addition：一个 Program 负责 BLOCK_SIZE 个逻辑元素](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
- [Triton Program ID](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html)
- [Triton Multi-CTA 高级机制（当前非先修）](https://triton-lang.org/main/getting-started/tutorials/gluon/multicta.html)

**教学使用判据**：先能分别说清“谁是代码、谁是工作分组、谁是物理执行资源、谁是数据”，再把两套执行模型连接；未到这一步时不出 API 记忆题，也不增加新的名词。
