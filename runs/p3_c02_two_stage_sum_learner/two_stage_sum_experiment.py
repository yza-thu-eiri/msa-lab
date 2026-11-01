"""P3-C02 S03：由 learner 分阶段完成并亲自运行的两阶段求和实验。"""

import torch
import triton
import triton.language as tl


BLOCK = 256
NUM_WARPS = 4


@triton.jit
def partial_reduce_kernel(x_ptr, partial_ptr, n_elements, BLOCK: tl.constexpr):
    """计算两阶段求和的第一阶段中间结果。

    输入：
    - x_ptr：长度为 n_elements 的一维 FP32 输入 Tensor 的设备指针。
    - partial_ptr：一维 FP32 中间结果 Tensor 的设备指针。
    - n_elements：输入 Tensor 中真实有效的元素数量。
    - BLOCK：一个 Program Instance 负责的逻辑输入块大小，编译期已知。

    输出合同：
    - 每个 Program Instance 产生一个 FP32 标量结果。
    - 第 pid 个结果写入 partial_ptr[pid]。
    - partial_ptr[pid] 必须等于该 Program 所负责输入区间内所有有效元素之和。
    - 输入末尾不足 BLOCK 的位置不得读取到真实 Tensor 边界之外，也不得影响和。

    本函数只产生各块的中间和，不负责把多个中间和继续合并成最终结果；
    不使用 atomic，也不允许不同 Program Instance 写同一个输出位置。
    """

    program_id = tl.program_id(axis=0)
    local_offsets = tl.arange(0, BLOCK)
    offsets = program_id * BLOCK + local_offsets

    mask = offsets < n_elements
    values = tl.load(
        pointer=x_ptr+offsets,
        mask=mask,
        other=0.0
    )
    local_sum = tl.sum(values, axis=0)

    tl.store(
        pointer=partial_ptr+program_id,
        value=local_sum
    )


@triton.jit
def final_reduce_kernel(partial_ptr, result_ptr, num_partials, BLOCK: tl.constexpr):
    """计算两阶段求和的第二阶段最终结果。

    输入：
    - partial_ptr：长度为 num_partials 的一维 FP32 中间结果 Tensor 的设备指针。
    - result_ptr：长度为 1 的一维 FP32 最终结果 Tensor 的设备指针。
    - num_partials：partial_ptr 中真实有效的中间结果数量。
    - BLOCK：这个 Program Instance 可处理的逻辑位置数量，编译期已知。

    输出合同：
    - 本 Kernel 只启动一个 Program Instance。
    - 它将 partial_ptr 中所有有效中间结果相加。
    - 最终的一个 FP32 标量写入 result_ptr[0]。
    - 超出 num_partials 的逻辑位置不得读取真实 Tensor 边界之外，也不得影响总和。
    """

    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_partials
    values = tl.load(
        pointer=partial_ptr+offsets,
        mask=mask,
        other=0.0
    )
    final_sum = tl.sum(values, axis=0)
    tl.store(
        pointer=result_ptr,
        value=final_sum
    )


def main() -> None:
    test_sizes = (1, 256, 257, 300, 512, 513)
    torch.set_printoptions(
        threshold=max(test_sizes) + 1,
        linewidth=120,
    )

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")
    for n_elements in test_sizes:

        print(f"N={n_elements}, BLOCK={BLOCK}, num_warps={NUM_WARPS}")

        x = torch.arange(n_elements, device="cuda", dtype=torch.float32)
        print(f"input_shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}")
        print(f"input_x={x}")

        # Stage 1 的 Host 设计与实现由 learner 从这里开始。
        # Triton 的 cdiv 缺少完整静态类型信息；显式转成 Host 侧 Python int。
        num_partials = int(triton.cdiv(n_elements, BLOCK))

        partial = torch.full(
            size=(num_partials,),
            fill_value=float("nan"),
            dtype=torch.float32,
            device="cuda"
        )

        grid_stage1 = (num_partials,)

        partial_reduce_kernel[grid_stage1](
            x_ptr=x,
            partial_ptr=partial,
            n_elements=n_elements,
            BLOCK=BLOCK,
            # num_warps 是 Triton Launcher 消费的配置，不是 Kernel 函数形参。
            num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
        )
        torch.cuda.synchronize()
        print(f"partial={partial}")


        result = torch.full(
            size=(1,),
            fill_value=float("nan"),
            dtype=torch.float32,
            device="cuda"
        )

        grid_stage2 = (1,)
        final_reduce_kernel[grid_stage2](
            partial_ptr=partial,
            result_ptr=result,
            num_partials=num_partials,
            BLOCK=BLOCK,
            num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
        )
        torch.cuda.synchronize()
        print(f"result={result}")

        reference = torch.sum(x)
        matches = torch.allclose(result[0], reference)
        print(f"reference={reference}")
        print(f"matches={matches}")


if __name__ == "__main__":
    main()
