"""P3-C02 S02：由 learner 补全并亲自运行的最小 Tail Mask 实验。"""

import torch
import triton
import triton.language as tl


N = 300
BLOCK = 256
GRID = (2,)
NUM_WARPS = 4


@triton.jit
def add_one_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    """对有效位置计算 y[i] = x[i] + 1；核心索引与访存由 learner 完成。"""

    # LEARNER TODO：按数据所有权顺序完成下面五步。
    #
    # 1. 取得当前一维 Program Instance 的编号。
    # 2. 生成这个 Program Instance 负责的 256 个全局元素下标。
    # 3. 判断其中哪些下标属于长度为 n_elements 的真实 Tensor。
    # 4. 使用上述判断读取 x；显式决定无效位置的 other 值，再计算 + 1。
    # 5. 使用上述判断把结果写入 y。
    #
    # 可用 API 的具体含义：
    # - tl.program_id(axis=0)：当前 Program Instance 在 grid 第 0 维的编号。
    # - tl.arange(0, BLOCK)：生成一个 tile 内的局部位置 0..BLOCK-1。
    # - tl.load(..., mask=..., other=...)：只读取 mask 为真的地址；其余逻辑槽位取 other。
    # - tl.store(..., mask=...)：只向 mask 为真的地址写入。
    #
    # 请用你的实现替换 pass；这里不预填五个核心表达式。

    # 知道自己的instance id
    program_id = tl.program_id(axis=0)
    # 计算BLOCK个位置候选的下标，计算出真实下标
    local_offsets = tl.arange(0, BLOCK)
    offsets = program_id * BLOCK + local_offsets
    # 计算mask，保证合法性
    mask = offsets < n_elements
    # 合法位置进行load，加一，再store
    value = tl.load(
        pointer=x_ptr+offsets,
        mask=mask,
        other=0.0
    )
    output_values = value + 1
    tl.store(
        pointer=y_ptr+offsets,
        value=output_values,
        mask=mask
    )
    pass


def main() -> None:
    torch.set_printoptions(threshold=N + 1, linewidth=120)

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")
    print(f"N={N}, BLOCK={BLOCK}, grid={GRID}, num_warps={NUM_WARPS}")
    print("program_0_offsets=0..255, valid_count=256")
    print("program_1_offsets=256..511, valid_offsets=256..299, invalid_count=212")

    # x 和 y 都是调用方创建、持有的长度 300 Tensor；Kernel 只借用它们的设备地址。
    x = torch.arange(N, device="cuda", dtype=torch.float32)
    y = torch.full((N,), float("nan"), device="cuda", dtype=torch.float32)
    reference = x + 1.0

    print(f"input_shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}")
    print(f"input_x={x}")

    add_one_kernel[GRID](
        x,
        y,
        N,
        BLOCK=BLOCK,
        num_warps=NUM_WARPS,
    )
    torch.cuda.synchronize()

    # 先打印完整原始结果，再给派生的比较结果；失败时也不会只剩一个 PASS/FAIL。
    print(f"kernel_y={y}")
    print(f"torch_reference={reference}")
    print(f"elementwise_equal={y == reference}")
    print(f"mismatch_indices={torch.nonzero(y != reference, as_tuple=False).flatten()}")
    print(f"exact_equal={torch.equal(y, reference)}")
    print(f"max_abs_error={torch.max(torch.abs(y - reference))}")

    torch.testing.assert_close(y, reference, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    main()
