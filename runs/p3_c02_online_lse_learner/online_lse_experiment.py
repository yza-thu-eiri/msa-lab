"""P3-C02 S04-A：由 learner 实现并亲自运行的分段 Online Softmax / LSE 实验。"""

import torch
import triton
import triton.language as tl


N_ROWS = 32
N_COLS = 70
BLOCK_M = 16
BLOCK_N = 32
NUM_WARPS = 4
RTOL = 1.0e-5
ATOL = 1.0e-5


@triton.jit
def online_lse_kernel(
    x_ptr,
    lse_ptr,
    n_rows,
    n_cols,
    stride_x_row,
    stride_x_col,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """按行计算分段 Online Softmax 的 log-sum-exp。

    输入合同：
    - x_ptr：二维 FP32 Tensor `X[n_rows, n_cols]` 的设备基础指针。
    - n_rows / n_cols：X 中真实有效的行数与列数。
    - stride_x_row / stride_x_col：X 沿行轴、列轴移动一个元素时的 stride。
    - BLOCK_M：一个 Program Instance 拥有的候选行数，编译期已知。
    - BLOCK_N：每轮拥有的候选列数，编译期已知。

    输出合同：
    - grid 第 0 维的每个 Program Instance 拥有连续 BLOCK_M 个候选行。
    - 对每个有效行 r，最终必须写出：
      lse_ptr[r] = log(sum(exp(X[r, c])))，其中 c 只遍历真实列 0..n_cols-1。
    - LSE 与所有在线状态使用 FP32；无效行不得写出，无效列不得读取或影响结果。
    - 本函数只输出 LSE，不输出 Softmax 矩阵，也不实现 Attention 的 acc 状态。

    核心二维寻址、Mask、m/l 在线更新、跨 Tile 重标定和写回由 learner 实现。
    """
    program_id = tl.program_id(axis=0)

    q_row_offsets = BLOCK_M * program_id + tl.arange(0, BLOCK_M)
    q_col_offsets = tl.arange(0, BLOCK_N)
    q_offsets = BLOCK_N * q_row_offsets[:, None] + q_col_offsets[None, :]

    q_value = tl.load(pointer=x_ptr+q_offsets)




    pass


def make_input() -> torch.Tensor:
    """构造可读、确定且能覆盖跨 Tile 最大值变化与极端 logits 的输入。"""

    row = torch.arange(N_ROWS, dtype=torch.float32)[:, None]
    col = torch.arange(N_COLS, dtype=torch.float32)[None, :]
    x_cpu = torch.remainder(row * 17.0 + col * 7.0, 31.0) / 4.0 - 3.75

    row_id = row[:, 0]
    x_cpu[:, 4] = 5.0 + row_id * 0.01
    x_cpu[:, 36] = 10.0 + row_id * 0.01
    x_cpu[:, 68] = 15.0 + row_id * 0.01

    # 三行的大正数分别落在第一、第二和尾部 Tile；另一行全部是较大的负数。
    x_cpu[0, 4] = 80.0
    x_cpu[1, 36] = 80.0
    x_cpu[2, 68] = 80.0
    x_cpu[3, :] = -80.0 - col[0] * 0.01

    return x_cpu.to(device="cuda")


def main() -> None:
    torch.set_printoptions(
        threshold=N_ROWS * N_COLS + 1,
        linewidth=160,
        precision=8,
    )

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")

    x = make_input()
    lse = torch.full(
        (N_ROWS,),
        float("nan"),
        device="cuda",
        dtype=torch.float32,
    )
    reference = torch.logsumexp(x, dim=1)

    grid = (int(triton.cdiv(N_ROWS, BLOCK_M)),)
    n_col_tiles = int(triton.cdiv(N_COLS, BLOCK_N))

    print(
        f"shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, "
        f"stride={x.stride()}"
    )
    print(
        f"BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}, grid={grid}, "
        f"num_warps={NUM_WARPS}, n_col_tiles={n_col_tiles}"
    )
    print("tile_anchor_columns=(4, 36, 68)")
    print(f"input_x={x}")

    online_lse_kernel[grid](
        x,
        lse,
        N_ROWS,
        N_COLS,
        x.stride(0),
        x.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    torch.cuda.synchronize()

    abs_error = torch.abs(lse - reference)
    elementwise_close = torch.isclose(lse, reference, rtol=RTOL, atol=ATOL)

    print(f"kernel_lse={lse}")
    print(f"torch_reference={reference}")
    print(f"abs_error={abs_error}")
    print(f"elementwise_close={elementwise_close}")
    print(
        "mismatch_rows="
        f"{torch.nonzero(~elementwise_close, as_tuple=False).flatten()}"
    )
    print(f"max_abs_error={torch.max(abs_error)}")
    print(f"rtol={RTOL}, atol={ATOL}")

    torch.testing.assert_close(lse, reference, rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    main()
