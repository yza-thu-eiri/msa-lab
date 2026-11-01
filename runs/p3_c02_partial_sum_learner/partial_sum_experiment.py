"""P3-C02：由 learner 亲自运行的最小 Triton partial_sum 实验。"""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl


BLOCK = 256
GRID = (1,)
NUM_WARPS = 4


@triton.jit
def partial_sum_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    """一个程序实例读取 256 个 FP32 数，并写回一个局部和。"""
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x_ptr + offsets)
    partial_sum = tl.sum(values, axis=0)
    tl.store(out_ptr, partial_sum)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="保存本次原始 TTGIR/PTX 的新目录",
    )
    return parser.parse_args()


def save_ir_without_overwrite(output_dir: Path, name: str, text: str) -> Path:
    """以排他模式保存原始编译产物，防止覆盖旧实验。"""
    output_path = output_dir / f"partial_sum.{name}"
    with output_path.open("x", encoding="utf-8") as file:
        file.write(text)
    return output_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")
    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")
    print(f"grid={GRID}, BLOCK={BLOCK}, num_warps={NUM_WARPS}")

    # 数据创建：x 有 256 个 FP32 元素；out 只有一个槽位，用来接收局部和。
    x = torch.arange(256, device="cuda", dtype=torch.float32)
    out = torch.empty((1,), device="cuda", dtype=torch.float32)
    print(f"x_shape={tuple(x.shape)}, x_dtype={x.dtype}, x_device={x.device}")
    print(f"x={x}")

    # warmup 会编译这个固定配置，并返回可访问编译产物的对象。
    compiled = partial_sum_kernel.warmup(
        x,
        out,
        BLOCK=BLOCK,
        grid=GRID,
        num_warps=NUM_WARPS,
    )

    # 一维 grid 只有一个程序实例；它拥有 offsets=[0, ..., 255] 这块逻辑数据。
    partial_sum_kernel[GRID](x, out, BLOCK=BLOCK, num_warps=NUM_WARPS)
    torch.cuda.synchronize()

    reference = torch.sum(x)
    print(f"kernel_out={out}")
    print(f"torch_reference={reference}")
    print(f"exact_equal={torch.equal(out[0], reference)}")

    available_ir = sorted(compiled.asm.keys())
    print(f"available_ir={available_ir}")
    for name in ("ttgir", "ptx"):
        if name not in compiled.asm:
            print(f"missing_ir={name}")
            continue
        output_path = save_ir_without_overwrite(
            args.output_dir,
            name,
            compiled.asm[name],
        )
        print(f"saved_{name}={output_path.resolve()}")


if __name__ == "__main__":
    main()
