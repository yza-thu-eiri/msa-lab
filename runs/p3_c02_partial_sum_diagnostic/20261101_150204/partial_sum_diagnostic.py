from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def partial_sum_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x_ptr + offsets)
    partial_sum = tl.sum(values, axis=0)
    tl.store(out_ptr, partial_sum)


def main() -> None:
    artifact_dir = Path(__file__).resolve().parent
    x = torch.arange(256, device="cuda", dtype=torch.float32)
    out = torch.empty((1,), device="cuda", dtype=torch.float32)

    compiled = partial_sum_kernel.warmup(
        x,
        out,
        BLOCK=256,
        grid=(1,),
        num_warps=4,
    )
    partial_sum_kernel[(1,)](x, out, BLOCK=256, num_warps=4)
    torch.cuda.synchronize()

    reference = x.sum()
    actual = out[0]
    available_ir = sorted(compiled.asm.keys())
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"triton={triton.__version__}")
    print(f"device={torch.cuda.get_device_name(0)}")
    print(f"capability={torch.cuda.get_device_capability(0)}")
    print("grid=(1,), BLOCK=256, num_warps=4")
    print(f"available_ir={available_ir}")
    print(f"actual={actual.item()}")
    print(f"reference={reference.item()}")
    print(f"exact_equal={torch.equal(actual, reference)}")

    for ir_name in ("ttgir", "ptx"):
        if ir_name not in compiled.asm:
            print(f"missing_ir={ir_name}")
            continue
        ir_path = artifact_dir / f"partial_sum.{ir_name}"
        ir_path.write_text(compiled.asm[ir_name], encoding="utf-8")
        print(f"saved_{ir_name}={ir_path}")

    if actual.item() != 32640.0 or not torch.equal(actual, reference):
        raise AssertionError("partial_sum 结果未与 32640.0 和 PyTorch Reference 对齐")


if __name__ == "__main__":
    main()
