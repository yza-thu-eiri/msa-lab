"""P3-C01：比较一个 warp 连续读取与 stride32 读取的最小 CUDA 实验。"""

from __future__ import annotations

import argparse
import ctypes
import statistics

import numpy as np
from cuda.bindings import driver, nvrtc


CUDA_SOURCE = rb"""
extern "C" __global__ void load_contiguous(
    const float* x, float* y, unsigned long long count) {
    unsigned long long tid =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        y[tid] = x[tid];
    }
}

extern "C" __global__ void load_stride32(
    const float* x, float* y, unsigned long long count) {
    unsigned long long tid =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        unsigned long long tile = tid >> 10;       // 1024 float values per tile
        unsigned int within = (unsigned int)(tid & 1023ULL);
        unsigned int row = within >> 5;
        unsigned int col = within & 31U;
        unsigned long long src = (tile << 10) + (unsigned long long)col * 32ULL + row;
        y[tid] = x[src];
    }
}
"""


def _check(call, label: str):
    """检查 CUDA Python 的 `(result, values...)` 返回合同。"""
    result, *values = call
    if int(result) != 0:
        raise RuntimeError(f"{label} 失败：{result}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _compile_ptx() -> bytes:
    program = _check(
        nvrtc.nvrtcCreateProgram(CUDA_SOURCE, b"coalescing_probe.cu", 0, [], []),
        "nvrtcCreateProgram",
    )
    options = [b"--gpu-architecture=compute_86", b"--std=c++14"]
    result = nvrtc.nvrtcCompileProgram(program, len(options), options)[0]
    if int(result) != 0:
        log_size = _check(nvrtc.nvrtcGetProgramLogSize(program), "nvrtcGetProgramLogSize")
        log = bytearray(log_size)
        _check(nvrtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
        raise RuntimeError(log.rstrip(b"\0").decode("utf-8", errors="replace"))
    ptx_size = _check(nvrtc.nvrtcGetPTXSize(program), "nvrtcGetPTXSize")
    ptx = bytearray(ptx_size)
    _check(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
    _check(nvrtc.nvrtcDestroyProgram(program), "nvrtcDestroyProgram")
    return bytes(ptx)


def _kernel_args(d_x, d_y, count: int):
    values = [ctypes.c_uint64(int(d_x)), ctypes.c_uint64(int(d_y)), ctypes.c_uint64(count)]
    pointers = [ctypes.cast(ctypes.pointer(value), ctypes.c_void_p) for value in values]
    return values, (ctypes.c_void_p * len(pointers))(*pointers)


def _launch(function, grid: int, block: int, args) -> None:
    _check(
        driver.cuLaunchKernel(function, grid, 1, 1, block, 1, 1, 0, 0, args, 0),
        "cuLaunchKernel",
    )


def _reference(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "contiguous":
        return x
    return x.reshape(-1, 32, 32).transpose(0, 2, 1).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("contiguous", "stride32", "both"), default="both")
    parser.add_argument("--tiles", type=int, default=32768)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()

    if args.tiles <= 0 or args.block <= 0 or args.samples <= 0 or args.warmup < 0:
        raise ValueError("tiles、block、samples 必须为正数，warmup 不能为负数")

    count = args.tiles * 32 * 32
    if count % args.block:
        raise ValueError("当前实验要求元素总数能被 block 整除")
    nbytes = count * np.dtype(np.float32).itemsize
    grid = count // args.block
    modes = ("contiguous", "stride32") if args.mode == "both" else (args.mode,)

    _check(driver.cuInit(0), "cuInit")
    device = _check(driver.cuDeviceGet(0), "cuDeviceGet")
    context = _check(driver.cuCtxCreate(0, device), "cuCtxCreate")
    module = None
    d_x = d_y = None
    start = end = None

    try:
        module = _check(driver.cuModuleLoadData(_compile_ptx()), "cuModuleLoadData")
        functions = {
            "contiguous": _check(
                driver.cuModuleGetFunction(module, b"load_contiguous"), "cuModuleGetFunction"
            ),
            "stride32": _check(
                driver.cuModuleGetFunction(module, b"load_stride32"), "cuModuleGetFunction"
            ),
        }
        d_x = _check(driver.cuMemAlloc(nbytes), "cuMemAlloc(x)")
        d_y = _check(driver.cuMemAlloc(nbytes), "cuMemAlloc(y)")

        # arange 在 float32 精确整数范围外会重复；正确性只依赖同一地址映射，不依赖值唯一。
        x = np.arange(count, dtype=np.float32)
        y = np.empty_like(x)
        _check(driver.cuMemcpyHtoD(d_x, x.ctypes.data, nbytes), "cuMemcpyHtoD")
        values, kernel_args = _kernel_args(d_x, d_y, count)
        # 保留 ctypes 标量，确保 kernel_args 指向的实参在所有 launch 完成前一直存活。

        start = _check(driver.cuEventCreate(0), "cuEventCreate(start)")
        end = _check(driver.cuEventCreate(0), "cuEventCreate(end)")

        print(
            f"config device=0 dtype=float32 tiles={args.tiles} count={count} "
            f"bytes_per_array={nbytes} grid={grid} block={args.block}"
        )
        for mode in modes:
            function = functions[mode]
            _launch(function, grid, args.block, kernel_args)
            _check(driver.cuCtxSynchronize(), "cuCtxSynchronize(correctness)")
            _check(driver.cuMemcpyDtoH(y.ctypes.data, d_y, nbytes), "cuMemcpyDtoH")
            expected = _reference(x, mode)
            if not np.array_equal(y, expected):
                mismatch = int(np.flatnonzero(y != expected)[0])
                raise AssertionError(
                    f"{mode} correctness 失败：index={mismatch}, got={y[mismatch]}, "
                    f"expected={expected[mismatch]}"
                )

            for _ in range(args.warmup):
                _launch(function, grid, args.block, kernel_args)
            _check(driver.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")

            milliseconds: list[float] = []
            for _ in range(args.samples):
                _check(driver.cuEventRecord(start, 0), "cuEventRecord(start)")
                _launch(function, grid, args.block, kernel_args)
                _check(driver.cuEventRecord(end, 0), "cuEventRecord(end)")
                _check(driver.cuEventSynchronize(end), "cuEventSynchronize")
                milliseconds.append(float(_check(driver.cuEventElapsedTime(start, end), "cuEventElapsedTime")))

            print(f"correctness {mode}=PASS")
            print(f"samples_ms {mode}=" + ",".join(f"{value:.6f}" for value in milliseconds))
            print(
                f"summary_ms {mode} median={statistics.median(milliseconds):.6f} "
                f"min={min(milliseconds):.6f} max={max(milliseconds):.6f}"
            )
    finally:
        if start is not None:
            _check(driver.cuEventDestroy(start), "cuEventDestroy(start)")
        if end is not None:
            _check(driver.cuEventDestroy(end), "cuEventDestroy(end)")
        if d_x is not None:
            _check(driver.cuMemFree(d_x), "cuMemFree(x)")
        if d_y is not None:
            _check(driver.cuMemFree(d_y), "cuMemFree(y)")
        if module is not None:
            _check(driver.cuModuleUnload(module), "cuModuleUnload")
        _check(driver.cuCtxDestroy(context), "cuCtxDestroy")


if __name__ == "__main__":
    main()
