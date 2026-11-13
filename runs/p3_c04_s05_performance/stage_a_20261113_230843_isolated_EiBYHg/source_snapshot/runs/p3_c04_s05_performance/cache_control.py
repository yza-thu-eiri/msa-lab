"""P3-C04 S05 Stage A 的缓存条件辅助函数。

这里只提供两种明确命名的机制：

1. ``hot``：同一组地址反复提交；
2. ``eviction_attempt``：在目标计算前、同一 stream 上只读遍历一个明显大于
   L2 的独立缓冲区。

第二种机制没有 NCU L2/DRAM 证据时不能称为严格的 Cold L2。Kernel 将每个
Program 的 reduction 写入小型 sink，避免整段只读遍历被编译器删除；eviction
本身必须位于目标 Event/Host Wall 计时之外。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _read_only_eviction_kernel(
    buffer_ptr,
    sink_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    program_id = tl.program_id(axis=0)
    offsets = program_id * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(buffer_ptr + offsets, mask=offsets < numel, other=0.0)
    tl.store(sink_ptr + program_id, tl.sum(values, axis=0))


def detect_l2_bytes(device: torch.device) -> int | None:
    """尽力读取 PyTorch 暴露的 L2 容量；读取不到时要求 CLI 显式提供。"""

    props = torch.cuda.get_device_properties(device)
    for attribute in ("L2_cache_size", "l2_cache_size"):
        value = getattr(props, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


@dataclass
class EvictionState:
    """只读驱逐尝试的预分配状态。"""

    buffer: torch.Tensor
    sink: torch.Tensor
    l2_bytes: int
    multiplier: float
    block: int = 256

    @property
    def buffer_bytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()

    @property
    def label(self) -> str:
        return "eviction_attempt"

    def launch(self) -> None:
        grid = (triton.cdiv(self.buffer.numel(), self.block),)
        _read_only_eviction_kernel[grid](
            self.buffer,
            self.sink,
            self.buffer.numel(),
            BLOCK=self.block,
            num_warps=4,
        )


def allocate_eviction_state(
    device: torch.device,
    *,
    requested_l2_bytes: int,
    multiplier: float,
) -> EvictionState:
    """分配 eviction buffer；不静默猜测无法读取的设备 L2 容量。"""

    if multiplier <= 1.0:
        raise ValueError("eviction multiplier 必须大于 1")
    detected_l2 = detect_l2_bytes(device)
    l2_bytes = requested_l2_bytes if requested_l2_bytes > 0 else detected_l2
    if l2_bytes is None or l2_bytes <= 0:
        raise RuntimeError(
            "当前 PyTorch 未暴露设备 L2 容量；请用 --l2-bytes 显式提供，"
            "不能静默把任意 buffer 标成 Cold L2"
        )

    target_bytes = int(l2_bytes * multiplier)
    element_size = torch.empty((), dtype=torch.float32).element_size()
    numel = (target_bytes + element_size - 1) // element_size
    block = 256
    programs = triton.cdiv(numel, block)

    # 内容不需要特定分布；目标是只读遍历不同地址。初始化发生在正式计时前。
    buffer = torch.ones(numel, dtype=torch.float32, device=device)
    sink = torch.empty(programs, dtype=torch.float32, device=device)
    return EvictionState(
        buffer=buffer,
        sink=sink,
        l2_bytes=int(l2_bytes),
        multiplier=float(multiplier),
        block=block,
    )
