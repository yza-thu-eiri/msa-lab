"""P3-C04 S05 Stage A Benchmark Host。

本文件只编排既有 learner-owned C03/C04 Kernel 与 PyTorch SDPA。它不复制或
改写任何核心 Kernel。正式运行必须先执行 N1024 preflight，再执行 N4096
Stage A；两者都由 learner 在 GPU 终端亲自运行并审查 raw evidence。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn.functional as F
import triton
import cuda.bindings.runtime as cudart
from torch.nn.attention import SDPBackend, sdpa_kernel


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = REPO_ROOT / "runs/p3_c03_index_blockmax_learner"
SELECTION_DIR = REPO_ROOT / "runs/p3_c03_selection_learner"
MAIN_DIR = REPO_ROOT / "runs/p3_c04_sparse_main_learner"
THIS_DIR = Path(__file__).resolve().parent
for source_dir in (INDEX_DIR, SELECTION_DIR, MAIN_DIR, THIS_DIR):
    sys.path.insert(0, str(source_dir))

from cache_control import EvictionState, allocate_eviction_state  # noqa: E402
from index_blockmax_experiment import (  # noqa: E402
    DEFAULT_ATOL as INDEX_ATOL,
    DEFAULT_RTOL as INDEX_RTOL,
    index_blockmax_kernel,
)
from selection_experiment import selection_kernel  # noqa: E402
from sparse_main_experiment import (  # noqa: E402
    BLOCK_D,
    BLOCK_M,
    BLOCK_N,
    NUM_WARPS,
    sparse_main_forward_kernel,
)
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa  # noqa: E402
from msa_lab.reference.index_blockmax import causal_index_blockmax  # noqa: E402
from msa_lab.reference.masked_dense import masked_dense_gqa  # noqa: E402
from msa_lab.reference.selection import select_topk_blocks  # noqa: E402


@dataclass(frozen=True)
class StageACase:
    name: str
    sequence_length: int
    batch_size: int = 1
    num_query_heads: int = 32
    num_kv_heads: int = 4
    head_dim: int = 64
    index_dim: int = 32
    block_size: int = 16
    k_sel: int = 8
    block_k: int = 64
    block_m: int = 16
    seed: int = 20261113

    @property
    def num_blocks(self) -> int:
        return triton.cdiv(self.sequence_length, self.block_size)

    @property
    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def index_block_d(self) -> int:
        return max(16, triton.next_power_of_2(self.index_dim))

    def validate(self) -> None:
        if self.batch_size != 1:
            raise ValueError("Stage A 固定 B=1")
        if self.num_query_heads % self.num_kv_heads != 0:
            raise ValueError("Hq 必须能被 Hkv 整除")
        if self.group_size > BLOCK_M:
            raise ValueError("当前 C04 Kernel 要求 G <= BLOCK_M")
        if self.head_dim != BLOCK_D:
            raise ValueError("Stage A 固定 D=BLOCK_D=64")
        if self.block_size != BLOCK_N:
            raise ValueError("数学 block_size 必须等于 C04 BLOCK_N=16")
        if self.block_k % self.block_size != 0:
            raise ValueError("Index BLOCK_K 必须是数学 block_size 的整数倍")
        if not 1 <= self.k_sel <= self.num_blocks:
            raise ValueError("Ksel 必须满足 1 <= Ksel <= Nb")


CASES = {
    "n1024_preflight": StageACase("n1024_preflight", 1024),
    "n4096_stage_a": StageACase("n4096_stage_a", 4096),
}


@dataclass
class DeviceState:
    case: StageACase
    slot: int
    q_main: torch.Tensor
    k_main: torch.Tensor
    v_main: torch.Tensor
    q_idx: torch.Tensor
    k_idx: torch.Tensor
    midx: torch.Tensor
    block_ids: torch.Tensor
    valid_count: torch.Tensor
    output: torch.Tensor
    lse: torch.Tensor
    dense_output: torch.Tensor | None = None

    @property
    def q_bhnd(self) -> torch.Tensor:
        return self.q_main.permute(0, 2, 1, 3)

    @property
    def k_bhnd(self) -> torch.Tensor:
        return self.k_main.permute(0, 2, 1, 3)

    @property
    def v_bhnd(self) -> torch.Tensor:
        return self.v_main.permute(0, 2, 1, 3)

    def tensor_bytes(self) -> int:
        tensors = (
            self.q_main,
            self.k_main,
            self.v_main,
            self.q_idx,
            self.k_idx,
            self.midx,
            self.block_ids,
            self.valid_count,
            self.output,
            self.lse,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class GraphRunner:
    name: str
    graph: torch.cuda.CUDAGraph
    logical_calls: int
    output_addresses: list[int]
    replay_output: torch.Tensor | None
    output_reuse: str
    node_count: int

    def replay(self) -> None:
        self.graph.replay()


@dataclass(frozen=True)
class MeasureUnit:
    object_name: str
    mode: str
    cache: str
    window: str
    logical_calls: int
    fn: Callable[[], None]
    prepare: Callable[[int], None] | None
    input_addresses: Callable[[], dict[str, int]]
    graph_output_reuse: str | None = None


@dataclass(frozen=True)
class RawSample:
    case: str
    object: str
    mode: str
    cache: str
    window: str
    timer: str
    logical_calls: int
    includes_copy: bool
    eviction_bytes: int
    pool_bytes: int
    round: int
    sample: int
    sample_order: int
    gpu_event_us: float | None
    host_wall_us: float | None
    exit: int
    input_addresses: dict[str, int]
    backend: str
    gpu_state: dict[str, str]


def git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()


def make_cpu_random(shape: Iterable[int], *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float32).mul_(0.5)


def make_state(case: StageACase, *, slot: int, device: torch.device) -> DeviceState:
    seed = case.seed + slot * 10_000
    b, n, hq, hkv, d, didx = (
        case.batch_size,
        case.sequence_length,
        case.num_query_heads,
        case.num_kv_heads,
        case.head_dim,
        case.index_dim,
    )
    q_main = make_cpu_random((b, n, hq, d), seed=seed + 1).to(device, torch.float16)
    k_main = make_cpu_random((b, n, hkv, d), seed=seed + 2).to(device, torch.float16)
    v_main = make_cpu_random((b, n, hkv, d), seed=seed + 3).to(device, torch.float16)
    q_idx = make_cpu_random((b, n, hkv, didx), seed=seed + 4).to(device, torch.float16)
    k_idx = make_cpu_random((b, n, 1, didx), seed=seed + 5).to(device, torch.float16)
    midx = torch.empty((b, n, hkv, case.num_blocks), device=device, dtype=torch.float32)
    block_ids = torch.empty((b, n, hkv, case.k_sel), device=device, dtype=torch.int64)
    valid_count = torch.empty((b, n, hkv), device=device, dtype=torch.int64)
    output = torch.empty_like(q_main)
    lse = torch.empty((b, n, hq), device=device, dtype=torch.float32)
    return DeviceState(
        case=case,
        slot=slot,
        q_main=q_main.contiguous(),
        k_main=k_main.contiguous(),
        v_main=v_main.contiguous(),
        q_idx=q_idx.contiguous(),
        k_idx=k_idx.contiguous(),
        midx=midx,
        block_ids=block_ids,
        valid_count=valid_count,
        output=output,
        lse=lse,
    )


def launch_index(state: DeviceState) -> None:
    case = state.case
    grid = (
        triton.cdiv(case.sequence_length, case.block_m),
        triton.cdiv(case.sequence_length, case.block_k),
        case.batch_size * case.num_kv_heads,
    )
    index_blockmax_kernel[grid](
        state.q_idx,
        state.k_idx,
        state.midx,
        case.sequence_length,
        case.num_kv_heads,
        case.index_dim,
        case.block_size,
        1.0 / math.sqrt(case.index_dim),
        *state.q_idx.stride(),
        *state.k_idx.stride(),
        *state.midx.stride(),
        BLOCK_M=case.block_m,
        BLOCK_D=case.index_block_d,
        BLOCK_K=case.block_k,
        num_warps=4,
    )


def launch_selection(state: DeviceState) -> None:
    case = state.case
    grid = (
        triton.cdiv(case.sequence_length, case.block_m),
        case.batch_size * case.num_kv_heads,
    )
    selection_kernel[grid](
        state.midx,
        state.block_ids,
        state.valid_count,
        case.sequence_length,
        case.num_kv_heads,
        case.num_blocks,
        case.block_size,
        case.k_sel,
        *state.midx.stride(),
        *state.block_ids.stride(),
        *state.valid_count.stride(),
        BLOCK_M=case.block_m,
        BLOCK_NB=triton.next_power_of_2(case.num_blocks),
        BLOCK_SEL=triton.next_power_of_2(case.k_sel),
        num_warps=4,
    )


def launch_main(state: DeviceState) -> None:
    case = state.case
    grid = (case.batch_size * case.sequence_length * case.num_kv_heads,)
    sparse_main_forward_kernel[grid](
        state.q_main,
        state.k_main,
        state.v_main,
        state.block_ids,
        state.valid_count,
        state.output,
        state.lse,
        case.batch_size,
        case.sequence_length,
        case.num_query_heads,
        case.num_kv_heads,
        case.head_dim,
        case.k_sel,
        case.block_size,
        1.0 / math.sqrt(case.head_dim),
        *state.q_main.stride(),
        *state.k_main.stride(),
        *state.v_main.stride(),
        *state.block_ids.stride(),
        *state.valid_count.stride(),
        *state.output.stride(),
        *state.lse.stride(),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=NUM_WARPS,
    )


def launch_dense(state: DeviceState) -> None:
    # 外层 run() 已用 sdpa_kernel 只开启 FLASH_ATTENTION；这里不把 context
    # manager 的 Python 开销混入每次 Host Wall。
    state.dense_output = F.scaled_dot_product_attention(
        state.q_bhnd,
        state.k_bhnd,
        state.v_bhnd,
        dropout_p=0.0,
        is_causal=True,
        enable_gqa=True,
    )


def launch_joint(state: DeviceState) -> None:
    launch_index(state)
    launch_selection(state)
    launch_main(state)


def object_launcher(name: str, state: DeviceState) -> Callable[[], None]:
    mapping = {
        "index": lambda: launch_index(state),
        "selection": lambda: launch_selection(state),
        "main": lambda: launch_main(state),
        "dense": lambda: launch_dense(state),
        "joint": lambda: launch_joint(state),
    }
    return mapping[name]


def object_addresses(name: str, state: DeviceState) -> dict[str, int]:
    common = {"slot": state.slot}
    if name == "index":
        return common | {"q_idx": state.q_idx.data_ptr(), "k_idx": state.k_idx.data_ptr()}
    if name == "selection":
        return common | {"midx": state.midx.data_ptr()}
    if name == "main":
        return common | {
            "q_main": state.q_main.data_ptr(),
            "k_main": state.k_main.data_ptr(),
            "v_main": state.v_main.data_ptr(),
            "block_ids": state.block_ids.data_ptr(),
        }
    if name == "dense":
        return common | {
            "q_main": state.q_main.data_ptr(),
            "k_main": state.k_main.data_ptr(),
            "v_main": state.v_main.data_ptr(),
        }
    return common | {
        "q_idx": state.q_idx.data_ptr(),
        "k_idx": state.k_idx.data_ptr(),
        "q_main": state.q_main.data_ptr(),
        "k_main": state.k_main.data_ptr(),
        "v_main": state.v_main.data_ptr(),
    }


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def rotating_pool_bytes(name: str, states: list[DeviceState]) -> int:
    """只统计当前对象每次调用真正读取的轮换输入，不把闲置输出算进工作集。"""

    total = 0
    for state in states:
        inputs = [state.q_main, state.k_main, state.v_main]
        if name == "main":
            inputs.extend([state.block_ids, state.valid_count])
        total += sum(tensor_nbytes(tensor) for tensor in inputs)
    return total


def assert_no_nan(name: str, tensor: torch.Tensor) -> None:
    if bool(torch.isnan(tensor).any().item()):
        raise AssertionError(f"{name} 出现 NaN 或未被完整写回")


def effective_support_statistics(state: DeviceState) -> dict[str, object]:
    """按 canonical metadata 精确统计 causal/tail 截断后的 token support。"""

    case = state.case
    block_ids = state.block_ids
    slot_ids = torch.arange(case.k_sel, device=block_ids.device)
    slot_valid = slot_ids < state.valid_count[..., None]
    block_start = block_ids.clamp_min(0) * case.block_size
    block_end = torch.minimum(
        block_start + case.block_size,
        torch.full_like(block_start, case.sequence_length),
    )
    query_end = (
        torch.arange(case.sequence_length, device=block_ids.device)[None, :, None, None]
        + 1
    )
    visible_end = torch.minimum(block_end, query_end)
    tokens_per_slot = (visible_end - block_start).clamp_min(0)
    tokens_per_slot = torch.where(slot_valid, tokens_per_slot, 0)
    effective_tokens = tokens_per_slot.sum(dim=-1)
    denominator = query_end[..., 0].expand_as(effective_tokens)
    density = effective_tokens.float() / denominator.float()
    return {
        "effective_support_tokens_sum": int(effective_tokens.sum().item()),
        "causal_denominator_tokens_sum": int(denominator.sum().item()),
        "effective_support_density": float(
            effective_tokens.sum().float().div(denominator.sum()).item()
        ),
        "per_row_density_mean": float(density.mean().item()),
        "min_effective_tokens": int(effective_tokens.min().item()),
        "max_effective_tokens": int(effective_tokens.max().item()),
    }


def validate_main_spot(state: DeviceState) -> dict[str, object]:
    """N4096 只抽查少量真实 row，避免透明 Reference 的 Python 循环主导预检。"""

    case = state.case
    query_ids = (0, case.sequence_length // 2, case.sequence_length - 1)
    head_ids = (0, case.group_size, case.num_query_heads - 1)
    checked = []
    for query_id in query_ids:
        for head_id in head_ids:
            hkv_id = head_id // case.group_size
            count = int(state.valid_count[0, query_id, hkv_id].item())
            blocks = state.block_ids[0, query_id, hkv_id, :count]
            offsets = torch.arange(case.block_size, device=blocks.device)
            tokens = (blocks[:, None] * case.block_size + offsets[None, :]).reshape(-1)
            tokens = tokens[(tokens < case.sequence_length) & (tokens <= query_id)]
            q_row = state.q_main[0, query_id, head_id].float()
            k_rows = state.k_main[0, tokens, hkv_id].float()
            v_rows = state.v_main[0, tokens, hkv_id].float()
            scores = (k_rows @ q_row) / math.sqrt(case.head_dim)
            expected_lse = torch.logsumexp(scores, dim=0)
            expected_output = torch.softmax(scores, dim=0) @ v_rows
            torch.testing.assert_close(
                state.output[0, query_id, head_id].float(),
                expected_output,
                rtol=0.02,
                atol=0.02,
            )
            torch.testing.assert_close(
                state.lse[0, query_id, head_id],
                expected_lse,
                rtol=0.02,
                atol=0.02,
            )
            checked.append(
                {
                    "query": query_id,
                    "head": head_id,
                    "hkv": hkv_id,
                    "valid_count": count,
                    "effective_tokens": int(tokens.numel()),
                }
            )
    return {
        "mode": "independent_selected_row_spot",
        "rows": checked,
        "rtol": 0.02,
        "atol": 0.02,
    }


def validate_route_and_main(state: DeviceState) -> dict[str, object]:
    launch_joint(state)
    torch.cuda.synchronize()
    ref_midx = causal_index_blockmax(
        state.q_idx, state.k_idx, block_size=state.case.block_size
    ).float()
    torch.testing.assert_close(state.midx, ref_midx, rtol=INDEX_RTOL, atol=INDEX_ATOL)
    assert_no_nan("Midx", state.midx)
    expected_ids, expected_count = select_topk_blocks(
        state.midx, block_size=state.case.block_size, k=state.case.k_sel
    )
    if not torch.equal(state.block_ids, expected_ids):
        raise AssertionError("Selection 与 frozen Reference 不一致")
    if not torch.equal(state.valid_count, expected_count):
        raise AssertionError("valid_count 与 frozen Reference 不一致")

    if state.case.name == "n1024_preflight":
        sparse_ref = gathered_sparse_gqa(
            state.q_main,
            state.k_main,
            state.v_main,
            state.block_ids,
            block_size=state.case.block_size,
        )
        torch.testing.assert_close(state.output, sparse_ref.output, rtol=0.02, atol=0.02)
        torch.testing.assert_close(state.lse, sparse_ref.lse.float(), rtol=0.02, atol=0.02)
        main_check: dict[str, object] = {
            "mode": "full_frozen_gathered_sparse_reference",
            "rtol": 0.02,
            "atol": 0.02,
        }
    else:
        main_check = validate_main_spot(state)
    assert_no_nan("Sparse Main O", state.output)
    assert_no_nan("Sparse Main LSE", state.lse)
    return {
        "route_main_passed": True,
        "selection_mismatch_rows": 0,
        "midx_nan_count": 0,
        "main_output_nan_count": 0,
        "main_lse_nan_count": 0,
        "main_check": main_check,
    } | effective_support_statistics(state)


def full_support_metadata(case: StageACase, device: torch.device) -> torch.Tensor:
    ids = torch.full(
        (case.batch_size, case.sequence_length, case.num_kv_heads, case.num_blocks),
        -1,
        dtype=torch.int64,
        device=device,
    )
    all_blocks = torch.arange(case.num_blocks, device=device, dtype=torch.int64)
    local = torch.arange(case.sequence_length, device=device) // case.block_size
    visible = all_blocks[None, :] <= local[:, None]
    rows = torch.where(visible, all_blocks[None, :], -1)
    ids[:] = rows[None, :, None, :]
    return ids


def validate_dense_preflight(state: DeviceState) -> dict[str, object]:
    if state.case.name != "n1024_preflight":
        return {"dense_spot_skipped": "完整 Dense Reference 仅在 N1024 preflight 执行"}
    launch_dense(state)
    torch.cuda.synchronize()
    assert state.dense_output is not None
    full_ids = full_support_metadata(state.case, state.q_main.device)
    dense_ref = masked_dense_gqa(
        state.q_main,
        state.k_main,
        state.v_main,
        full_ids,
        block_size=state.case.block_size,
    )
    dense_bnhd = state.dense_output.permute(0, 2, 1, 3)
    torch.testing.assert_close(dense_bnhd, dense_ref.output, rtol=0.02, atol=0.02)
    assert_no_nan("Dense SDPA O", dense_bnhd)
    return {
        "dense_flash_gqa_passed": True,
        "dense_output_nan_count": 0,
        "dense_backend_requested": "FLASH_ATTENTION only",
        "dense_output_shape_bhnd": list(state.dense_output.shape),
        "dense_public_api_returns_lse": False,
    }


def fill_graph_sentinel(name: str, state: DeviceState, graph: GraphRunner) -> None:
    if name in ("index", "joint"):
        state.midx.fill_(float("nan"))
    if name in ("selection", "joint"):
        state.block_ids.fill_(-999)
        state.valid_count.fill_(-999)
    if name in ("main", "joint"):
        state.output.fill_(float("nan"))
        state.lse.fill_(float("nan"))
    if name == "dense":
        if graph.replay_output is None:
            raise AssertionError("Dense Graph 未保留 replay output")
        graph.replay_output.fill_(float("nan"))


def verify_graph_overwrite(name: str, state: DeviceState, graph: GraphRunner) -> None:
    graph.replay()
    torch.cuda.synchronize()
    if name in ("index", "joint"):
        assert_no_nan(f"{name} graph Midx", state.midx)
    if name in ("selection", "joint"):
        if bool((state.block_ids == -999).any().item()):
            raise AssertionError(f"{name} graph 未覆盖 block_ids sentinel")
        if bool((state.valid_count == -999).any().item()):
            raise AssertionError(f"{name} graph 未覆盖 valid_count sentinel")
    if name in ("main", "joint"):
        assert_no_nan(f"{name} graph O", state.output)
        assert_no_nan(f"{name} graph LSE", state.lse)
    if name == "dense":
        assert graph.replay_output is not None
        assert_no_nan("dense graph output", graph.replay_output)


def capture_graph(
    name: str,
    state: DeviceState,
    *,
    logical_calls: int,
    capture_warmup: int,
) -> GraphRunner:
    launch = object_launcher(name, state)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(capture_warmup):
            launch()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    # keep_graph=True 使 CUDA runtime 能在 instantiate 前读取真实 Graph node。
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    addresses: list[int] = []
    replay_output: torch.Tensor | None = None
    with torch.cuda.graph(graph):
        for _ in range(logical_calls):
            launch()
            if name == "dense":
                assert state.dense_output is not None
                replay_output = state.dense_output
                addresses.append(replay_output.data_ptr())
            elif name == "main":
                addresses.append(state.output.data_ptr())
            elif name == "index":
                addresses.append(state.midx.data_ptr())
            elif name == "selection":
                addresses.append(state.block_ids.data_ptr())
            else:
                addresses.append(state.output.data_ptr())
    torch.cuda.synchronize()
    graph_handle = cudart.cudaGraph_t(graph.raw_cuda_graph())
    error, _nodes, node_count = cudart.cudaGraphGetNodes(graph_handle)
    if error != cudart.cudaError_t.cudaSuccess or node_count <= 0:
        raise RuntimeError(
            f"无法读取 CUDA Graph 实际节点数: error={error}, nodes={node_count}"
        )
    # 避免第一次 replay 的 lazy instantiate 延迟污染 sentinel 或正式计时。
    graph.instantiate()
    reuse = "same_address" if len(set(addresses)) == 1 else "multiple_addresses"
    runner = GraphRunner(
        name=f"{name}_{logical_calls}",
        graph=graph,
        logical_calls=logical_calls,
        output_addresses=addresses,
        replay_output=replay_output,
        output_reuse=reuse,
        node_count=int(node_count),
    )
    fill_graph_sentinel(name, state, runner)
    verify_graph_overwrite(name, state, runner)
    return runner


class RotatingTarget:
    def __init__(self, object_name: str, states: list[DeviceState]) -> None:
        self.object_name = object_name
        self.states = states
        self.slot = 0

    def prepare(self, sample_id: int) -> None:
        self.slot = sample_id % len(self.states)

    def launch(self) -> None:
        object_launcher(self.object_name, self.states[self.slot])()

    def addresses(self) -> dict[str, int]:
        return object_addresses(self.object_name, self.states[self.slot])


def make_measure_units(
    states: list[DeviceState],
    eviction: EvictionState,
    *,
    batched_graph_calls: int,
    capture_warmup: int,
) -> tuple[list[MeasureUnit], dict[str, object]]:
    base = states[0]
    units: list[MeasureUnit] = []
    graph_manifest: dict[str, object] = {}
    for name in ("main", "dense", "index", "selection", "joint"):
        launch = object_launcher(name, base)
        addresses = lambda name=name: object_addresses(name, base)
        units.append(MeasureUnit(name, "normal", "hot", "single", 1, launch, None, addresses))
        single_graph = capture_graph(
            name, base, logical_calls=1, capture_warmup=capture_warmup
        )
        graph_manifest[single_graph.name] = {
            "logical_calls": 1,
            "output_addresses": single_graph.output_addresses,
            "output_reuse": single_graph.output_reuse,
            "node_count": single_graph.node_count,
            "sentinel_check": "passed",
        }
        units.append(
            MeasureUnit(
                name,
                "single_graph",
                "hot",
                "single",
                1,
                single_graph.replay,
                None,
                addresses,
                single_graph.output_reuse,
            )
        )
        if name in ("main", "dense"):
            units.append(
                MeasureUnit(
                    name,
                    "normal",
                    eviction.label,
                    "single",
                    1,
                    launch,
                    lambda _sample, eviction=eviction: eviction.launch(),
                    addresses,
                )
            )
            units.append(
                MeasureUnit(
                    name,
                    "single_graph",
                    eviction.label,
                    "single",
                    1,
                    single_graph.replay,
                    lambda _sample, eviction=eviction: eviction.launch(),
                    addresses,
                    single_graph.output_reuse,
                )
            )
            batched = capture_graph(
                name,
                base,
                logical_calls=batched_graph_calls,
                capture_warmup=capture_warmup,
            )
            graph_manifest[batched.name] = {
                "logical_calls": batched_graph_calls,
                "output_addresses": batched.output_addresses,
                "output_reuse": batched.output_reuse,
                "node_count": batched.node_count,
                "sentinel_check": "passed",
            }
            units.append(
                MeasureUnit(
                    name,
                    "batched_graph",
                    "hot",
                    "batched_total",
                    batched_graph_calls,
                    batched.replay,
                    None,
                    addresses,
                    batched.output_reuse,
                )
            )
            rotating = RotatingTarget(name, states)
            units.append(
                MeasureUnit(
                    name,
                    "normal",
                    "rotating",
                    "single",
                    1,
                    rotating.launch,
                    rotating.prepare,
                    rotating.addresses,
                )
            )
    return units, graph_manifest


def event_sample_us(unit: MeasureUnit, sample_id: int) -> float:
    if unit.prepare is not None:
        unit.prepare(sample_id)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    unit.fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0)


def host_sample_us(unit: MeasureUnit, sample_id: int) -> float:
    if unit.prepare is not None:
        unit.prepare(sample_id)
        # prepare（包括 eviction attempt）必须完全在 Host Wall 计时外。
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    unit.fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1000.0


def query_gpu_state() -> dict[str, str]:
    """在每轮正式样本前记录一次设备状态；查询不位于目标计时区间。"""

    fields = (
        "utilization.gpu,clocks.current.sm,clocks.current.memory,"
        "temperature.gpu,power.draw,pstate,memory.used"
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    selector = visible if visible and (visible.isdigit() or visible.startswith("GPU-")) else "0"
    command = [
        "nvidia-smi",
        "-i",
        selector,
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ]
    line = subprocess.check_output(command, text=True).strip().splitlines()
    if len(line) != 1:
        raise RuntimeError(
            "Stage A 要求当前 CUDA_VISIBLE_DEVICES 对应单 GPU；"
            f"nvidia-smi 返回 {len(line)} 行"
        )
    values = [value.strip() for value in line[0].split(",")]
    names = fields.split(",")
    if len(values) != len(names):
        raise RuntimeError("无法解析 nvidia-smi 每轮设备状态")
    return dict(zip(names, values, strict=True))


def steady_state_warmup(fn: Callable[[], None], *, duration_s: float = 10.0) -> None:
    """在正式采样前持续执行既有 Kernel，使 GPU 先离开启动低频状态。"""

    deadline = time.perf_counter() + duration_s
    launches = 0
    while time.perf_counter() < deadline:
        fn()
        launches += 1
        # 分批等待 GPU 实际完成工作，避免 Host 在 2.5 秒内无限堆积异步 launch。
        if launches % 32 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    print(
        f"steady_state_warmup_complete=1,duration_s={duration_s},launches={launches}",
        flush=True,
    )


def collect_samples(
    case: StageACase,
    units: list[MeasureUnit],
    *,
    rounds: int,
    samples: int,
    warmup: int,
    eviction_bytes: int,
    pool_bytes_by_object: dict[str, int],
) -> list[RawSample]:
    raw: list[RawSample] = []
    order_id = 0
    for round_id in range(rounds):
        gpu_state = query_gpu_state()
        # 每轮按 unit 整组执行，避免 Hot、Eviction、Rotating 在相邻样本间
        # 相互改变缓存前置条件。奇偶轮反转组顺序，减小固定顺序与设备状态
        # 漂移的耦合；raw sample_order 保留真实执行次序。
        grouped_units = units if round_id % 2 == 0 else list(reversed(units))
        for unit in grouped_units:
            # 组前 warmup 不计时。Hot 使用同一地址/路径连续预热；Eviction
            # 仍通过 prepare 在每次 warmup 前驱逐；Rotating 的 prepare 会轮换
            # slot，不额外制造同地址 targeted priming。
            for warmup_id in range(warmup):
                if unit.prepare is not None:
                    unit.prepare(warmup_id)
                unit.fn()
            torch.cuda.synchronize()

            for sample_id in range(samples):
                value = event_sample_us(unit, sample_id)
                raw.append(
                    RawSample(
                        case=case.name,
                        object=unit.object_name,
                        mode=unit.mode,
                        cache=unit.cache,
                        window=unit.window,
                        timer="gpu_event",
                        logical_calls=unit.logical_calls,
                        includes_copy=False,
                        eviction_bytes=eviction_bytes if unit.cache == "eviction_attempt" else 0,
                        pool_bytes=(
                            pool_bytes_by_object[unit.object_name]
                            if unit.cache == "rotating"
                            else 0
                        ),
                        round=round_id,
                        sample=sample_id,
                        sample_order=order_id,
                        gpu_event_us=value,
                        host_wall_us=None,
                        exit=0,
                        input_addresses=unit.input_addresses(),
                        backend="FLASH_ATTENTION" if unit.object_name == "dense" else "triton",
                        gpu_state=gpu_state,
                    )
                )
                order_id += 1
            for sample_id in range(samples):
                value = host_sample_us(unit, sample_id)
                raw.append(
                    RawSample(
                        case=case.name,
                        object=unit.object_name,
                        mode=unit.mode,
                        cache=unit.cache,
                        window=unit.window,
                        timer="host_wall",
                        logical_calls=unit.logical_calls,
                        includes_copy=False,
                        eviction_bytes=eviction_bytes if unit.cache == "eviction_attempt" else 0,
                        pool_bytes=(
                            pool_bytes_by_object[unit.object_name]
                            if unit.cache == "rotating"
                            else 0
                        ),
                        round=round_id,
                        sample=sample_id,
                        sample_order=order_id,
                        gpu_event_us=None,
                        host_wall_us=value,
                        exit=0,
                        input_addresses=unit.input_addresses(),
                        backend="FLASH_ATTENTION" if unit.object_name == "dense" else "triton",
                        gpu_state=gpu_state,
                    )
                )
                order_id += 1
        print(f"benchmark_round_complete={round_id + 1}/{rounds}", flush=True)
    return raw


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def summarize_samples(raw: list[RawSample]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[float]] = {}
    for row in raw:
        key = (
            row.case,
            row.object,
            row.mode,
            row.cache,
            row.window,
            row.timer,
            row.logical_calls,
        )
        value = row.gpu_event_us if row.timer == "gpu_event" else row.host_wall_us
        assert value is not None
        groups.setdefault(key, []).append(value)
    summary = []
    for key, values in sorted(groups.items()):
        case, obj, mode, cache, window, timer, logical_calls = key
        summary.append(
            {
                "case": case,
                "object": obj,
                "mode": mode,
                "cache": cache,
                "window": window,
                "timer": timer,
                "logical_calls": logical_calls,
                "unit": "us",
                "count": len(values),
                "p10_us": percentile(values, 0.10),
                "median_us": statistics.median(values),
                "p90_us": percentile(values, 0.90),
                "amortized_median_us": statistics.median(values) / int(logical_calls),
            }
        )
    return summary


def run_triton_cross_checks(
    state: DeviceState, *, warmup_ms: int, rep_ms: int
) -> list[dict[str, object]]:
    rows = []
    for name in ("main", "dense"):
        fn = object_launcher(name, state)
        normal_ms = triton.testing.do_bench(
            fn, warmup=warmup_ms, rep=rep_ms, return_mode="all"
        )
        graph_ms = triton.testing.do_bench_cudagraph(
            fn, rep=rep_ms, return_mode="all"
        )
        for mode, cache_label, values in (
            ("triton_do_bench", "triton_driver_clear_cache", normal_ms),
            ("triton_do_bench_cudagraph", "hot", graph_ms),
        ):
            values_us = [float(value) * 1000.0 for value in values]
            rows.append(
                {
                    "case": state.case.name,
                    "object": name,
                    "mode": mode,
                    "cache": cache_label,
                    "source_unit": "ms",
                    "stored_unit": "us",
                    "warmup_ms": warmup_ms if mode == "triton_do_bench" else None,
                    "rep_ms": rep_ms,
                    "count": len(values_us),
                    "samples_us": values_us,
                    "p10_us": percentile(values_us, 0.10),
                    "median_us": statistics.median(values_us),
                    "p90_us": percentile(values_us, 0.90),
                }
            )
    return rows


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def environment_manifest(case: StageACase, states: list[DeviceState]) -> dict[str, object]:
    props = torch.cuda.get_device_properties(0)
    return {
        "git_sha": git_sha(),
        "case": asdict(case),
        "python": sys.version,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": props.total_memory,
        },
        "dense": {
            "backend_requested": "FLASH_ATTENTION only",
            "layout_input": "BNHD",
            "layout_sdpa": "BHND permute view",
            "dropout_p": 0.0,
            "is_causal": True,
            "enable_gqa": True,
            "public_api_allocates_output": True,
            "public_api_returns_lse": False,
        },
        "state_tensor_bytes": [state.tensor_bytes() for state in states],
        "input_pool_addresses": {
            str(state.slot): object_addresses("joint", state) for state in states
        },
    }


def run(args: argparse.Namespace) -> None:
    case = CASES[args.case]
    case.validate()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    pool_size = 1 if args.preflight_only else args.pool_size
    states = [make_state(case, slot=slot, device=device) for slot in range(pool_size)]

    correctness: dict[str, object] = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for state in states:
            launch_index(state)
            launch_selection(state)
        torch.cuda.synchronize()

        correctness["route_main"] = validate_route_and_main(states[0])
        correctness["dense"] = validate_dense_preflight(states[0])
        write_json(output_dir / "correctness.json", correctness)
        print(f"correctness_complete=1,case={case.name}", flush=True)
        manifest = environment_manifest(case, states)

        if args.preflight_only:
            manifest["preflight_only"] = True
            manifest["status"] = "PASS"
            write_json(output_dir / "manifest.json", manifest)
            print(f"preflight_status=PASS,case={case.name}")
            return

        for state in states[1:]:
            # Rotating Main 使用每个地址各自的、由真实 C03 producer 生成的 metadata。
            launch_index(state)
            launch_selection(state)
        torch.cuda.synchronize()

        eviction = allocate_eviction_state(
            device,
            requested_l2_bytes=args.l2_bytes,
            multiplier=args.eviction_multiplier,
        )
        units, graph_manifest = make_measure_units(
            states,
            eviction,
            batched_graph_calls=args.batched_graph_calls,
            capture_warmup=args.capture_warmup,
        )
        print(f"graph_capture_complete=1,graphs={len(graph_manifest)}", flush=True)
        pool_bytes_by_object = {
            name: rotating_pool_bytes(name, states) for name in ("main", "dense")
        }
        for name, active_bytes in pool_bytes_by_object.items():
            if active_bytes <= eviction.l2_bytes:
                raise RuntimeError(
                    f"{name} rotating active input pool ({active_bytes} bytes) "
                    f"没有超过设备 L2 ({eviction.l2_bytes} bytes)"
                )
        steady_state_warmup(object_launcher("main", states[0]))
        raw = collect_samples(
            case,
            units,
            rounds=args.rounds,
            samples=args.samples,
            warmup=args.warmup,
            eviction_bytes=eviction.buffer_bytes,
            pool_bytes_by_object=pool_bytes_by_object,
        )
        summary = summarize_samples(raw)
        cross_checks = run_triton_cross_checks(
            states[0], warmup_ms=args.triton_warmup_ms, rep_ms=args.triton_rep_ms
        )
        print("triton_cross_checks_complete=1", flush=True)

    raw_rows = []
    for sample in raw:
        row = asdict(sample)
        row["input_addresses"] = json.dumps(row["input_addresses"], sort_keys=True)
        row["gpu_state"] = json.dumps(row["gpu_state"], sort_keys=True)
        raw_rows.append(row)
    write_json(output_dir / "raw_samples.json", [asdict(sample) for sample in raw])
    write_csv(output_dir / "raw_samples.csv", raw_rows)
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "summary.csv", summary)
    write_json(output_dir / "triton_cross_checks.json", cross_checks)
    manifest.update(
        {
            "preflight_only": False,
            "status": "PASS",
            "cache": {
                "hot_definition": "same addresses repeatedly submitted",
                "eviction_label": eviction.label,
                "l2_bytes": eviction.l2_bytes,
                "eviction_multiplier": eviction.multiplier,
                "eviction_buffer_bytes": eviction.buffer_bytes,
                "eviction_timing": "outside target Event and Host Wall",
                "cold_claim": False,
                "rotating_active_input_bytes": pool_bytes_by_object,
                "rotating_graph_supported": False,
            },
            "graphs": graph_manifest,
            "measurement": {
                "rounds": args.rounds,
                "samples": args.samples,
                "warmup": args.warmup,
                "batched_graph_calls": args.batched_graph_calls,
                "include_copy": False,
                "unit": "us",
            },
        }
    )
    write_json(output_dir / "manifest.json", manifest)
    print(f"stage_a_status=PASS,case={case.name},raw_samples={len(raw)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--batched-graph-calls", type=int, default=10)
    parser.add_argument("--capture-warmup", type=int, default=5)
    parser.add_argument("--l2-bytes", type=int, default=0)
    parser.add_argument("--eviction-multiplier", type=float, default=4.0)
    parser.add_argument("--triton-warmup-ms", type=int, default=25)
    parser.add_argument("--triton-rep-ms", type=int, default=100)
    args = parser.parse_args()
    if args.case == "n1024_preflight" and not args.preflight_only:
        parser.error("n1024_preflight 必须搭配 --preflight-only")
    if args.case == "n4096_stage_a" and args.preflight_only:
        parser.error("N4096 Stage A 不能标记 --preflight-only")
    for name in (
        "rounds",
        "samples",
        "warmup",
        "pool_size",
        "batched_graph_calls",
        "capture_warmup",
        "triton_warmup_ms",
        "triton_rep_ms",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须为正")
    return args


if __name__ == "__main__":
    run(parse_args())
