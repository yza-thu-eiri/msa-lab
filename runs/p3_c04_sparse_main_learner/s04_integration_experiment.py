"""P3-C04 S04：真实 C03 路由集成与 Full-Support 正确性入口。

本文件只组织既有 C03 producer、learner-owned C04 consumer、合法 Fixture
和冻结 Oracle。它不复制或修改任何 Triton Kernel 核心。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import triton

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.masked_dense import masked_dense_gqa
from msa_lab.reference.selection import select_topk_blocks


THIS_DIR = Path(__file__).resolve().parent
RUNS_DIR = THIS_DIR.parent
for module_dir in (
    THIS_DIR,
    RUNS_DIR / "p3_c03_index_blockmax_learner",
    RUNS_DIR / "p3_c03_selection_learner",
):
    module_path = str(module_dir)
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from index_blockmax_experiment import triton_index_blockmax  # noqa: E402
from selection_experiment import triton_select_blocks  # noqa: E402
from sparse_main_experiment import (  # noqa: E402
    BLOCK_D,
    BLOCK_M,
    BLOCK_N,
    LSE_ATOL,
    LSE_RTOL,
    NUM_WARPS,
    ORACLE_ATOL,
    ORACLE_RTOL,
    O_ATOL,
    O_RTOL,
    report_difference,
    sparse_main_forward,
    validate_sparse_main_inputs,
)


REAL_C03_TO_C04 = "real_c03_to_c04"
FULL_SUPPORT_TO_DENSE = "full_support_to_dense"


@dataclass(frozen=True)
class S04Case:
    """S04 两条验证路径共用的 Main Attention 几何。"""

    name: str
    batch_size: int
    sequence_length: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    k_sel: int
    main_seed: int
    index_dim: int | None = None
    index_block_k: int | None = None
    route_seed: int | None = None

    @property
    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def num_blocks(self) -> int:
        return triton.cdiv(self.sequence_length, self.block_size)

    @property
    def sample_queries(self) -> tuple[int, ...]:
        candidates = (
            0,
            self.block_size - 1,
            self.block_size,
            2 * self.block_size - 1,
            2 * self.block_size,
            self.sequence_length - 1,
        )
        return tuple(sorted({q for q in candidates if 0 <= q < self.sequence_length}))


CASES = {
    REAL_C03_TO_C04: S04Case(
        name=REAL_C03_TO_C04,
        batch_size=2,
        sequence_length=34,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        k_sel=2,
        main_seed=2026111301,
        index_dim=32,
        index_block_k=32,
        route_seed=2026111302,
    ),
    FULL_SUPPORT_TO_DENSE: S04Case(
        name=FULL_SUPPORT_TO_DENSE,
        batch_size=1,
        sequence_length=34,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        k_sel=3,
        main_seed=2026111303,
    ),
}


def _random_cpu_tensor(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    return torch.randn(shape, generator=generator, dtype=torch.float32) * 0.5


def make_main_inputs(
    config: S04Case,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """生成独立、非退化且可复现的 Main Q/K/V。"""

    generator = torch.Generator(device="cpu").manual_seed(config.main_seed)
    q_cpu = _random_cpu_tensor(
        (
            config.batch_size,
            config.sequence_length,
            config.num_query_heads,
            config.head_dim,
        ),
        generator=generator,
    )
    k_cpu = _random_cpu_tensor(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.head_dim,
        ),
        generator=generator,
    )
    v_cpu = _random_cpu_tensor(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.head_dim,
        ),
        generator=generator,
    )
    return tuple(
        tensor.to(device=device, dtype=torch.float16).contiguous()
        for tensor in (q_cpu, k_cpu, v_cpu)
    )


def make_route_inputs(
    config: S04Case,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """为 Case E 生成与 Main Q/K/V 明确独立的路由 Qidx/Kidx。"""

    if config.index_dim is None or config.route_seed is None:
        raise ValueError("Case E 必须提供 index_dim 和 route_seed")
    generator = torch.Generator(device="cpu").manual_seed(config.route_seed)
    q_idx_cpu = _random_cpu_tensor(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.index_dim,
        ),
        generator=generator,
    )
    k_idx_cpu = _random_cpu_tensor(
        (config.batch_size, config.sequence_length, 1, config.index_dim),
        generator=generator,
    )
    return tuple(
        tensor.to(device=device, dtype=torch.float16).contiguous()
        for tensor in (q_idx_cpu, k_idx_cpu)
    )


def make_full_support_metadata(
    config: S04Case,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造每行只含因果可见 Block 的 canonical Full Support。"""

    if config.k_sel != config.num_blocks:
        raise ValueError("Full Support Case 要求 Ksel == Nb")
    block_ids = torch.full(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.k_sel,
        ),
        -1,
        dtype=torch.int64,
    )
    valid_count = torch.empty(
        (config.batch_size, config.sequence_length, config.num_kv_heads),
        dtype=torch.int64,
    )
    for query in range(config.sequence_length):
        count = query // config.block_size + 1
        block_ids[:, query, :, :count] = torch.arange(count, dtype=torch.int64)
        valid_count[:, query, :] = count
    return block_ids.to(device=device), valid_count.to(device=device)


def assert_full_support_is_dense_causal(
    config: S04Case,
    block_ids: torch.Tensor,
) -> None:
    """逐 B/Hkv row 断言 effective support 等于完整 causal 下三角。"""

    support = block_ids_to_group_mask(
        block_ids,
        seq_len=config.sequence_length,
        block_size=config.block_size,
    )
    query = torch.arange(config.sequence_length, device=block_ids.device)
    key = torch.arange(config.sequence_length, device=block_ids.device)
    expected = (key[None, :] <= query[:, None])[None, :, None, :].expand(
        config.batch_size,
        config.sequence_length,
        config.num_kv_heads,
        config.sequence_length,
    )
    mismatch_count = int(torch.count_nonzero(support != expected).item())
    print(f"full_support_mask_mismatch_count={mismatch_count}")
    if mismatch_count:
        mismatch = torch.nonzero(support != expected, as_tuple=False)
        print(f"full_support_mask_mismatch_indices_first_16={mismatch[:16]}")
        raise AssertionError("Full Support 未覆盖精确的 causal token support")


def report_nonfinite(name: str, tensor: torch.Tensor) -> int:
    """报告 NaN/+Inf/-Inf 总数，返回非有限元素数。"""

    nan_count = int(torch.isnan(tensor).sum().item())
    posinf_count = int(torch.isposinf(tensor).sum().item())
    neginf_count = int(torch.isneginf(tensor).sum().item())
    nonfinite_count = nan_count + posinf_count + neginf_count
    print(f"{name}_nan_count={nan_count}")
    print(f"{name}_posinf_count={posinf_count}")
    print(f"{name}_neginf_count={neginf_count}")
    print(f"{name}_nonfinite_count={nonfinite_count}")
    return nonfinite_count


def make_oracles(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> tuple[AttentionOutput, AttentionOutput]:
    """用同一份 FP16 Main 输入转 FP32，计算两份冻结 Oracle。"""

    q_ref = q.to(torch.float32)
    k_ref = k.to(torch.float32)
    v_ref = v.to(torch.float32)
    gathered = gathered_sparse_gqa(
        q_ref,
        k_ref,
        v_ref,
        block_ids,
        block_size=block_size,
    )
    masked = masked_dense_gqa(
        q_ref,
        k_ref,
        v_ref,
        block_ids,
        block_size=block_size,
    )
    return gathered, masked


def print_metadata_samples(
    config: S04Case,
    block_ids: torch.Tensor,
    valid_count: torch.Tensor,
) -> None:
    """为每个 Batch 保留边界 Query 的真实 metadata 样例。"""

    print("metadata_samples_begin")
    for batch in range(config.batch_size):
        for query in config.sample_queries:
            for hkv in range(config.num_kv_heads):
                print(
                    f"metadata[b={batch},q={query},hkv={hkv}]="
                    f"ids={block_ids[batch, query, hkv].tolist()},"
                    f"valid_count={valid_count[batch, query, hkv].item()}"
                )
    print("metadata_samples_end")


def run_main_parity(
    config: S04Case,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    valid_count: torch.Tensor,
) -> None:
    """在完整 Batch 上比较两份 Oracle 与 learner-owned C04 Main。"""

    validate_sparse_main_inputs(
        q,
        k,
        v,
        block_ids,
        valid_count,
        block_size=config.block_size,
    )
    gathered, masked = make_oracles(
        q,
        k,
        v,
        block_ids,
        block_size=config.block_size,
    )
    if gathered.lse is None or masked.lse is None:
        raise AssertionError("两份冻结 Oracle 都必须返回 LSE")

    oracle_nonfinite = sum(
        report_nonfinite(name, tensor)
        for name, tensor in (
            ("gathered_output", gathered.output),
            ("gathered_lse", gathered.lse),
            ("masked_output", masked.output),
            ("masked_lse", masked.lse),
        )
    )
    oracle_output_mismatch = report_difference(
        "oracle_output",
        gathered.output,
        masked.output,
        rtol=ORACLE_RTOL,
        atol=ORACLE_ATOL,
    )
    oracle_lse_mismatch = report_difference(
        "oracle_lse",
        gathered.lse,
        masked.lse,
        rtol=ORACLE_RTOL,
        atol=ORACLE_ATOL,
    )
    if oracle_nonfinite or oracle_output_mismatch or oracle_lse_mismatch:
        raise AssertionError("两份冻结 Oracle 未在当前 FP32 口径下对齐")

    result = sparse_main_forward(
        q,
        k,
        v,
        block_ids,
        valid_count,
        block_size=config.block_size,
    )
    if result.lse is None:
        raise AssertionError("Sparse Main Host 必须返回 FP32 LSE")
    torch.cuda.synchronize()

    kernel_nonfinite = report_nonfinite("kernel_output", result.output)
    kernel_nonfinite += report_nonfinite("kernel_lse", result.lse)
    output_mismatch = report_difference(
        "kernel_output",
        result.output,
        gathered.output,
        rtol=O_RTOL,
        atol=O_ATOL,
    )
    lse_mismatch = report_difference(
        "kernel_lse",
        result.lse,
        gathered.lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    if kernel_nonfinite or output_mismatch or lse_mismatch:
        raise AssertionError("Sparse Main 与冻结 Oracle 不一致；不得放宽容差")

    for batch in range(config.batch_size):
        print(f"sample_batch={batch},sample_queries={config.sample_queries}")
        print(
            "kernel_output_samples="
            f"{result.output[batch, config.sample_queries, :, :4]}"
        )
        print(
            "oracle_output_fp32_samples="
            f"{gathered.output[batch, config.sample_queries, :, :4]}"
        )
        print(f"kernel_lse_samples={result.lse[batch, config.sample_queries, :]}")
        print(f"oracle_lse_fp32_samples={gathered.lse[batch, config.sample_queries, :]}")


def run_real_c03_to_c04(config: S04Case, *, device: torch.device) -> None:
    """Case E：真实 C03 Index/Selection metadata 驱动 C04 Main。"""

    if config.index_dim is None or config.index_block_k is None:
        raise ValueError("Case E 缺少 Index 配置")
    q_idx, k_idx = make_route_inputs(config, device=device)
    midx = triton_index_blockmax(
        q_idx,
        k_idx,
        block_size=config.block_size,
        block_k=config.index_block_k,
    )
    print(f"midx_shape={tuple(midx.shape)},midx_dtype={midx.dtype},midx_stride={midx.stride()}")
    expected_midx_shape = (
        config.batch_size,
        config.sequence_length,
        config.num_kv_heads,
        config.num_blocks,
    )
    if tuple(midx.shape) != expected_midx_shape:
        raise AssertionError(
            f"C03 Index Midx shape 错误：{tuple(midx.shape)} != {expected_midx_shape}"
        )
    if midx.dtype != torch.float32 or not midx.is_cuda or not midx.is_contiguous():
        raise AssertionError("C03 Index Midx 必须是 contiguous CUDA FP32 Tensor")
    midx_nan_count = int(torch.isnan(midx).sum().item())
    print(f"midx_nan_count={midx_nan_count}")
    if midx_nan_count:
        raise AssertionError("C03 Index 输出 Midx 含 NaN")

    midx_before = midx.clone()
    expected_ids, expected_count = select_topk_blocks(
        midx,
        block_size=config.block_size,
        k=config.k_sel,
    )
    block_ids, valid_count = triton_select_blocks(
        midx,
        block_size=config.block_size,
        k_sel=config.k_sel,
    )
    if not torch.equal(midx, midx_before):
        raise AssertionError("C03 Selection 修改了输入 Midx")
    selection_mismatch = (block_ids != expected_ids).any(dim=-1) | (
        valid_count != expected_count
    )
    selection_mismatch_rows = int(selection_mismatch.sum().item())
    print(f"selection_mismatch_rows={selection_mismatch_rows}")
    print(
        "selection_mismatch_indices_first_16="
        f"{torch.nonzero(selection_mismatch, as_tuple=False)[:16]}"
    )
    if selection_mismatch_rows:
        raise AssertionError("C03 Selection 与同 Midx 冻结 Reference 不一致")

    q_main, k_main, v_main = make_main_inputs(config, device=device)
    print_metadata_samples(config, block_ids, valid_count)
    run_main_parity(
        config,
        q_main,
        k_main,
        v_main,
        block_ids,
        valid_count,
    )


def run_full_support_to_dense(config: S04Case, *, device: torch.device) -> None:
    """Case F：合法 Full Support 的 Sparse Main 对照 Dense Causal 语义。"""

    q_main, k_main, v_main = make_main_inputs(config, device=device)
    block_ids, valid_count = make_full_support_metadata(config, device=device)
    assert_full_support_is_dense_causal(config, block_ids)
    print_metadata_samples(config, block_ids, valid_count)
    run_main_parity(
        config,
        q_main,
        k_main,
        v_main,
        block_ids,
        valid_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="P3-C04 S04 integration correctness")
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    args = parser.parse_args()
    config = CASES[args.case]

    torch.set_printoptions(precision=8, linewidth=160, threshold=128)
    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    device = torch.device("cuda")
    print(f"device_name={torch.cuda.get_device_name(device)}")
    print(f"device_capability={torch.cuda.get_device_capability(device)}")
    print(
        "case_config="
        f"name={config.name},B={config.batch_size},N={config.sequence_length},"
        f"Hq={config.num_query_heads},Hkv={config.num_kv_heads},G={config.group_size},"
        f"Dmain={config.head_dim},Didx={config.index_dim},"
        f"block_size={config.block_size},Ksel={config.k_sel},"
        f"Index_BLOCK_K={config.index_block_k}"
    )
    print(
        "sparse_main_kernel_config="
        f"BLOCK_M={BLOCK_M},BLOCK_N={BLOCK_N},BLOCK_D={BLOCK_D},num_warps={NUM_WARPS}"
    )

    if args.case == REAL_C03_TO_C04:
        run_real_c03_to_c04(config, device=device)
    else:
        run_full_support_to_dense(config, device=device)
    print(f"s04_case_status=PASS,case={args.case}")


if __name__ == "__main__":
    main()
