"""P3-C05 S04: k_prefetch / Q Hoisted High / Gluon 3.6.0.
Derived from learner blob e0f8074207fda883b709b1a4050aa1071fa2bd8b.
Host requires valid_count >= 1. Not GPU-validated.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

BLOCK_M = 16
BLOCK_N = 16
BLOCK_D = 64
NUM_WARPS = 4


@g.jit
def sparse_main_gluon_kernel(
    q_ptr, k_ptr, v_ptr, block_ids_ptr, valid_count_ptr, o_ptr, lse_ptr,
    batch_size, sequence_length, num_query_heads, num_kv_heads, head_dim,
    k_sel, block_size, scale,
    q_stride_b, q_stride_t, q_stride_h, q_stride_d,
    k_stride_b, k_stride_t, k_stride_h, k_stride_d,
    v_stride_b, v_stride_t, v_stride_h, v_stride_d,
    blk_stride_b, blk_stride_t, blk_stride_h, blk_stride_s,
    count_stride_b, count_stride_t, count_stride_h,
    o_stride_b, o_stride_t, o_stride_h, o_stride_d,
    lse_stride_b, lse_stride_t, lse_stride_h,
    BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_D: gl.constexpr,
):
    # Global-memory tile layout and Tensor Core accumulator layout.
    q_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    kv_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        parent=mma_layout, operand_index=0, k_width=2
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        parent=mma_layout, operand_index=1, k_width=2
    )
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=4, order=[1, 0]
    )

    pid = gl.program_id(0)
    b_id = pid // (sequence_length * num_kv_heads)
    qtoken_id = (pid // num_kv_heads) % sequence_length
    hkv_id = pid % num_kv_heads
    group = num_query_heads // num_kv_heads

    qm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    qd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(0, q_layout))
    hq_ids = hkv_id * group + qm
    q_mask = (qm[:, None] < group) & (qd[None, :] < head_dim)
    q_offs = (b_id * q_stride_b + qtoken_id * q_stride_t
              + hq_ids[:, None] * q_stride_h + qd[None, :] * q_stride_d)
    q_tile = gl.load(q_ptr + q_offs, mask=q_mask, other=0.0)

    # Q global load and shared allocation occur outside selected-block loop.
    q_smem = gl.allocate_shared_memory(
        gl.float16, [BLOCK_M, BLOCK_D], shared_layout, value=q_tile
    )

    count_offs = (b_id * count_stride_b + qtoken_id * count_stride_t
                  + hkv_id * count_stride_h)
    valid_count = gl.load(valid_count_ptr + count_offs)
    m = gl.full((BLOCK_M,), float('-inf'), gl.float32,
                layout=gl.SliceLayout(1, mma_layout))
    l = gl.full((BLOCK_M,), 0.0, gl.float32,
                layout=gl.SliceLayout(1, mma_layout))
    acc = gl.full((BLOCK_M, BLOCK_D), 0.0, gl.float32, layout=mma_layout)

    kn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, kv_layout))
    kd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(0, kv_layout))
    mm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, mma_layout))
    mn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mma_layout))
    head_valid = mm < group

    q_dot = q_smem.load(dot_a_layout)


    # prefix
    blk_offs_0 = (b_id * blk_stride_b + qtoken_id * blk_stride_t + hkv_id * blk_stride_h)
    blk_0 = gl.load(block_ids_ptr + blk_offs_0)
    ktokens_0 = blk_0 * block_size + kn
    token_valid_0 = (ktokens_0 < sequence_length) & (ktokens_0 <= qtoken_id)
    kv_mask_0 = token_valid_0[:, None] & (kd[None, :] < head_dim)
    k_offs_0 = (b_id * k_stride_b + ktokens_0[:, None] * k_stride_t + hkv_id * k_stride_h + kd[None, :] * k_stride_d)

    # only in here, ready for loop reuse
    k_tile_cur = gl.load(k_ptr + k_offs_0, mask=kv_mask_0, other=0.0)
    blk_cur = blk_0

    for s in range(valid_count - 1):
        # pre-load next k
        blk_next = gl.load(block_ids_ptr + blk_offs_0 + s * blk_stride_s + blk_stride_s)
        ktokens_next = blk_next * block_size + kn
        token_valid_next = (ktokens_next < sequence_length) & (ktokens_next <= qtoken_id)
        kv_mask_next = token_valid_next[:, None] & (kd[None, :] < head_dim)
        k_offs_next = (b_id * k_stride_b + ktokens_next[:, None] * k_stride_t
                  + hkv_id * k_stride_h + kd[None, :] * k_stride_d)
        k_tile_next = gl.load(k_ptr + k_offs_next, mask=kv_mask_next, other=0.0)

        # 当前块 V 在消费阶段加载；由 blk_cur 恢复地址与 mask。
        ktokens_cur = blk_cur * block_size + kn
        token_valid_cur = (ktokens_cur < sequence_length) & (ktokens_cur <= qtoken_id)
        kv_mask_cur = token_valid_cur[:, None] & (kd[None, :] < head_dim)
        v_offs_cur = (b_id * v_stride_b + ktokens_cur[:, None] * v_stride_t
            + hkv_id * v_stride_h + kd[None, :] * v_stride_d)
        v_tile_cur = gl.load(v_ptr + v_offs_cur, mask=kv_mask_cur, other=0.0)

        # consume cur load
        k_dot_cur = gl.convert_layout(gl.permute(k_tile_cur, (1, 0)), dot_b_layout)
        scores_acc = gl.full((BLOCK_M, BLOCK_N), 0.0, gl.float32,
                             layout=mma_layout)
        scores = mma_v2(q_dot, k_dot_cur, scores_acc) * scale

        mma_token = blk_cur * block_size + mn
        valid_score = (head_valid[:, None]
                       & (mma_token[None, :] < sequence_length)
                       & (mma_token[None, :] <= qtoken_id))
        scores = gl.where(valid_score, scores, float('-inf'))
        m_new = gl.maximum(m, gl.max(scores, axis=1))
        m_safe = gl.where(m_new == float('-inf'), 0.0, m_new)
        alpha = gl.exp(m - m_safe)

        m = m_new

        p = gl.exp(scores - m_safe[:, None])
        l_new = gl.sum(p, axis=1)
        l = alpha * l + l_new

        p_dot = gl.convert_layout(p.to(gl.float16), dot_a_layout)
        v_dot = gl.convert_layout(v_tile_cur, dot_b_layout)
        pv_acc = gl.full((BLOCK_M, BLOCK_D), 0.0, gl.float32,
                         layout=mma_layout)
        pv = mma_v2(p_dot, v_dot, pv_acc)

        acc = alpha[:, None] * acc + pv

        # pass to next iter
        k_tile_cur = k_tile_next
        blk_cur = blk_next

    # 尾块 V 在消费阶段加载；count=1 时同样适用。
    ktokens_cur = blk_cur * block_size + kn
    token_valid_cur = (ktokens_cur < sequence_length) & (ktokens_cur <= qtoken_id)
    kv_mask_cur = token_valid_cur[:, None] & (kd[None, :] < head_dim)
    v_offs_cur = (b_id * v_stride_b + ktokens_cur[:, None] * v_stride_t
        + hkv_id * v_stride_h + kd[None, :] * v_stride_d)
    v_tile_cur = gl.load(v_ptr + v_offs_cur, mask=kv_mask_cur, other=0.0)

    # consume cur load
    k_dot_cur = gl.convert_layout(gl.permute(k_tile_cur, (1, 0)), dot_b_layout)
    scores_acc = gl.full((BLOCK_M, BLOCK_N), 0.0, gl.float32,
                         layout=mma_layout)
    scores = mma_v2(q_dot, k_dot_cur, scores_acc) * scale
    mma_token = blk_cur * block_size + mn
    valid_score = (head_valid[:, None]
                   & (mma_token[None, :] < sequence_length)
                   & (mma_token[None, :] <= qtoken_id))
    scores = gl.where(valid_score, scores, float('-inf'))
    m_new = gl.maximum(m, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float('-inf'), 0.0, m_new)
    alpha = gl.exp(m - m_safe)

    m = m_new
    p = gl.exp(scores - m_safe[:, None])
    l_new = gl.sum(p, axis=1)
    l = alpha * l + l_new

    p_dot = gl.convert_layout(p.to(gl.float16), dot_a_layout)
    v_dot = gl.convert_layout(v_tile_cur, dot_b_layout)
    pv_acc = gl.full((BLOCK_M, BLOCK_D), 0.0, gl.float32,
                     layout=mma_layout)
    pv = mma_v2(p_dot, v_dot, pv_acc)

    acc = alpha[:, None] * acc + pv

    l_safe = gl.where(l == 0.0, 1.0, l)
    o_mma = acc / l_safe[:, None]
    lse = m + gl.log(l)

    o_tile = gl.convert_layout(o_mma, q_layout)
    lse_vec = gl.convert_layout(lse, gl.SliceLayout(1, q_layout))

    # write out
    o_offs = (b_id * o_stride_b + qtoken_id * o_stride_t
              + hq_ids[:, None] * o_stride_h + qd[None, :] * o_stride_d)
    gl.store(o_ptr + o_offs, o_tile, mask=q_mask)

    lse_offs = (b_id * lse_stride_b + qtoken_id * lse_stride_t
                + hq_ids * lse_stride_h)
    gl.store(lse_ptr + lse_offs, lse_vec, mask=(qm < group))


def _c04_module():
    """Load frozen C04 fixtures and reference comparison without modifying C04."""
    root = Path(__file__).resolve().parents[2]
    path = root / 'runs/p3_c04_sparse_main_learner/sparse_main_experiment.py'
    if not path.is_file():
        raise FileNotFoundError(f'C04 fixture module missing: {path}')
    spec = importlib.util.spec_from_file_location('msa_c04_fixed_fixture', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def forward(fixture, c04):
    c04.validate_sparse_main_inputs(
        fixture.q, fixture.k, fixture.v, fixture.block_ids,
        fixture.valid_count, block_size=fixture.block_size
    )
    q, k, v = fixture.q, fixture.k, fixture.v
    ids, counts = fixture.block_ids, fixture.valid_count
    b, n, hq, d = q.shape
    hkv = k.shape[2]
    o = torch.full_like(q, float('nan'))
    lse = torch.full((b, n, hq), float('nan'),
                     device=q.device, dtype=torch.float32)
    grid = (b * n * hkv,)
    compiled = sparse_main_gluon_kernel[grid](
        q, k, v, ids, counts, o, lse,
        b, n, hq, hkv, d, ids.shape[-1], fixture.block_size,
        1.0 / math.sqrt(d),
        *q.stride(), *k.stride(), *v.stride(),
        *ids.stride(), *counts.stride(), *o.stride(), *lse.stride(),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=NUM_WARPS,
    )
    return c04.AttentionOutput(output=o, lse=lse), compiled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['n34', 'n256'], default='n34')
    parser.add_argument('--dump-ir', action='store_true')
    args = parser.parse_args()
    c04 = _c04_module()
    if triton.__version__ != '3.6.0':
        raise RuntimeError(f'Triton 3.6.0 required, got {triton.__version__}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; environment not modified')
    cc = torch.cuda.get_device_capability()
    if cc != (8, 6):
        raise RuntimeError(f'Expected SM86; got {cc}')
    cfg = c04.FIXTURE_CONFIGS[args.case]
    fixture = c04.make_fixed_fixture(cfg, device=torch.device('cuda'))
    gathered, masked = c04.make_oracles(fixture)
    assert gathered.lse is not None and masked.lse is not None
    assert c04.report_difference(
        'oracles_o', gathered.output, masked.output,
        rtol=c04.ORACLE_RTOL, atol=c04.ORACLE_ATOL
    ) == 0
    assert c04.report_difference(
        'oracles_lse', gathered.lse, masked.lse,
        rtol=c04.ORACLE_RTOL, atol=c04.ORACLE_ATOL
    ) == 0

    print(f'case={args.case} config={cfg} triton={triton.__version__} capability={cc}')
    result, compiled = forward(fixture, c04)
    torch.cuda.synchronize()
    o_err = c04.report_difference(
        'gluon_o', result.output, gathered.output,
        rtol=c04.O_RTOL, atol=c04.O_ATOL
    )
    lse_err = c04.report_difference(
        'gluon_lse', result.lse, gathered.lse,
        rtol=c04.LSE_RTOL, atol=c04.LSE_ATOL
    )
    print(f'num_regs={compiled.n_regs} num_spills={compiled.n_spills} '
          f'shared_bytes={compiled.metadata.shared}')
    if args.dump_ir:
        out_dir = Path(__file__).with_name('ir_dumps_k_prefetch') / args.case
        out_dir.mkdir(parents=True, exist_ok=True)
        for stage in ('ttgir', 'ptx'):
            if stage in compiled.asm:
                (out_dir / f'k_prefetch.{stage}').write_text(compiled.asm[stage])
        print(f'ir_dump={out_dir}')
    if o_err or lse_err:
        raise AssertionError('Gluon candidate not Oracle-equivalent')
    print('gluon_sparse_main_status=PASS')


if __name__ == '__main__':
    main()
