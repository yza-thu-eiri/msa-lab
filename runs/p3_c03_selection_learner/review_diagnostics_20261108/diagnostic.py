"""本次 Review 的定向证据脚本；仅调用现有 Kernel，不提供另一套实现。"""
from pathlib import Path
import sys

import torch
import triton

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'runs/p3_c03_selection_learner'))
sys.path.insert(0, str(ROOT / 'runs/p3_c03_index_blockmax_learner'))
import selection_experiment as s04
from index_blockmax_experiment import ExperimentCase, make_inputs, triton_index_blockmax
from msa_lab.reference.index_blockmax import causal_index_blockmax
from msa_lab.reference.selection import select_topk_blocks

print('device=', torch.cuda.get_device_name(), 'capability=', torch.cuda.get_device_capability(), flush=True)
print('review_source=', s04.__file__)

# 定向核对四轴 stride、非零起点，以及输出视图之外的保护区。
case = s04.CASES['tail']
b, n, g, nb, k = case.batch_size, case.sequence_length, case.num_kv_groups, case.num_blocks, case.k_sel
source = s04.make_midx(case)
input_backing = torch.full((2*b, 2*n, 2*g, 2*nb+1), -777.0, device='cuda')
midx = input_backing[::2, ::2, ::2, 1::2]
midx.copy_(source)
input_before = input_backing.clone()
ids_backing = torch.full((2*b, 2*n, 2*g, 2*k+1), -777, dtype=torch.int64, device='cuda')
ids = ids_backing[::2, ::2, ::2, 1::2]
count_backing = torch.full((2*b, 2*n, 2*g+1), -777, dtype=torch.int64, device='cuda')
counts = count_backing[::2, ::2, 1::2]
expected_ids, expected_counts = select_topk_blocks(midx, block_size=case.block_size, k=k)
s04.selection_kernel[(triton.cdiv(n, case.block_m), b*g)](
    midx, ids, counts, n, g, nb, case.block_size, k,
    *midx.stride(), *ids.stride(), *counts.stride(),
    BLOCK_M=case.block_m, BLOCK_NB=triton.next_power_of_2(nb),
    BLOCK_SEL=triton.next_power_of_2(k), num_warps=4,
)
torch.cuda.synchronize()
print('strided_midx=', midx.shape, midx.stride(), 'storage_offset=', midx.storage_offset())
print('strided_ids=', ids.shape, ids.stride(), 'storage_offset=', ids.storage_offset())
print('strided_count=', counts.shape, counts.stride(), 'storage_offset=', counts.storage_offset())
mismatch = (ids != expected_ids).any(-1) | (counts != expected_counts)
print('strided_mismatch_rows=', mismatch.sum().item())
ids_protection = torch.ones_like(ids_backing, dtype=torch.bool)
ids_protection[::2, ::2, ::2, 1::2] = False
count_protection = torch.ones_like(count_backing, dtype=torch.bool)
count_protection[::2, ::2, 1::2] = False
ids_guard_ok = bool((ids_backing[ids_protection] == -777).all())
count_guard_ok = bool((count_backing[count_protection] == -777).all())
input_unchanged = torch.equal(input_backing, input_before)
print('ids_guard_unchanged=', ids_guard_ok, 'count_guard_unchanged=', count_guard_ok, 'input_backing_unchanged=', input_unchanged)
assert not mismatch.any()
assert ids_guard_ok and count_guard_ok and input_unchanged

# 独立于 Selection 算法的跨 Index 精度比较；不改 dtype/容差/合同。
index_case = ExperimentCase('review_precision', 1, 1024, 4, 32, 64, 64, 8, 20261108)
q, key = make_inputs(index_case)
actual_midx = triton_index_blockmax(q, key, block_size=64, block_k=64)
p2_midx = causal_index_blockmax(q, key, block_size=64)
print('producer_dtype=', actual_midx.dtype, p2_midx.dtype)
finite = torch.isfinite(actual_midx) & torch.isfinite(p2_midx)
print('producer_max_finite_abs_error=', (actual_midx-p2_midx.float()).abs()[finite].max().item())
assert torch.equal(torch.isneginf(actual_midx), torch.isneginf(p2_midx))
assert not torch.isnan(actual_midx).any()
expected_a = select_topk_blocks(actual_midx, block_size=64, k=8)
expected_p = select_topk_blocks(p2_midx, block_size=64, k=8)
for label, scores, expected in [('s03_fp32', actual_midx, expected_a), ('p2_fp16', p2_midx, expected_p)]:
    selected, count = s04.triton_select_blocks(scores, block_size=64, k_sel=8)
    row_mismatch = (selected != expected[0]).any(-1) | (count != expected[1])
    print('same_midx_selection=', label, 'mismatch_rows=', row_mismatch.sum().item())
    assert not row_mismatch.any()
changed = (expected_a[0] != expected_p[0]).any(-1) | (expected_a[1] != expected_p[1])
print('cross_producer_changed_rows=', changed.sum().item(), 'total_rows=', changed.numel())
for b_id, q_id, g_id in changed.nonzero().tolist():
    a = actual_midx[b_id, q_id, g_id]
    p = p2_midx[b_id, q_id, g_id]
    print('precision_row=', (b_id, q_id, g_id), 's03_scores=', a.tolist(), 'p2_scores=', p.tolist(),
          's03_ids=', expected_a[0][b_id,q_id,g_id].tolist(), 'p2_ids=', expected_p[0][b_id,q_id,g_id].tolist())
print('diagnostics_passed=True', flush=True)
