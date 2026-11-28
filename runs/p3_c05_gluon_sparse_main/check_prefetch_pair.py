"""S04 三版本正确性对照；不运行 benchmark 或 profiler。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import hashlib

import torch
import triton

import sparse_main_gluon_q_hoisted as high
import sparse_main_gluon_k_prefetch as k_only
import sparse_main_gluon_kv_prefetch as kv

VARIANTS = {"high": high, "k_only": k_only, "kv": kv}


def make_fixture(case, c04):
    device = torch.device("cuda")
    if case in c04.FIXTURE_CONFIGS:
        return c04.make_fixed_fixture(c04.FIXTURE_CONFIGS[case], device=device)

    # 复用冻结 fixture 的 Q/K/V 生成器，仅在本脚本替换 metadata。
    # N=130 有九个数学块，最后一个块只有两个 token。
    cfg2 = replace(c04.FIXTURE_CONFIGS["n256"], name="n130k8", sequence_length=130)
    fixture = c04.make_fixed_fixture(cfg2, device=device)
    cfg = replace(cfg2, k_sel=8)
    ids = torch.full((cfg.batch_size, cfg.sequence_length, cfg.num_kv_heads,
                      cfg.k_sel), -1, dtype=torch.int64)
    counts = torch.empty(ids.shape[:-1], dtype=torch.int64)
    for b in range(cfg.batch_size):
        for q in range(cfg.sequence_length):
            local = q // cfg.block_size
            count = min(local + 1, cfg.k_sel)
            for h in range(cfg.num_kv_heads):
                # 历史块循环取样，排序后附加 local；不重复、不含未来块。
                remote = sorted((q + h + b + j) % local
                                for j in range(count - 1))
                row = remote + [local]
                ids[b, q, h, :count] = torch.tensor(row, dtype=torch.int64)
                counts[b, q, h] = count
    return replace(fixture, config=cfg, block_ids=ids.to(device),
                   valid_count=counts.to(device))


def check_pair(c04, label, a, b, oracle=False):
    errors = 0
    for field in ("output", "lse"):
        x, y = getattr(a, field), getattr(b, field)
        assert x is not None and y is not None
        if x.shape != y.shape:
            raise AssertionError(f"{label}.{field}: shape mismatch")
        if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
            raise AssertionError(f"{label}.{field}: nonfinite values")
        if oracle:
            rtol, atol = c04.ORACLE_RTOL, c04.ORACLE_ATOL
        elif field == "output":
            rtol, atol = c04.O_RTOL, c04.O_ATOL
        else:
            rtol, atol = c04.LSE_RTOL, c04.LSE_ATOL
        print(f"{label}.{field}_exact_equal={torch.equal(x, y)}")
        errors += c04.report_difference(f"{label}.{field}", x, y,
                                        rtol=rtol, atol=atol)
    return errors


@torch.no_grad()
def run_case(case, c04):
    fixture = make_fixture(case, c04)
    c04.validate_sparse_main_inputs(fixture.q, fixture.k, fixture.v,
                                    fixture.block_ids, fixture.valid_count,
                                    block_size=fixture.block_size)
    unique, hist = torch.unique(fixture.valid_count, return_counts=True)
    coverage = dict(zip(unique.tolist(), hist.tolist()))
    expected = set(range(1, 9)) if case == "n130k8" else {1, 2}
    if set(coverage) != expected:
        raise AssertionError(f"unexpected count coverage: {coverage}")
    print(f"\ncase={case} config={fixture.config}")
    print(f"valid_count_histogram={coverage}")
    for name in ("q", "k", "v", "block_ids", "valid_count"):
        t = getattr(fixture, name)
        digest = hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()
        print(f"input_{name}_sha256={digest}")
    gathered, masked = c04.make_oracles(fixture)
    errors = check_pair(c04, "gathered_vs_masked", gathered, masked, oracle=True)
    results = {}
    for label, module in VARIANTS.items():
        result, compiled = module.forward(fixture, c04)
        torch.cuda.synchronize()
        results[label] = result
        print(f"{label} num_regs={compiled.n_regs} num_spills={compiled.n_spills} "
              f"shared_bytes={compiled.metadata.shared}")
        errors += check_pair(c04, f"{label}_vs_gathered", result, gathered)
    for a, b in combinations(results, 2):
        errors += check_pair(c04, f"{a}_vs_{b}", results[a], results[b])
    if errors:
        raise AssertionError(f"{case}: {errors} mismatches across comparisons")
    print(f"case={case} status=PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["n34", "n256", "n130k8", "all"],
                        default="all")
    args = parser.parse_args()
    if triton.__version__ != "3.6.0" or not torch.cuda.is_available():
        raise RuntimeError("Triton 3.6.0 and CUDA required")
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("SM86 required")
    print(f"torch={torch.__version__} triton={triton.__version__} "
          f"device={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}")
    for label, module in VARIANTS.items():
        print(f"{label}_source_sha256={hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}")
    c04 = high._c04_module()
    for case in ("n34", "n256", "n130k8") if args.case == "all" else (args.case,):
        run_case(case, c04)
    print("prefetch_pair_correctness=PASS")


if __name__ == "__main__":
    main()
