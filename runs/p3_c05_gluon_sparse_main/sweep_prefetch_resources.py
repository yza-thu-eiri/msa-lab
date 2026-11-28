"""S04: compile-resource controls; no timing, no profiler, no kernel changes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
import triton

from check_prefetch_pair import VARIANTS, check_pair


# N, G, Ksel, maximum valid_count. Hkv=4, B=1, D=64, block=16.
CASES = (
    [(n, 8, 2, 2) for n in (128, 130, 136, 144, 254, 256, 258)]
    + [(n, 2, 2, 2) for n in (130, 256)]
    + [(n, 8, 8, cap) for n in (130, 256) for cap in (2, 8)]
)


def digest(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def tensor_hash(t):
    return digest(t.detach().cpu().contiguous().numpy().tobytes())


def make_fixture(c04, n, group, ksel, cap):
    cfg = replace(c04.FIXTURE_CONFIGS["n256"], sequence_length=n,
                  num_query_heads=4 * group, num_kv_heads=4, k_sel=2)
    base = c04.make_fixed_fixture(cfg, device=torch.device("cuda"))
    if ksel == 2 and cap == 2:
        return base

    # Preserve exact Q/K/V. Padding-only control preserves actual support too.
    ids = torch.full((*base.block_ids.shape[:-1], ksel), -1, dtype=torch.int64)
    counts = base.valid_count.cpu().clone()
    if cap == 2:
        ids[..., :2] = base.block_ids.cpu()
    else:
        for b in range(cfg.batch_size):
            for q in range(n):
                local = q // cfg.block_size
                count = min(local + 1, cap)
                for h in range(cfg.num_kv_heads):
                    remote = sorted((q + h + b + j) % local
                                    for j in range(count - 1))
                    ids[b, q, h, :count] = torch.tensor(remote + [local])
                    counts[b, q, h] = count
    return replace(base, config=replace(cfg, k_sel=ksel),
                   block_ids=ids.to(base.q.device),
                   valid_count=counts.to(base.q.device))


@torch.no_grad()
def run_case(c04, case, out, writer, csv_file):
    n, group, ksel, cap = case
    label = f"n{n}_g{group}_k{ksel}_c{cap}"
    fixture = make_fixture(c04, *case)
    c04.validate_sparse_main_inputs(fixture.q, fixture.k, fixture.v,
                                    fixture.block_ids, fixture.valid_count,
                                    block_size=fixture.block_size)
    unique, hist = torch.unique(fixture.valid_count, return_counts=True)
    coverage = dict(zip(unique.tolist(), hist.tolist()))
    assert set(coverage) == set(range(1, cap + 1)), coverage
    names = ("q", "k", "v", "block_ids", "valid_count")
    inputs = {name: getattr(fixture, name) for name in names}
    evidence = {
        "case": label, "config": repr(fixture.config),
        "count_histogram": coverage,
        "inputs": {name: {"shape": list(t.shape), "stride": list(t.stride()),
                          "sha256": tensor_hash(t)} for name, t in inputs.items()},
    }
    print(f"\nCASE {label} {evidence}", flush=True)
    case_dir = out / label
    case_dir.mkdir()
    (case_dir / "inputs.json").write_text(json.dumps(evidence, indent=2))
    gathered, masked = c04.make_oracles(fixture)
    errors = check_pair(c04, "gathered_vs_masked", gathered, masked, oracle=True)
    baseline = None
    for name, module in VARIANTS.items():
        result, compiled = module.forward(fixture, c04)
        torch.cuda.synchronize()
        mismatch = check_pair(c04, f"{name}_vs_gathered", result, gathered)
        errors += mismatch
        if baseline is None:
            baseline = result
        parity = check_pair(c04, f"{name}_vs_high", result, baseline)
        errors += parity
        row = {"case": label, "n": n, "group": group, "ksel": ksel,
               "count_cap": cap, "variant": name, "regs": compiled.n_regs,
               "spills": compiled.n_spills, "shared": compiled.metadata.shared,
               "oracle_mismatch": mismatch, "high_mismatch": parity,
               "high_o_exact": torch.equal(result.output, baseline.output),
               "high_lse_exact": torch.equal(result.lse, baseline.lse)}
        for stage in ("ttgir", "ptx", "cubin"):
            asm = compiled.asm.get(stage)
            row[f"{stage}_sha256"] = digest(asm) if asm is not None else ""
            if asm is not None and stage != "cubin":
                (case_dir / f"{name}.{stage}").write_text(asm)
        writer.writerow(row)
        csv_file.flush()
        print("RESOURCE", json.dumps(row), flush=True)
    if errors:
        raise AssertionError(f"{label}: {errors} mismatches")
    print(f"CASE {label} PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if triton.__version__ != "3.6.0" or not torch.cuda.is_available():
        raise RuntimeError("Triton 3.6.0 and CUDA required")
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("SM86 required")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    c04 = VARIANTS["high"]._c04_module()
    provenance = {"torch": torch.__version__, "triton": triton.__version__,
                  "device": torch.cuda.get_device_name(),
                  "sources": {name: digest(Path(module.__file__).read_bytes())
                              for name, module in VARIANTS.items()}}
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    fields = ("case", "n", "group", "ksel", "count_cap", "variant",
              "regs", "spills", "shared", "oracle_mismatch", "high_mismatch",
              "high_o_exact", "high_lse_exact", "ttgir_sha256", "ptx_sha256",
              "cubin_sha256")
    with (args.out_dir / "resources.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in CASES:
            run_case(c04, case, args.out_dir, writer, f)
    print(f"resource_sweep=PASS cases={len(CASES)}")


if __name__ == "__main__":
    main()
