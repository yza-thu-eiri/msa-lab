"""三版 matched hot timing；复用 S03 计时工具与 S04 fixture，不改 Kernel。"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in ("p3_c05_s03_reuse_performance", "p3_c05_gluon_sparse_main",
                  "p3_c04_s05_performance"):
    sys.path.insert(0, str(ROOT / "runs" / directory))

from benchmark_reuse import (write_json, tensor_digest, make_launcher, spot_oracle,
                             check_output, gpu_state, capture, prewarm,
                             event_sample, distribution)

# N, group, Ksel, cap；cap 是实际 count 的上限，不是每个 CTA 的 count。
CASES = {
    "n256_c1": (256, 8, 8, 1),
    "n256_c2": (256, 8, 8, 2),
    "n256_c8": (256, 8, 8, 8),
    "n130_c8": (130, 8, 8, 8),
    "n4096_c2": (4096, 8, 8, 2),
    "n4096_c8": (4096, 8, 8, 8),
}
NAMES = ("high", "k_only", "kv")
# 每轮正序+反序；三轮每个 variant 在六个位置各出现一次。
ORDERS = (
    ("high", "k_only", "kv", "kv", "k_only", "high"),
    ("k_only", "kv", "high", "high", "kv", "k_only"),
    ("kv", "high", "k_only", "k_only", "high", "kv"),
)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--warmup-seconds", type=float, default=2.0)
    p.add_argument("--capture-warmup", type=int, default=10)
    a = p.parse_args()
    if (min(a.samples, a.replays, a.capture_warmup) <= 0
            or not math.isfinite(a.warmup_seconds) or a.warmup_seconds <= 0):
        p.error("测量参数必须为有限正值")
    if len(set(a.cases)) != len(a.cases):
        p.error("不重复 case")
    if not a.plan_only and a.out_dir is None:
        p.error("需要 --out-dir")
    return a


def fixture_for(c04, case, torch):
    from sweep_prefetch_resources import make_fixture
    # 复用原 fixture 生成逻辑。cap=1 在 Ksel=8 下仅保留 local block。
    fixture = make_fixture(c04, *CASES[case])
    c04.validate_sparse_main_inputs(fixture.q, fixture.k, fixture.v,
                                    fixture.block_ids, fixture.valid_count,
                                    block_size=fixture.block_size)
    hist = torch.bincount(fixture.valid_count.flatten()).cpu().tolist()
    if hist[0] or any(x == 0 for x in hist[1:]) or len(hist) != CASES[case][-1] + 1:
        raise AssertionError(f"意外 count histogram: {hist}")
    return fixture, hist


def run_case(args, case, out, c04, variants, torch, cudart, eviction):
    import hashlib
    out.mkdir()
    fixture, hist = fixture_for(c04, case, torch)
    o = torch.empty_like(fixture.q)
    lse = torch.empty(fixture.q.shape[:-1], device=fixture.q.device, dtype=torch.float32)
    manifest = {
        "case": case, "fixture": asdict(fixture.config), "count_histogram": hist,
        "logical_block_iterations": int(fixture.valid_count.sum().item()),
        "cross_iteration_opportunities": int((fixture.valid_count-1).sum().item()),
        "input_sha256": {n: tensor_digest(getattr(fixture, n)) for n in
                         ("q", "k", "v", "block_ids", "valid_count")},
        "addresses": {n: getattr(fixture, n).data_ptr() for n in
                      ("q", "k", "v", "block_ids", "valid_count")} |
                     {"o": o.data_ptr(), "lse": lse.data_ptr()},
        "status": "STARTED",
    }
    write_json(out / "manifest.json", manifest)
    print("CASE", case, manifest, flush=True)
    full, rows = None, []
    if fixture.config.sequence_length <= 256:
        full, masked = c04.make_oracles(fixture)
        for field in ("output", "lse"):
            if c04.report_difference("oracles_" + field, getattr(full, field),
                                     getattr(masked, field), rtol=c04.ORACLE_RTOL,
                                     atol=c04.ORACLE_ATOL):
                raise AssertionError("冻结双 Oracle 不一致")
        del masked
    else:
        rows = spot_oracle(fixture, torch)
    graphs, resources, correctness, outputs = {}, {}, {}, {}
    for name in NAMES:
        module = variants[name]
        launch, grid = make_launcher(module, name, fixture, o, lse)
        o.fill_(float("nan")); lse.fill_(float("nan"))
        compiled = launch()
        torch.cuda.synchronize()
        correctness[name] = {"direct": check_output(name+"_direct", fixture, o, lse,
                                                     c04, torch, full, rows)}
        direct_o, direct_l = o.clone(), lse.clone()
        resources[name] = {
            "grid": grid, "registers_per_thread": int(compiled.n_regs),
            "spills": int(compiled.n_spills), "shared_bytes": int(compiled.metadata.shared),
            "source": str(Path(module.__file__).relative_to(ROOT)),
            "source_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            "cubin_sha256": hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
        }
        for stage in ("ttgir", "ptx"):
            if stage in compiled.asm:
                (out / f"{name}.{stage}").write_text(compiled.asm[stage])
        graph, nodes = capture(launch, args, torch, cudart)
        resources[name]["graph_nodes"] = nodes
        o.fill_(float("nan")); lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        correctness[name]["graph"] = check_output(name+"_graph", fixture, o, lse,
                                                   c04, torch, full, rows)
        for field, actual, expected, rt, at in (
            ("o", o, direct_o, c04.O_RTOL, c04.O_ATOL),
            ("lse", lse, direct_l, c04.LSE_RTOL, c04.LSE_ATOL)):
            if c04.report_difference(name+"_graph_vs_direct_"+field, actual, expected,
                                     rtol=rt, atol=at):
                raise AssertionError("graph/direct parity mismatch")
        outputs[name] = (o.clone(), lse.clone())
        graphs[name] = graph
        write_json(out / "resources.json", resources)
        write_json(out / "correctness.json", correctness)
    for name in NAMES[1:]:
        correctness[name]["high_parity"] = {}
        for field, idx, rt, at in (("o", 0, c04.O_RTOL, c04.O_ATOL),
                                   ("lse", 1, c04.LSE_RTOL, c04.LSE_ATOL)):
            actual, expected = outputs[name][idx], outputs["high"][idx]
            mismatch = c04.report_difference(name+"_vs_high_"+field, actual, expected,
                                             rtol=rt, atol=at)
            correctness[name]["high_parity"][field] = {
                "mismatch": mismatch, "exact": bool(torch.equal(actual, expected))}
            if mismatch:
                raise AssertionError("variant full parity mismatch")
    write_json(out / "correctness.json", correctness)
    del outputs, full, rows, direct_o, direct_l
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(); end.record(); end.synchronize()
    blocks, cycles = [], []
    with (out / "samples.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cycle", "block", "variant", "sample",
                                               "replays", "us_per_replay"])
        writer.writeheader()
        for cycle, order in enumerate(ORDERS, 1):
            records = []
            for block, name in enumerate(order, 1):
                eviction.launch()
                torch.cuda.synchronize()
                before = gpu_state()
                warm = prewarm(graphs[name], args.warmup_seconds, torch)
                vals = []
                for sample in range(1, args.samples+1):
                    us = event_sample(graphs[name], args.replays, start, end)
                    writer.writerow(dict(cycle=cycle, block=block, variant=name,
                                         sample=sample, replays=args.replays, us_per_replay=us))
                    f.flush()
                    if not math.isfinite(us) or us <= 0:
                        raise RuntimeError(f"invalid measurement {us}")
                    vals.append(us)
                rec = dict(cycle=cycle, block=block, variant=name, warmup_replays=warm,
                           gpu_before_warmup=before, gpu_after_samples=gpu_state(),
                           **distribution(vals))
                blocks.append(rec); records.append(rec)
                write_json(out / "blocks.json", blocks)
                print(case, rec, flush=True)
            med = {name: [r["median_us"] for r in records if r["variant"] == name]
                   for name in NAMES}
            avg = {name: statistics.mean(med[name]) for name in NAMES}
            cycles.append({"cycle": cycle, "order": order, "block_medians_us": med,
                           "mean_of_medians_us": avg,
                           "relative_to_high": {n: avg[n]/avg["high"] for n in NAMES},
                           "within_cycle_drift_pct": {n: 100*(med[n][1]/med[n][0]-1)
                                                      for n in NAMES}})
            write_json(out / "cycles.json", cycles)
    manifest["status"] = "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
    write_json(out / "manifest.json", manifest)
    means = {n: statistics.mean(c["mean_of_medians_us"][n] for c in cycles) for n in NAMES}
    return [{"case": case, "variant": n, "mean_block_median_us": means[n],
             "relative_to_high": means[n]/means["high"],
             "registers_per_thread": resources[n]["registers_per_thread"],
             "spills": resources[n]["spills"], "shared_bytes": resources[n]["shared_bytes"],
             "count_histogram": str(hist), "cubin_sha256": resources[n]["cubin_sha256"]}
            for n in NAMES]


def main():
    args = parse()
    print({"cases": {n: CASES[n] for n in args.cases}, "orders": ORDERS,
           "samples": args.samples, "replays": args.replays,
           "warmup_seconds": args.warmup_seconds}, flush=True)
    if args.plan_only:
        return
    import torch
    import triton
    import cuda.bindings.runtime as cudart
    from check_prefetch_pair import VARIANTS
    from cache_control import allocate_eviction_state
    if (triton.__version__ != "3.6.0" or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (8, 6)
            or "A4000" not in torch.cuda.get_device_name()):
        raise RuntimeError("要求 Triton 3.6.0、单个 RTX A4000/SM86")
    torch.backends.cuda.matmul.allow_tf32 = False
    c04 = VARIANTS["high"]._c04_module()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("拒绝覆盖已有 run")
    manifest = {"status": "STARTED", "metric": "hot same-address amortized GPU Event us per single-call graph replay",
                "scope": "legal count>=1; exploratory until S04 boundary closure and S05 review",
                "args": vars(args), "torch": torch.__version__, "triton": triton.__version__,
                "device": torch.cuda.get_device_name(), "gpu_before": gpu_state(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    write_json(out / "manifest.json", manifest)
    eviction = allocate_eviction_state(torch.device("cuda:0"), requested_l2_bytes=0, multiplier=4.0)
    eviction.launch(); torch.cuda.synchronize()
    manifest["eviction"] = dict(l2_bytes=eviction.l2_bytes,
                                buffer_bytes=eviction.buffer_bytes, label=eviction.label)
    write_json(out / "manifest.json", manifest)
    with torch.no_grad(), (out / "summary.csv").open("x", newline="") as f:
        writer = None
        for case in args.cases:
            results = run_case(args, case, out / case, c04, VARIANTS, torch, cudart, eviction)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(results[0]))
                writer.writeheader()
            writer.writerows(results); f.flush()
    manifest.update(status="EXECUTION_PASS_PERFORMANCE_UNREVIEWED", gpu_after=gpu_state())
    write_json(out / "manifest.json", manifest)
    print(manifest["status"], flush=True)


if __name__ == "__main__":
    main()
