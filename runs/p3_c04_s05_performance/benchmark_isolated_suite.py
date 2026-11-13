"""Launch three truly independent Python GPU processes; no mixed-object timing.

The parent process does not import torch or initialize CUDA. Each child
allocates its own inputs/Graph, warms its own workload and saves raw samples.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


OBJECTS = ("main", "dense", "joint")


def run(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    child_path = Path(__file__).resolve().with_name("benchmark_isolated.py")
    status: dict[str, object] = {
        "case": "n4096_isolated",
        "objects": list(OBJECTS),
        "child_processes": [],
        "status": "IN_PROGRESS",
    }
    statuses = status["child_processes"]
    assert isinstance(statuses, list)
    try:
        for idx, name in enumerate(OBJECTS):
            cmd = [
                sys.executable,
                "-u",
                str(child_path),
                "--case", "n4096_isolated",
                "--object", name,
                "--output-dir", str(out / name),
                "--prewarm-seconds", str(args.prewarm_seconds),
                "--rounds", str(args.rounds),
                "--samples", str(args.samples),
                "--replays-per-sample", str(args.replays_per_sample),
                "--round-warmup", str(args.round_warmup),
                "--capture-warmup", str(args.capture_warmup),
            ]
            print(f"isolated_process_start={idx + 1}/{len(OBJECTS)},object={name}",
                  flush=True)
            # No shell; inherit stdout/stderr so the outer tee stores all progress.
            child = subprocess.run(cmd, check=False)
            child_status = {
                "object": name,
                "command": cmd,
                "child_returncode": child.returncode,
                "status": "PASS" if child.returncode == 0 else "FAIL",
            }
            statuses.append(child_status)
            (out / "child_exit_codes.json").write_text(
                json.dumps(status, indent=2) + "\n", encoding="utf-8"
            )
            if child.returncode != 0:
                # Preserve child failure semantics (e.g. SIGSEGV -11 -> exit 139).
                print(f"isolated_process_failed={name},returncode={child.returncode}",
                      flush=True)
                raise SystemExit(
                    child.returncode if child.returncode > 0 else 128 - child.returncode
                )
            print(f"isolated_process_complete={idx + 1}/{len(OBJECTS)},"
                  f"object={name}", flush=True)

        summaries = {}
        correctness = {}
        for name in OBJECTS:
            d = out / name
            summaries[name] = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            correctness[name] = json.loads((d / "correctness.json").read_text(encoding="utf-8"))
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            if m.get("status") != "EXECUTION_PASS_PERFORMANCE_UNREVIEWED":
                raise RuntimeError(f"unexpected manifest status for {name}")
            if summaries[name]["sample_count"] != args.rounds * args.samples:
                raise RuntimeError(f"raw count mismatch for {name}")

        write = lambda p, v: p.write_text(
            json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        write(out / "summary.json", {
            "objects": summaries,
            "descriptive_only_cross_process_ratios": {
                "dense_over_main": (
                    summaries["dense"]["median_amortized_gpu_us"]
                    / summaries["main"]["median_amortized_gpu_us"]
                ),
                "dense_over_joint": (
                    summaries["dense"]["median_amortized_gpu_us"]
                    / summaries["joint"]["median_amortized_gpu_us"]
                ),
            },
            "comparison_limit": (
                "different processes; clocks/cache may differ; "
                "do not infer a precise causal speedup from pooled medians"
            ),
        })
        write(out / "correctness.json", correctness)
        write(out / "manifest.json", {
            "case": "n4096_isolated",
            "status": "EXECUTION_PASS_PERFORMANCE_UNREVIEWED",
            "isolation": "three independent sequential Python processes; own CUDA contexts",
            "objects": list(OBJECTS),
            "metric": "amortized GPU Event time per repeated single-call Graph replay",
            "cache": "hot_same_addresses",
            "raw_data_paths": [f"{name}/raw_samples.csv" for name in OBJECTS],
            "child_exit_codes_path": "child_exit_codes.json",
            "no_automatic_performance_gate": True,
        })
        status["status"] = "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
        write(out / "child_exit_codes.json", status)
        print("isolated_suite_status=PASS,processes=3,"
              f"samples_per_object={args.rounds * args.samples}", flush=True)
    except BaseException:
        status["status"] = "FAIL_OR_INCOMPLETE"
        (out / "child_exit_codes.json").write_text(
            json.dumps(status, indent=2) + "\n", encoding="utf-8"
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["n4096_isolated"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prewarm-seconds", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--replays-per-sample", type=int, default=10)
    parser.add_argument("--round-warmup", type=int, default=10)
    parser.add_argument("--capture-warmup", type=int, default=5)
    args = parser.parse_args()
    if args.prewarm_seconds <= 0:
        parser.error("--prewarm-seconds must be >0")
    for name in ("rounds", "samples", "replays_per_sample", "round_warmup", "capture_warmup"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be >0")
    return args


if __name__ == "__main__":
    run(parse_args())
