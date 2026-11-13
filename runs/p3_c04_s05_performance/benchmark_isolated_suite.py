"""One N/Ksel configuration per invocation; one independent Python process per object.

No automatic repetitions or scaling sweep. The parent never imports torch.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


AVAILABLE_OBJECTS = ("index", "selection", "main", "joint", "dense")
DEFAULT_OBJECTS = ("main", "dense", "joint")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if args.plan_only:
        print(json.dumps({
            "plan_only": True, "n": args.n, "k_sel": args.k_sel,
            "objects": args.objects.split(","), "smoke_only": args.smoke_only,
            "prewarm_seconds": 0 if args.smoke_only else args.prewarm_seconds,
            "automatic_repeats": False,
        }, sort_keys=True), flush=True)
        return
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    child_py = Path(__file__).resolve().with_name("benchmark_isolated.py")
    chosen = args.objects.split(",")
    state: dict[str, object] = {
        "n": args.n,
        "k_sel": args.k_sel,
        "objects": chosen,
        "smoke_only": args.smoke_only,
        "child_processes": [],
        "status": "IN_PROGRESS",
    }
    results = state["child_processes"]
    assert isinstance(results, list)
    try:
        for i, obj in enumerate(chosen):
            cmd = [
                sys.executable, "-u", str(child_py),
                "--object", obj,
                "--n", str(args.n),
                "--k-sel", str(args.k_sel),
                "--output-dir", str(out / obj),
                "--prewarm-seconds", str(args.prewarm_seconds),
                "--rounds", str(args.rounds),
                "--samples", str(args.samples),
                "--replays-per-sample", str(args.replays_per_sample),
                "--round-warmup", str(args.round_warmup),
                "--capture-warmup", str(args.capture_warmup),
            ]
            if args.smoke_only:
                cmd.append("--smoke-only")
            print(
                f"object_start={i+1}/{len(chosen)},object={obj},n={args.n},"
                f"k_sel={args.k_sel},smoke={int(args.smoke_only)}", flush=True
            )
            child = subprocess.run(cmd, check=False)
            results.append({
                "object": obj,
                "command": cmd,
                "returncode": child.returncode,
                "status": "PASS" if child.returncode == 0 else "FAIL",
            })
            write_json(out / "child_exit_codes.json", state)
            if child.returncode != 0:
                # Map negative POSIX signal return to conventional shell status.
                raise SystemExit(
                    child.returncode if child.returncode > 0 else 128 - child.returncode
                )
            print(f"object_complete={i+1}/{len(chosen)},object={obj}", flush=True)

        correctness = {}
        manifests = {}
        summary = {}
        for obj in chosen:
            folder = out / obj
            correctness[obj] = json.loads((folder / "correctness.json").read_text(encoding="utf-8"))
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            wanted = (
                "SMOKE_PASS_PERFORMANCE_UNREVIEWED" if args.smoke_only
                else "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
            )
            if manifest.get("status") != wanted:
                raise RuntimeError(f"{obj}: unexpected status {manifest.get('status')}")
            if manifest["case"]["sequence_length"] != args.n or manifest["case"]["k_sel"] != args.k_sel:
                raise RuntimeError(f"{obj}: geometry mismatch")
            manifests[obj] = {
                "status": manifest["status"],
                "graph": manifest["graph"],
                "resource_smoke": manifest.get("resource_smoke"),
            }
            if not args.smoke_only:
                record = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                if record.get("sample_count") != args.rounds * args.samples:
                    raise RuntimeError(f"{obj}: sample count mismatch")
                summary[obj] = record

        write_json(out / "correctness.json", correctness)
        write_json(out / "manifest.json", {
            "n": args.n,
            "k_sel": args.k_sel,
            "status": ("SMOKE_PASS_PERFORMANCE_UNREVIEWED" if args.smoke_only
                       else "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"),
            "objects": chosen,
            "isolation": "one sequential Python process and CUDA context per object",
            "child_manifests": manifests,
            "measurement": "hot repeated single-call Graph, GPU Event amortized us",
            "automatic_retry": False,
            "automatic_cross_run_repetition": False,
            "automatic_configuration_sweep": False,
            "automatic_performance_gate": False,
        })
        if not args.smoke_only:
            report: dict[str, object] = {
                "n": args.n, "k_sel": args.k_sel,
                "objects": summary,
                "note": "Cross-process medians are descriptive; small differences may be noise.",
            }
            if "dense" in summary:
                dense = summary["dense"]["median_amortized_gpu_us"]
                report["descriptive_ratios"] = {
                    f"dense_over_{obj}": dense / summary[obj]["median_amortized_gpu_us"]
                    for obj in ("main", "joint") if obj in summary
                }
            write_json(out / "summary.json", report)
        state["status"] = (
            "SMOKE_PASS_PERFORMANCE_UNREVIEWED" if args.smoke_only
            else "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
        )
        write_json(out / "child_exit_codes.json", state)
        print(f"suite_status=PASS,n={args.n},k_sel={args.k_sel},"
              f"objects={len(chosen)},smoke={int(args.smoke_only)}", flush=True)
    except BaseException:
        state["status"] = "FAIL_OR_INCOMPLETE"
        write_json(out / "child_exit_codes.json", state)
        raise


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("isolated", "n4096_isolated"), required=True)
    p.add_argument("--n", type=int, choices=(1024, 4096, 8192), default=4096)
    p.add_argument("--k-sel", type=int, choices=(8, 32), default=8)
    p.add_argument(
        "--objects", default=",".join(DEFAULT_OBJECTS),
        help="comma-separated subset of index,selection,main,joint,dense",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--plan-only", action="store_true", help="Validate and print plan without CUDA or files")
    p.add_argument(
        "--acknowledge-large-n", action="store_true",
        help="Allow N8192 timing only after separate smoke evidence has been reviewed",
    )
    p.add_argument("--prewarm-seconds", type=float, default=10.0)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--replays-per-sample", type=int, default=10)
    p.add_argument("--round-warmup", type=int, default=10)
    p.add_argument("--capture-warmup", type=int, default=5)
    args = p.parse_args()
    chosen = args.objects.split(",")
    if not chosen or len(set(chosen)) != len(chosen) or any(obj not in AVAILABLE_OBJECTS for obj in chosen):
        p.error("--objects must contain distinct known objects, separated by commas")
    if args.n == 8192 and not args.smoke_only and not args.acknowledge_large_n:
        p.error("N8192 requires --smoke-only first; timing needs --acknowledge-large-n after review")
    if args.prewarm_seconds <= 0:
        p.error("--prewarm-seconds must be positive")
    for name in ("rounds", "samples", "replays_per_sample", "round_warmup", "capture_warmup"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
