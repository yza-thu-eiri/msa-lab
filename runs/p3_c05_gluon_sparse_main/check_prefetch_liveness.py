"""S04 narrow static SASS/liveness probe. No timing or profiler."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch
import triton

from sweep_prefetch_resources import make_fixture
from check_prefetch_pair import VARIANTS, check_pair


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True,
                   help="original sweep resources.csv")
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if triton.__version__ != "3.6.0" or not torch.cuda.is_available():
        raise RuntimeError("Triton 3.6.0 and CUDA required")
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("SM86 required")
    disasm = shutil.which("nvdisasm")
    if not disasm and Path("/usr/local/cuda/bin/nvdisasm").is_file():
        disasm = "/usr/local/cuda/bin/nvdisasm"
    with args.reference.open(newline="") as f:
        reference = {(r["case"], r["variant"]): r for r in csv.DictReader(f)}
    provenance = {
        "torch": torch.__version__, "triton": triton.__version__,
        "device": torch.cuda.get_device_name(), "nvdisasm": disasm,
        "reference_csv": str(args.reference),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "sources": {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                    for name, module in VARIANTS.items()},
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    if disasm:
        ver = subprocess.run([disasm, "--version"], capture_output=True, text=True)
        (out / "nvdisasm_version.txt").write_text(ver.stdout + ver.stderr)
    c04 = VARIANTS["high"]._c04_module()
    rows = []
    errors = 0
    with torch.no_grad():
        for n in (128, 130):
            case = f"n{n}_g8_k2_c2"
            fixture = make_fixture(c04, n, 8, 2, 2)
            gathered, masked = c04.make_oracles(fixture)
            errors += check_pair(c04, case + ".oracles", gathered, masked, oracle=True)
            for name in ("k_only", "kv"):
                stem = f"{case}_{name}"
                result, compiled = VARIANTS[name].forward(fixture, c04)
                torch.cuda.synchronize()
                errors += check_pair(c04, stem, result, gathered)
                cubin = compiled.asm["cubin"]
                sha = hashlib.sha256(cubin).hexdigest()
                target = out / (stem + ".cubin")
                target.write_bytes(cubin)
                old = reference[(case, name)]
                match = sha == old["cubin_sha256"]
                row = {"case": case, "variant": name, "regs": compiled.n_regs,
                       "spills": compiled.n_spills, "shared": compiled.metadata.shared,
                       "cubin_sha256": sha, "reference_match": match,
                       "nvdisasm_exit": None}
                if disasm:
                    with (out / (stem + ".sass")).open("w") as so, \
                         (out / (stem + ".nvdisasm.stderr")).open("w") as se:
                        proc = subprocess.run([disasm, "-g", "-lrm", "count", str(target)],
                                              stdout=so, stderr=se)
                    row["nvdisasm_exit"] = proc.returncode
                rows.append(row)
                (out / "summary.json").write_text(json.dumps(rows, indent=2))
                print(json.dumps(row), flush=True)
                errors += int(not match)
                errors += int(row["nvdisasm_exit"] != 0)
    if errors:
        raise RuntimeError(f"liveness probe incomplete: {errors} errors; inspect summary and logs")
    print("static_liveness_probe=PASS")


if __name__ == "__main__":
    main()
