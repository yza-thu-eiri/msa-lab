import csv
import hashlib
import json
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(
    0, str(root / "runs/p3_c05_gluon_sparse_main")
)

import torch
import triton
from check_prefetch_pair import VARIANTS
from sweep_prefetch_resources import make_fixture

variant = sys.argv[1]
reference = Path(sys.argv[2])

assert triton.__version__ == "3.6.0"
assert torch.cuda.get_device_capability() == (8, 6)

module = VARIANTS[variant]
c04 = VARIANTS["high"]._c04_module()
fixture = make_fixture(c04, 256, 8, 8, 8)

def sha(data):
    return hashlib.sha256(data).hexdigest()

case = "n256_g8_k8_c8"

old_inputs = json.loads(
    (reference / case / "inputs.json").read_text()
)

for name in ("q", "k", "v", "block_ids", "valid_count"):
    tensor = getattr(fixture, name)
    digest = sha(
        tensor.cpu().contiguous().numpy().tobytes()
    )
    print(f"{name}_sha256={digest}", flush=True)
    assert digest == old_inputs["inputs"][name]["sha256"]

old_sources = json.loads(
    (reference / "provenance.json").read_text()
)["sources"]

assert sha(Path(module.__file__).read_bytes()) == old_sources[variant]

with (reference / "resources.csv").open() as f:
    old = next(
        row for row in csv.DictReader(f)
        if row["case"] == case
        and row["variant"] == variant
    )

with torch.no_grad():
    # 第一次 launch：编译与身份核验，NCU 跳过
    result, compiled = module.forward(fixture, c04)
    torch.cuda.synchronize()

    digest = sha(compiled.asm["cubin"])
    print(f"variant={variant}", flush=True)
    print(f"cubin_sha256={digest}", flush=True)
    print(f"reference_sha256={old['cubin_sha256']}", flush=True)
    print(f"registers={compiled.n_regs}", flush=True)
    print(f"spills={compiled.n_spills}", flush=True)

    assert digest == old["cubin_sha256"]
    print("reference_match=True", flush=True)

    # 第二次 launch：NCU 正式采集
    result, compiled = module.forward(fixture, c04)
    torch.cuda.synchronize()

    assert sha(compiled.asm["cubin"]) == digest
    print("profile_target_completed=True", flush=True)
