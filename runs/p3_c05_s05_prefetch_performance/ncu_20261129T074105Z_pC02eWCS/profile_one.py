import hashlib
import json
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "runs/p3_c05_s05_prefetch_performance"))
from benchmark_prefetch import fixture_for, make_launcher, tensor_digest
import torch
import triton
from check_prefetch_pair import VARIANTS

case, variant, reference = sys.argv[1:4]
reference = Path(reference)
assert triton.__version__ == "3.6.0"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability() == (8, 6)
assert "A4000" in torch.cuda.get_device_name()
torch.backends.cuda.matmul.allow_tf32 = False
module = VARIANTS[variant]
c04 = VARIANTS["high"]._c04_module()
fixture, hist = fixture_for(c04, case, torch)
m = json.loads((reference / case / "manifest.json").read_text())
r = json.loads((reference / case / "resources.json").read_text())[variant]
assert m["status"] == "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
assert hist == m["count_histogram"]
hashes = {n: tensor_digest(getattr(fixture, n)) for n in
          ("q", "k", "v", "block_ids", "valid_count")}
assert hashes == m["input_sha256"], "input identity mismatch"
assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == r["source_sha256"]
print(json.dumps(dict(case=case, variant=variant, input_sha256=hashes, count_histogram=hist)), flush=True)
with torch.no_grad():
    o = torch.empty_like(fixture.q)
    lse = torch.empty(fixture.q.shape[:-1], device=fixture.q.device, dtype=torch.float32)
    launch, grid = make_launcher(module, variant, fixture, o, lse)
    assert list(grid) == r["grid"]
    compiled = launch()
    torch.cuda.synchronize()
    digest = hashlib.sha256(compiled.asm["cubin"]).hexdigest()
    assert digest == r["cubin_sha256"], "Cubin identity mismatch"
    assert int(compiled.n_regs) == r["registers_per_thread"]
    assert int(compiled.n_spills) == r["spills"]
    assert int(compiled.metadata.shared) == r["shared_bytes"]
    print(json.dumps(dict(cubin_sha256=digest, reference_match=True)), flush=True)
    for _ in range(9):
        launch()
    torch.cuda.synchronize()
    o.fill_(float("nan")); lse.fill_(float("nan"))
    # 仅第11次匹配的 kernel 由 NCU 采集。
    compiled = launch()
    torch.cuda.synchronize()
    assert hashlib.sha256(compiled.asm["cubin"]).hexdigest() == digest
    assert bool(torch.isfinite(o).all()) and bool(torch.isfinite(lse).all())
    print("profile_target_completed=True", flush=True)
