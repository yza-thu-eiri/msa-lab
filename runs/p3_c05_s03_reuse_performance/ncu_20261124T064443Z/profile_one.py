import sys
import importlib
import torch
from pathlib import Path

root = Path.cwd()
for folder in (
    "p3_c05_s03_reuse_performance",
    "p3_c05_gluon_sparse_main",
    "p3_c04_sparse_main_learner",
):
    sys.path.insert(0, str(root / "runs" / folder))

import benchmark_reuse as bench
import sparse_main_experiment as c04

case, variant = sys.argv[1:3]
device = torch.device("cuda:0")

fixture = bench.make_fixture(case, device, c04, torch)
module = importlib.import_module("sparse_main_gluon_" + variant)

o = torch.empty_like(fixture.q)
lse = torch.empty(
    fixture.q.shape[:-1],
    device=device,
    dtype=torch.float32,
)

launch, grid = bench.make_launcher(
    module, variant, fixture, o, lse
)

# 前10次预热，第11次供NCU采集
for _ in range(10):
    launch()
torch.cuda.synchronize()

launch()
torch.cuda.synchronize()
