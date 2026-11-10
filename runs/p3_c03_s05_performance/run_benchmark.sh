#!/usr/bin/env bash

set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c03_s05_performance/${run_stamp}_XXXXXX")"
result_json="${run_dir}/benchmark_results.json"

printf '%s\n' \
  ".venv/bin/python -u runs/p3_c03_s05_performance/benchmark.py --case all --event-samples 50 --host-samples 30 --output-json ${result_json}" \
  > "${run_dir}/command.txt"
{
  git status --short --branch
  git rev-parse HEAD
  .venv/bin/python -c 'import sys,torch,triton; print(sys.version); print(torch.__version__); print(triton.__version__); print(torch.version.cuda)'
  ncu --version
} > "${run_dir}/environment.txt" 2>&1
nvidia-smi -q > "${run_dir}/nvidia_smi.log" 2>&1
cp runs/p3_c03_s05_performance/benchmark.py "${run_dir}/benchmark.py.snapshot"
cp runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py "${run_dir}/index_blockmax_experiment.py.snapshot"
cp runs/p3_c03_selection_learner/selection_experiment.py "${run_dir}/selection_experiment.py.snapshot"

PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
.venv/bin/python -u runs/p3_c03_s05_performance/benchmark.py \
  --case all \
  --event-samples 50 \
  --host-samples 30 \
  --output-json "$result_json" \
  2>&1 | tee "${run_dir}/stdout_stderr.log"
exit_code="${PIPESTATUS[0]}"
printf '%s\n' "$exit_code" > "${run_dir}/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$exit_code"
