#!/usr/bin/env bash

# 由 learner 完成 Kernel 后亲自执行；每次创建新目录，保留未经改写的原始输出。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c03_index_blockmax_learner/${run_stamp}"
mkdir -p "$run_dir"

command=(
  .venv/bin/python
  runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py
  "$@"
)

printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"

{
  printf 'torch='
  .venv/bin/python -c 'import torch; print(torch.__version__)'
  printf 'triton='
  .venv/bin/python -c 'import triton; print(triton.__version__)'
} > "$run_dir/environment.txt"
nvidia-smi > "$run_dir/nvidia_smi.log" 2>&1

"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"

printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"

exit "$run_exit_code"
