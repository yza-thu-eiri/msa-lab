#!/usr/bin/env bash

# 由 learner 在完成 Kernel 后亲自执行；保留未经改写的命令、stdout/stderr 与退出码。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c02_dense_fa2_learner/${run_stamp}"
mkdir -p "$run_dir"

command=(
  .venv/bin/python
  runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py
)

printf '%s\n' ".venv/bin/python runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py" \
  > "$run_dir/command.txt"

"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"

printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"

exit "$run_exit_code"
