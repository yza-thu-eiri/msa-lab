#!/usr/bin/env bash

# 由 learner 亲自执行：运行 Stage 1，并保留未经改写的终端证据。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c02_two_stage_sum_learner/${run_stamp}"
mkdir -p "$run_dir"

command=(
  .venv/bin/python
  runs/p3_c02_two_stage_sum_learner/two_stage_sum_experiment.py
)

printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"

"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"

printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"

exit "$run_exit_code"
