#!/usr/bin/env bash

# 由 learner 明确授权 Codex 代跑本轮 S05 correctness 与计时。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c02_s05_warp_comparison/${run_stamp}"
if ! mkdir "$run_dir"; then
  printf '无法创建新的 run 目录，拒绝覆盖：%s\n' "$run_dir" >&2
  exit 1
fi

printf '%s\n' \
  ".venv/bin/python runs/p3_c02_s05_warp_comparison/warp_comparison_experiment.py" \
  > "${run_dir}/command.txt"

nvidia-smi -q > "${run_dir}/nvidia_smi.log" 2>&1
nvidia_smi_exit_code="$?"
printf '%s\n' "$nvidia_smi_exit_code" > "${run_dir}/nvidia_smi_exit_code.txt"

.venv/bin/python \
  runs/p3_c02_s05_warp_comparison/warp_comparison_experiment.py \
  2>&1 | tee "${run_dir}/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"

printf '%s\n' "$run_exit_code" | tee "${run_dir}/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"

exit "$run_exit_code"
