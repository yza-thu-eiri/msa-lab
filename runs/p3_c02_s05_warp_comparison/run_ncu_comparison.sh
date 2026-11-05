#!/usr/bin/env bash

# 由 learner 明确授权 Codex 运行本轮定向 Nsight Compute 对照。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c02_s05_warp_comparison/ncu_${run_stamp}"
if ! mkdir "$run_dir"; then
  printf '无法创建新的 NCU run 目录，拒绝覆盖：%s\n' "$run_dir" >&2
  exit 1
fi

nvidia-smi -q > "${run_dir}/nvidia_smi.log" 2>&1
nvidia_smi_exit_code="$?"
printf '%s\n' "$nvidia_smi_exit_code" > "${run_dir}/nvidia_smi_exit_code.txt"
ncu --version > "${run_dir}/ncu_version.txt" 2>&1

overall_exit_code=0
for num_warps in 4 8; do
  config_dir="${run_dir}/warps_${num_warps}"
  mkdir "$config_dir"
  report_base="${config_dir}/dense_fa2_warps_${num_warps}"

  printf '%s\n' \
    "ncu --section LaunchStats --section Occupancy --section SpeedOfLight --section SchedulerStats --section WarpStateStats --section InstructionStats --section MemoryWorkloadAnalysis --kernel-name regex:dense_fa2_forward_kernel --launch-skip 1 --launch-count 1 --export ${report_base} --force-overwrite .venv/bin/python runs/p3_c02_s05_warp_comparison/profile_target.py --num-warps ${num_warps}" \
    > "${config_dir}/command.txt"

  ncu \
    --section LaunchStats \
    --section Occupancy \
    --section SpeedOfLight \
    --section SchedulerStats \
    --section WarpStateStats \
    --section InstructionStats \
    --section MemoryWorkloadAnalysis \
    --kernel-name 'regex:dense_fa2_forward_kernel' \
    --launch-skip 1 \
    --launch-count 1 \
    --export "$report_base" \
    --force-overwrite \
    .venv/bin/python \
    runs/p3_c02_s05_warp_comparison/profile_target.py \
    --num-warps "$num_warps" \
    2>&1 | tee "${config_dir}/profile_stdout_stderr.log"
  profile_exit_code="${PIPESTATUS[0]}"
  printf '%s\n' "$profile_exit_code" > "${config_dir}/profile_exit_code.txt"

  if [[ "$profile_exit_code" -eq 0 ]]; then
    ncu --import "${report_base}.ncu-rep" --page raw --csv \
      > "${config_dir}/raw_metrics.csv" \
      2> "${config_dir}/raw_metrics_stderr.log"
    raw_export_exit_code="$?"
    ncu --import "${report_base}.ncu-rep" --page details --print-details all \
      > "${config_dir}/details.txt" \
      2> "${config_dir}/details_stderr.log"
    details_export_exit_code="$?"
  else
    raw_export_exit_code=125
    details_export_exit_code=125
    overall_exit_code="$profile_exit_code"
  fi

  printf '%s\n' "$raw_export_exit_code" > "${config_dir}/raw_export_exit_code.txt"
  printf '%s\n' "$details_export_exit_code" > "${config_dir}/details_export_exit_code.txt"
  if [[ "$raw_export_exit_code" -ne 0 || "$details_export_exit_code" -ne 0 ]]; then
    overall_exit_code=1
  fi
done

printf '%s\n' "$overall_exit_code" > "${run_dir}/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$overall_exit_code"
