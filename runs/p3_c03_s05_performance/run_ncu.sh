#!/usr/bin/env bash

set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c03_s05_performance/ncu_${run_stamp}_XXXXXX")"
nvidia-smi -q > "${run_dir}/nvidia_smi.log" 2>&1
ncu --version > "${run_dir}/ncu_version.txt" 2>&1
{
  git status --short --branch
  git rev-parse HEAD
  .venv/bin/python -c 'import sys,torch,triton; print(sys.version); print(torch.__version__); print(triton.__version__); print(torch.version.cuda)'
} > "${run_dir}/environment.txt" 2>&1
cp runs/p3_c03_s05_performance/profile_target.py "${run_dir}/profile_target.py.snapshot"
cp runs/p3_c03_s05_performance/benchmark.py "${run_dir}/benchmark.py.snapshot"
cp runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py "${run_dir}/index_blockmax_experiment.py.snapshot"
cp runs/p3_c03_selection_learner/selection_experiment.py "${run_dir}/selection_experiment.py.snapshot"

overall_exit_code=0
for config in index_bk64 index_bk128 selection_w4 selection_w8; do
  config_dir="${run_dir}/${config}"
  mkdir "$config_dir"
  case "$config" in
    index_bk64) kernel=index; block_k=64; selection_warps=4; kernel_regex='regex:^index_blockmax_kernel$' ;;
    index_bk128) kernel=index; block_k=128; selection_warps=4; kernel_regex='regex:^index_blockmax_kernel$' ;;
    selection_w4) kernel=selection; block_k=128; selection_warps=4; kernel_regex='regex:^selection_kernel$' ;;
    selection_w8) kernel=selection; block_k=128; selection_warps=8; kernel_regex='regex:^selection_kernel$' ;;
  esac
  report_base="${config_dir}/${config}"
  printf '%s\n' \
    "ncu --section LaunchStats --section Occupancy --section SpeedOfLight --section SchedulerStats --section WarpStateStats --section InstructionStats --section MemoryWorkloadAnalysis --kernel-name ${kernel_regex} --launch-skip 1 --launch-count 1 --export ${report_base} --force-overwrite .venv/bin/python runs/p3_c03_s05_performance/profile_target.py --kernel ${kernel} --block-k ${block_k} --selection-warps ${selection_warps}" \
    > "${config_dir}/command.txt"

  PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  ncu \
    --section LaunchStats \
    --section Occupancy \
    --section SpeedOfLight \
    --section SchedulerStats \
    --section WarpStateStats \
    --section InstructionStats \
    --section MemoryWorkloadAnalysis \
    --kernel-name "$kernel_regex" \
    --launch-skip 1 \
    --launch-count 1 \
    --export "$report_base" \
    --force-overwrite \
    .venv/bin/python runs/p3_c03_s05_performance/profile_target.py \
      --kernel "$kernel" --block-k "$block_k" --selection-warps "$selection_warps" \
    2>&1 | tee "${config_dir}/profile_stdout_stderr.log"
  profile_exit_code="${PIPESTATUS[0]}"
  printf '%s\n' "$profile_exit_code" > "${config_dir}/profile_exit_code.txt"

  if [[ "$profile_exit_code" -eq 0 ]]; then
    ncu --import "${report_base}.ncu-rep" --page raw --csv \
      > "${config_dir}/raw_metrics.csv" 2> "${config_dir}/raw_metrics_stderr.log"
    raw_exit_code="$?"
    ncu --import "${report_base}.ncu-rep" --page details --print-details all \
      > "${config_dir}/details.txt" 2> "${config_dir}/details_stderr.log"
    details_exit_code="$?"
  else
    raw_exit_code=125
    details_exit_code=125
  fi
  printf '%s\n' "$raw_exit_code" > "${config_dir}/raw_export_exit_code.txt"
  printf '%s\n' "$details_exit_code" > "${config_dir}/details_export_exit_code.txt"
  if [[ "$profile_exit_code" -ne 0 || "$raw_exit_code" -ne 0 || "$details_exit_code" -ne 0 ]]; then
    overall_exit_code=1
  fi
done

printf '%s\n' "$overall_exit_code" > "${run_dir}/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$overall_exit_code"
