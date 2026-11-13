#!/usr/bin/env bash
# P3-C04 S05：独立 Bench 与历史 Stage A 共享证据归档 Runner。
set -euo pipefail

run_dir=""
exit_code_written=0

record_exit_on_failure() {
  local status=$?
  if [[ -n "$run_dir" && "$exit_code_written" -eq 0 ]]; then
    printf '%s\n' "$status" > "$run_dir/exit_code.txt" || true
  fi
}
trap record_exit_on_failure EXIT

record_environment_warning() {
  local message="$1"
  printf 'WARNING: %s\n' "$message" | tee -a "$run_dir/evidence_warnings.txt" >&2
}

usage() {
  printf 'usage: %s {isolated|n4096_isolated|n1024_preflight|n4096_stage_a|n4096_paired} [benchmark args...]\n' "$0" >&2
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

case_name="$1"
shift
case "$case_name" in
  isolated|n4096_isolated|n1024_preflight|n4096_stage_a|n4096_paired) ;;
  *)
    usage
    exit 2
    ;;
esac

repo_root="$(git rev-parse --show-toplevel)" || exit 1
cd "$repo_root" || exit 1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c04_s05_performance/stage_a_${run_stamp}_${case_name}_XXXXXX")" || exit 1

benchmark_py="runs/p3_c04_s05_performance/benchmark_stage_a.py"
if [[ "$case_name" == "n4096_paired" ]]; then
  benchmark_py="runs/p3_c04_s05_performance/benchmark_paired.py"
elif [[ "$case_name" == "isolated" || "$case_name" == "n4096_isolated" ]]; then
  benchmark_py="runs/p3_c04_s05_performance/benchmark_isolated_suite.py"
fi
command=(
  .venv/bin/python -u
  "$benchmark_py"
  --case "$case_name"
  --output-dir "$run_dir/results"
)
if [[ "$case_name" == "n1024_preflight" ]]; then
  command+=(--preflight-only)
fi
command+=("$@")

printf '%q' "${command[0]}" > "$run_dir/command.txt"
for command_arg in "${command[@]:1}"; do
  printf ' %q' "$command_arg" >> "$run_dir/command.txt"
done
printf '\n' >> "$run_dir/command.txt"

snapshot_files=(
  runs/p3_c04_s05_performance/benchmark_stage_a.py
  runs/p3_c04_s05_performance/benchmark_paired.py
  runs/p3_c04_s05_performance/benchmark_isolated.py
  runs/p3_c04_s05_performance/benchmark_isolated_suite.py
  runs/p3_c04_s05_performance/cache_control.py
  runs/p3_c04_s05_performance/run_stage_a.sh
  runs/p3_c04_s05_performance/run_stage_a_and_push.sh
  runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py
  runs/p3_c03_selection_learner/selection_experiment.py
  runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
  src/msa_lab/reference/index_blockmax.py
  src/msa_lab/reference/selection.py
  src/msa_lab/reference/gathered_sparse.py
  src/msa_lab/reference/masked_dense.py
  src/msa_lab/contracts/support.py
)
mkdir -p "$run_dir/source_snapshot"
for source_file in "${snapshot_files[@]}"; do
  mkdir -p "$run_dir/source_snapshot/$(dirname "$source_file")"
  cp "$source_file" "$run_dir/source_snapshot/$source_file"
done
sha256sum "${snapshot_files[@]}" > "$run_dir/source_sha256.txt"

{
  printf 'git_sha=%s\n' "$(git rev-parse HEAD)"
  printf 'branch=%s\n' "$(git branch --show-current)"
  printf 'cwd=%s\n' "$repo_root"
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
  printf 'uname=%s\n' "$(uname -a)"
  printf 'wsl=%s\n' "${WSL_DISTRO_NAME:-unknown}"
  printf '\n[git status]\n'
  git status --short --branch
  printf '\n[python packages]\n'
  .venv/bin/python - <<'PY'
import sys
import torch
import triton
print(f"python={sys.version}")
print(f"torch={torch.__version__}")
print(f"triton={triton.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
PY
  printf '\n[nvidia-smi before]\n'
  if ! nvidia-smi; then
    record_environment_warning "nvidia-smi before snapshot failed; environment evidence is partial"
  fi
  printf '\n[nvidia-smi query before]\n'
  if ! nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,driver_version --format=csv; then
    record_environment_warning "nvidia-smi query before failed; environment evidence is partial"
  fi
} > "$run_dir/environment_before.txt" 2>&1

printf 'RUN_DIR=%s\n' "$run_dir"
set +e
"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
pipeline_status=("${PIPESTATUS[@]}")
run_status=${pipeline_status[0]}
tee_status=${pipeline_status[1]}
set -e

if [[ "$tee_status" -ne 0 ]]; then
  record_environment_warning "tee failed with exit $tee_status; stdout/stderr evidence may be incomplete"
  if [[ "$run_status" -eq 0 ]]; then
    run_status=$tee_status
  fi
fi

printf '%s\n' "$run_status" > "$run_dir/exit_code.txt"
{
  printf '[nvidia-smi after]\n'
  if ! nvidia-smi; then
    record_environment_warning "nvidia-smi after snapshot failed; environment evidence is partial"
  fi
  printf '\n[nvidia-smi query after]\n'
  if ! nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,driver_version --format=csv; then
    record_environment_warning "nvidia-smi query after failed; environment evidence is partial"
  fi
} > "$run_dir/environment_after.txt" 2>&1
exit_code_written=1

exit "$run_status"
