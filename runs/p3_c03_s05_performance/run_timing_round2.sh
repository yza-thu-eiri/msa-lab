#!/usr/bin/env bash
# Round 2：保存命令、源码、环境、完整输出和退出码，不覆盖已有 run。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)" || exit 1
cd "$repo_root" || exit 1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c03_s05_performance/timing_round2_${run_stamp}"
command=(
  .venv/bin/python -u
  runs/p3_c03_s05_performance/benchmark_timing_round2.py
  --output-dir "$run_dir"
  "$@"
)

mkdir -p "$run_dir"
printf '%q' "${command[0]}" > "$run_dir/commands.txt"
for command_arg in "${command[@]:1}"; do
  printf ' %q' "$command_arg" >> "$run_dir/commands.txt"
done
printf '\n' >> "$run_dir/commands.txt"

cp runs/p3_c03_s05_performance/benchmark_timing_round2.py \
  "$run_dir/benchmark_timing_round2.py.snapshot"
cp runs/p3_c03_s05_performance/benchmark_timing_validation.py \
  "$run_dir/benchmark_timing_validation.py.snapshot"
cp runs/p3_c03_s05_performance/benchmark.py \
  "$run_dir/benchmark.py.snapshot"
cp runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py \
  "$run_dir/index_blockmax_experiment.py.snapshot"
cp runs/p3_c03_selection_learner/selection_experiment.py \
  "$run_dir/selection_experiment.py.snapshot"

{
  printf 'git_sha=%s\n' "$(git rev-parse HEAD)"
  printf 'branch=%s\n' "$(git branch --show-current)"
  printf '\n[git status]\n'
  git status --short
  printf '\nPYTHONPATH=%s\n' "$PYTHONPATH"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
  printf 'uname=%s\n' "$(uname -a)"
  printf 'wsl=%s\n' "${WSL_DISTRO_NAME:-unknown}"
  .venv/bin/python - <<'PY'
import sys, torch, triton
print(f"python={sys.version}")
print(f"torch={torch.__version__}")
print(f"triton={triton.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"device={torch.cuda.get_device_name(0)}")
print(f"capability={torch.cuda.get_device_capability(0)}")
print(f"memory_bytes={torch.cuda.get_device_properties(0).total_memory}")
PY
  printf '\n[nvidia-smi before]\n'
  nvidia-smi
  printf '\n[nvidia-smi query before]\n'
  nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,pstate,driver_version --format=csv
} > "$run_dir/environment.txt" 2>&1

printf 'RUN_DIR=%s\n' "$run_dir"
set +e
"${command[@]}" 2>&1 | tee "$run_dir/run.log"
run_status=${PIPESTATUS[0]}
set -e

printf '%s\n' "$run_status" > "$run_dir/exit_code.txt"
{
  printf '\n[nvidia-smi after]\n'
  nvidia-smi
  printf '\n[nvidia-smi query after]\n'
  nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,pstate,driver_version --format=csv
} >> "$run_dir/environment.txt" 2>&1

exit "$run_status"
