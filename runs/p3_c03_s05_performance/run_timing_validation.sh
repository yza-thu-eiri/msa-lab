#!/usr/bin/env bash
# 为补充计时创建不覆盖的证据目录，并完整保存环境、命令和运行日志。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)" || exit 1
cd "$repo_root" || exit 1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c03_s05_performance/timing_validation_${run_stamp}"
command=(
  .venv/bin/python -u
  runs/p3_c03_s05_performance/benchmark_timing_validation.py
  --output-dir "$run_dir"
  "$@"
)

mkdir -p "$run_dir"
printf '%q' "${command[0]}" > "$run_dir/commands.txt"
for command_arg in "${command[@]:1}"; do
  printf ' %q' "$command_arg" >> "$run_dir/commands.txt"
done
printf '\n' >> "$run_dir/commands.txt"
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
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH"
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
  printf 'nsys_path=%s\n' "$(command -v nsys || true)"
  nsys --version 2>/dev/null || true
  printf '\n[nvidia-smi before]\n'
  nvidia-smi
  printf '\n[nvidia-smi query before]\n'
  nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,pstate,driver_version --format=csv
} > "$run_dir/environment.txt" 2>&1

if command -v nsys >/dev/null 2>&1; then
  printf 'nsys 可用；本 wrapper 不自动扩大采集，定向命令另行记录。\n' \
    > "$run_dir/nsys_status.txt"
else
  printf '未采集 Nsight Systems：当前环境 PATH 中没有 nsys。\n' \
    > "$run_dir/nsys_status.txt"
fi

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
