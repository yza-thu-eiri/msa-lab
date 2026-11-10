#!/usr/bin/env bash
# 每次运行独立留存命令、源码、环境、完整输出和退出码，不覆盖失败证据。
set -u -o pipefail
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root" || exit 1
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c03_selection_learner/${run_stamp}_XXXXXX")" || exit 1
command=(.venv/bin/python -u runs/p3_c03_selection_learner/selection_experiment.py "$@")
printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
{
  git rev-parse HEAD
  git branch --show-current
  printf 'PYTHONPATH=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$PYTHONPATH" "$CUDA_VISIBLE_DEVICES"
  .venv/bin/python -c 'import sys, torch, triton, msa_lab; print(sys.version); print("torch", torch.__version__, "triton", triton.__version__, "cuda_runtime", torch.version.cuda); print("msa_lab", msa_lab.__file__)'
} > "$run_dir/environment.txt" 2>&1
cp runs/p3_c03_selection_learner/selection_experiment.py "$run_dir/selection_experiment.py.snapshot"
cp runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py "$run_dir/index_blockmax_experiment.py.snapshot"
nvidia-smi > "$run_dir/nvidia_smi.log" 2>&1
"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"
printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$run_exit_code"
