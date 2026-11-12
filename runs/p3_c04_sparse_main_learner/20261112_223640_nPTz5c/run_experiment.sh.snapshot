#!/usr/bin/env bash

# 由 learner 完成 Kernel 后亲自执行；默认 --case n34，可选 --case n256。
# 每次运行保留原始命令、环境、源码、输出和退出码。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)" || exit 1
cd "$repo_root" || exit 1

export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c04_sparse_main_learner/${run_stamp}_XXXXXX")" || exit 1
command=(.venv/bin/python -u runs/p3_c04_sparse_main_learner/sparse_main_experiment.py "$@")

printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
{
  git rev-parse HEAD
  git branch --show-current
  git status --short --branch
  printf 'PYTHONPATH=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$PYTHONPATH" "$CUDA_VISIBLE_DEVICES"
  .venv/bin/python -c 'import sys, torch, triton, msa_lab; print(sys.version); print("torch", torch.__version__, "triton", triton.__version__, "cuda_runtime", torch.version.cuda); print("msa_lab", msa_lab.__file__)'
} > "$run_dir/environment.txt" 2>&1

cp runs/p3_c04_sparse_main_learner/sparse_main_experiment.py \
  "$run_dir/sparse_main_experiment.py.snapshot"
cp runs/p3_c04_sparse_main_learner/run_experiment.sh \
  "$run_dir/run_experiment.sh.snapshot"
nvidia-smi > "$run_dir/nvidia_smi.log" 2>&1

"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"
printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$run_exit_code"
