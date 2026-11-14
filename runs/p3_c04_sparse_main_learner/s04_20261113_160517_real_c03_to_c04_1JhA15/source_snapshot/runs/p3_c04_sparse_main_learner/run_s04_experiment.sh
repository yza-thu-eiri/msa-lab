#!/usr/bin/env bash

# 由 learner 亲自执行；每次只运行一个 S04 Case 并保存不可覆盖的 raw evidence。
set -u -o pipefail

if [[ "$#" -ne 1 ]]; then
  printf 'usage: %s {real_c03_to_c04|full_support_to_dense}\n' "$0" >&2
  exit 2
fi

case_name="$1"
case "$case_name" in
  real_c03_to_c04|full_support_to_dense) ;;
  *)
    printf 'unknown S04 case: %s\n' "$case_name" >&2
    exit 2
    ;;
esac

repo_root="$(git rev-parse --show-toplevel)" || exit 1
cd "$repo_root" || exit 1

export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="$(mktemp -d "runs/p3_c04_sparse_main_learner/s04_${run_stamp}_${case_name}_XXXXXX")" || exit 1
command=(
  .venv/bin/python -u
  runs/p3_c04_sparse_main_learner/s04_integration_experiment.py
  --case "$case_name"
)

printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
{
  git rev-parse HEAD
  git branch --show-current
  git status --short --branch
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
  .venv/bin/python -c 'import sys, torch, triton, msa_lab; print(sys.version); print("torch", torch.__version__, "triton", triton.__version__, "cuda_runtime", torch.version.cuda); print("msa_lab", msa_lab.__file__)'
} > "$run_dir/environment.txt" 2>&1

snapshot_root="$run_dir/source_snapshot"
source_files=(
  runs/p3_c04_sparse_main_learner/s04_integration_experiment.py
  runs/p3_c04_sparse_main_learner/run_s04_experiment.sh
  runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
  runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py
  runs/p3_c03_selection_learner/selection_experiment.py
  src/msa_lab/contracts/support.py
  src/msa_lab/reference/selection.py
  src/msa_lab/reference/gathered_sparse.py
  src/msa_lab/reference/masked_dense.py
)
for source_file in "${source_files[@]}"; do
  destination="$snapshot_root/$source_file"
  mkdir -p "$(dirname "$destination")"
  cp "$source_file" "$destination"
done
sha256sum "${source_files[@]}" > "$run_dir/source_sha256.txt"
nvidia-smi > "$run_dir/nvidia_smi.log" 2>&1

"${command[@]}" 2>&1 | tee "$run_dir/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"
printf '%s\n' "$run_exit_code" | tee "$run_dir/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"
exit "$run_exit_code"
