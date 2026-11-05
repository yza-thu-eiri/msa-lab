#!/usr/bin/env bash

# 由 learner 亲自执行；强制重新编译固定 4-Warp baseline，保存完整原始产物。
set -u -o pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

run_stamp="$(date +%Y%m%d_%H%M%S)"
run_dir="runs/p3_c02_s05_compile_evidence/${run_stamp}"
artifact_dir="${run_dir}/artifacts"
if ! mkdir "$run_dir"; then
  printf '无法创建新的 run 目录，拒绝覆盖：%s\n' "$run_dir" >&2
  exit 1
fi

printf '%s\n' \
  "TRITON_ALWAYS_COMPILE=1 TRITON_DUMP_PTXAS_LOG=1 .venv/bin/python runs/p3_c02_s05_compile_evidence/collect_compile_evidence.py --output-dir ${artifact_dir}" \
  > "${run_dir}/command.txt"

nvidia-smi -q > "${run_dir}/nvidia_smi.log" 2>&1
nvidia_smi_exit_code="$?"
printf '%s\n' "$nvidia_smi_exit_code" > "${run_dir}/nvidia_smi_exit_code.txt"

env \
  TRITON_ALWAYS_COMPILE=1 \
  TRITON_DUMP_PTXAS_LOG=1 \
  .venv/bin/python \
  runs/p3_c02_s05_compile_evidence/collect_compile_evidence.py \
  --output-dir "$artifact_dir" \
  2>&1 | tee "${run_dir}/stdout_stderr.log"
run_exit_code="${PIPESTATUS[0]}"

printf '%s\n' "$run_exit_code" | tee "${run_dir}/exit_code.txt"
printf 'run_dir=%s\n' "$run_dir"

exit "$run_exit_code"
