#!/usr/bin/env bash
# 无 Git 副作用的 B2 入口。默认/plan-only 不启动 GPU；gpu-smoke 需明确 ack。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
python="$repo_root/.venv/bin/python"

if [[ "${1:-}" == "gpu-smoke" ]]; then
  shift
  if [[ "${1:-}" != "--acknowledge-gpu-smoke" ]]; then
    echo "ERROR: gpu-smoke 需要 --acknowledge-gpu-smoke" >&2
    exit 2
  fi
  shift
  if (( $# != 0 )); then
    echo "ERROR: G1 smoke 的对象、配置、NCU basic 与范围参数已锁定，禁止附加参数" >&2
    exit 2
  fi
  for mode in compile ncu nsys; do
    extra=()
    if [[ "$mode" == "ncu" ]]; then extra=(--ncu-set basic); fi
    "$python" -u "$script_dir/probe_driver.py" \
      --object main --n 1024 --k-sel 8 --mode "$mode" \
      --execute --gate G1 --acknowledge-gpu-smoke "${extra[@]}"
  done
  exit 0
fi

if [[ "${1:-}" == "gpu-smoke-plan" ]]; then
  shift
  if (( $# != 0 )); then
    echo "ERROR: G1 smoke plan 已锁定，禁止附加参数" >&2
    exit 2
  fi
  for mode in compile ncu nsys; do
    extra=()
    if [[ "$mode" == "ncu" ]]; then extra=(--ncu-set basic); fi
    "$python" -u "$script_dir/probe_driver.py" \
      --object main --n 1024 --k-sel 8 --mode "$mode" --plan-only "${extra[@]}"
  done
  exit 0
fi

exec "$python" -u "$script_dir/probe_driver.py" "$@"
