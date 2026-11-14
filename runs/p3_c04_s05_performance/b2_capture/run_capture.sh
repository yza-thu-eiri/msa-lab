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
    if [[ "$mode" == "ncu" ]]; then extra=(--ncu-profile basic); fi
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
    if [[ "$mode" == "ncu" ]]; then extra=(--ncu-profile basic); fi
    "$python" -u "$script_dir/probe_driver.py" \
      --object main --n 1024 --k-sel 8 --mode "$mode" --plan-only "${extra[@]}"
  done
  exit 0
fi

g2_args_for_task() {
  local task="$1"
  case "$task" in
    main-n8192-k8)          g2_args=(--object main --n 8192 --k-sel 8 --mode ncu --ncu-profile g2-directed) ;;
    main-n8192-k32)         g2_args=(--object main --n 8192 --k-sel 32 --mode ncu --ncu-profile g2-directed) ;;
    selection-n8192-k32)    g2_args=(--object selection --n 8192 --k-sel 32 --mode ncu --ncu-profile g2-directed) ;;
    index-n8192-k8)         g2_args=(--object index --n 8192 --k-sel 8 --mode ncu --ncu-profile g2-directed) ;;
    dense-n8192)            g2_args=(--object dense --n 8192 --k-sel 8 --mode ncu --ncu-profile g2-directed) ;;
    joint-n8192-k32-nsys)   g2_args=(--object joint --n 8192 --k-sel 32 --mode nsys) ;;
    *) echo "ERROR: 未知 G2 task: $task" >&2; return 2 ;;
  esac
}

if [[ "${1:-}" == "g2-plan" ]]; then
  shift
  if (( $# != 0 )); then
    echo "ERROR: g2-plan 不接受附加参数" >&2
    exit 2
  fi
  for task in \
    main-n8192-k8 main-n8192-k32 selection-n8192-k32 \
    index-n8192-k8 dense-n8192 joint-n8192-k32-nsys; do
    g2_args_for_task "$task"
    printf 'G2_TASK=%s\n' "$task"
    "$python" -u "$script_dir/probe_driver.py" "${g2_args[@]}" --plan-only
  done
  exit 0
fi

if [[ "${1:-}" == "g2-task" ]]; then
  shift
  task="${1:-}"
  if [[ -z "$task" ]]; then
    echo "ERROR: g2-task 需要固定 task id" >&2
    exit 2
  fi
  shift
  if [[ "${1:-}" != "--acknowledge-g2" ]]; then
    echo "ERROR: g2-task 需要 --acknowledge-g2" >&2
    exit 2
  fi
  shift
  if (( $# != 0 )); then
    echo "ERROR: G2 task 的对象、配置、sections 与范围参数已锁定，禁止附加参数" >&2
    exit 2
  fi
  g2_args_for_task "$task"
  exec "$python" -u "$script_dir/probe_driver.py" \
    "${g2_args[@]}" --execute --gate G2 --acknowledge-g2
fi

exec "$python" -u "$script_dir/probe_driver.py" "$@"
