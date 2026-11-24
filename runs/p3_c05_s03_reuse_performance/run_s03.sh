#!/usr/bin/env bash
# 仅由 learner 本地执行；默认保存原始数据，显式 --push 时才提交本次 run。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
cd "$root"
branch="learn/phase3"
base="runs/p3_c05_s03_reuse_performance"
push=0
if [[ "${1:-}" == "--push" ]]; then
  push=1
  shift
fi
for arg in "$@"; do
  case "$arg" in
    --output-dir|--output-dir=*) echo "ERROR: output-dir 由 runner 管理" >&2; exit 2 ;;
    --plan-only) echo "ERROR: plan-only 请直接运行 benchmark_reuse.py --plan-only" >&2; exit 2 ;;
  esac
done
[[ "$(git branch --show-current)" == "$branch" ]] || { echo "ERROR: 必须在 $branch"; exit 2; }
[[ -x .venv/bin/python ]] || { echo "ERROR: 未找到 .venv/bin/python"; exit 2; }
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo "ERROR: 请显式设置 CUDA_VISIBLE_DEVICES 为单个 GPU index 或 GPU UUID"
  exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# 不自动切换分支、不 pull/merge、不改用户工作树。
git fetch origin "$branch"
sha="$(git rev-parse HEAD)"
[[ "$sha" == "$(git rev-parse "origin/$branch")" ]] || {
  echo "ERROR: 本地与远端 HEAD 不同；请人工同步后重试"; exit 2;
}
protected=(
  "$base/benchmark_reuse.py"
  "$base/run_s03.sh"
  "$base/README.md"
  runs/p3_c05_gluon_sparse_main/sparse_main_gluon_baseline.py
  runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py
  runs/p3_c05_gluon_sparse_main/sparse_main_gluon_low_reuse.py
  runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
  runs/p3_c04_s05_performance/cache_control.py
  src/msa_lab
  pyproject.toml
  uv.lock
)
if [[ -n "$(git status --porcelain -- "${protected[@]}")" ]]; then
  echo "ERROR: 实验相关源码有未提交改动，先人工处理"
  git status --short -- "${protected[@]}"
  exit 2
fi
bash -n "$base/run_s03.sh"
.venv/bin/python -m py_compile "$base/benchmark_reuse.py"
.venv/bin/python "$base/benchmark_reuse.py" --plan-only "$@"
run_dir="$(mktemp -d "$base/run_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")"
printf 'execution_git_sha=%s\nCUDA_VISIBLE_DEVICES=%s\nCUDA_DEVICE_ORDER=%s\n' \
  "$sha" "$CUDA_VISIBLE_DEVICES" "$CUDA_DEVICE_ORDER" > "$run_dir/execution.txt"
{
  printf '%q ' .venv/bin/python -u "$base/benchmark_reuse.py" --output-dir "$run_dir" "$@"
  printf '\n'
} > "$run_dir/command.txt"
git ls-files -z -- "${protected[@]}" | xargs -0 sha256sum > "$run_dir/source_sha256.txt"
{
  nvidia-smi -L
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,driver_version,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,memory.used --format=csv
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
} > "$run_dir/device_before.txt" 2>&1 || true
echo "RUN_DIR=$run_dir"
set +e
.venv/bin/python -u "$base/benchmark_reuse.py" --output-dir "$run_dir" "$@" \
  2>&1 | tee "$run_dir/stdout_stderr.log"
statuses=("${PIPESTATUS[@]}")
set -e
run_exit="${statuses[0]}"
tee_exit="${statuses[1]}"
printf '%s\n' "$run_exit" > "$run_dir/exit_code.txt"
printf 'tee_exit=%s\n' "$tee_exit" >> "$run_dir/execution.txt"
{
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,memory.used --format=csv
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
} > "$run_dir/device_after.txt" 2>&1 || true
echo "RUN_DIR=$run_dir EXIT=$run_exit TEE_EXIT=$tee_exit"
if [[ "$tee_exit" != 0 ]]; then
  echo "ERROR: 日志写入失败，保留本地目录，拒绝自动归档"; exit 1
fi
if [[ "$push" == 1 ]]; then
  if [[ "$(git rev-parse HEAD)" != "$sha" || -n "$(git status --porcelain -- "${protected[@]}")" ]]; then
    echo "ERROR: 实验期间源码版本变化，保留本地现场"; exit 1
  fi
  if ! sha256sum --check --quiet "$run_dir/source_sha256.txt"; then
    echo "ERROR: 源码 hash 已变化，保留本地现场"; exit 1
  fi
  if [[ "$run_exit" == 0 ]]; then
    for required in manifest.json correctness.json resources.json; do
      [[ -s "$run_dir/$required" ]] || { echo "ERROR: 缺少 $required"; exit 1; }
    done
    if ! grep -q 'SMOKE_PASS_PERFORMANCE_UNREVIEWED' "$run_dir/manifest.json"; then
      for required in samples.csv blocks.json paired_cycles.json; do
        [[ -s "$run_dir/$required" ]] || { echo "ERROR: 缺少 $required"; exit 1; }
      done
    fi
  fi
  scan_status=0
  grep -RIEq --binary-files=without-match \
    '(api[_-]?key|access[_-]?token|secret[_-]?key|authorization:|password=|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' \
    "$run_dir" || scan_status=$?
  if [[ "$scan_status" != 1 ]]; then
    echo "ERROR: 凭据扫描发现可疑内容或失败，人工审查后再推送"; exit 1
  fi
  git fetch origin "$branch"
  if [[ "$(git rev-parse "origin/$branch")" != "$sha" ]]; then
    echo "ERROR: 远端已前进，保留原始现场；请人工同步并单独归档"; exit 1
  fi
  git add -- "$run_dir"
  git commit --only -m "test(p3-c05): archive S03 run exit=$run_exit $(basename "$run_dir")" -- "$run_dir"
  git push origin "$branch"
  git fetch origin "$branch"
  git cat-file -e "origin/$branch:$run_dir/exit_code.txt"
  echo "ARCHIVE_COMMIT=$(git rev-parse HEAD)"
fi
exit "$run_exit"
