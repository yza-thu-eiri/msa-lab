#!/usr/bin/env bash
# 一键运行 Stage A、保留成功/失败现场、同步并仅推送本次 run 目录。
# 默认单配置 (N,Ksel) 的独立进程测量；不自动重复、不自动扫全矩阵。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
cd "$repo_root"

branch="learn/phase3"
runs_root="runs/p3_c04_s05_performance"
case_name="isolated"
if [[ $# -gt 0 && "$1" != --* ]]; then
  case_name="$1"
  shift
fi
case "$case_name" in
  isolated|n4096_isolated|n1024_preflight|n4096_stage_a|n4096_paired) ;;
  *)
    printf 'usage: bash %s [isolated|n4096_stage_a|n4096_paired|n1024_preflight] [benchmark args...]\n' "$0" >&2
    exit 2
    ;;
esac

if [[ "$(git branch --show-current)" != "$branch" ]]; then
  echo "ERROR: 必须在 $branch 分支运行" >&2
  exit 2
fi
if [[ ! -x ".venv/bin/python" ]]; then
  echo "ERROR: 未找到 .venv/bin/python，请先检查本地实验环境" >&2
  exit 2
fi

# 必须先把要执行的版本同步、冻结，避免运行后才 pull 造成 Git SHA 与源码不同。
echo "[1/5] Fetch and fast-forward before run"
git fetch origin "refs/heads/${branch}:refs/remotes/origin/${branch}"
git merge --ff-only "refs/remotes/origin/${branch}"

# 允许用户已有的 .vscode 修改、未归档 S04 raw-run；拒绝与本次测量相关的源码脏改动。
protected_sources=(
  "$runs_root/benchmark_stage_a.py"
  "$runs_root/benchmark_paired.py"
  "$runs_root/benchmark_isolated.py"
  "$runs_root/benchmark_isolated_suite.py"
  "$runs_root/cache_control.py"
  "$runs_root/run_stage_a.sh"
  "$runs_root/run_stage_a_and_push.sh"
  runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py
  runs/p3_c03_selection_learner/selection_experiment.py
  runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
  src/msa_lab/reference/index_blockmax.py
  src/msa_lab/reference/selection.py
  src/msa_lab/reference/gathered_sparse.py
  src/msa_lab/reference/masked_dense.py
  src/msa_lab/contracts/support.py
)
if ! git diff --quiet -- "${protected_sources[@]}" \
   || ! git diff --cached --quiet -- "${protected_sources[@]}"; then
  echo "ERROR: 测量相关源码有未提交修改。先提交代码，再启动 GPU 实验。" >&2
  git status --short -- "${protected_sources[@]}" >&2
  exit 2
fi
echo "[static] Check shell and Python syntax before running GPU"
bash -n "$runs_root/run_stage_a.sh"
bash -n "$runs_root/run_stage_a_and_push.sh"
.venv/bin/python -m py_compile \
  "$runs_root/benchmark_stage_a.py" \
  "$runs_root/benchmark_paired.py" \
  "$runs_root/benchmark_isolated.py" \
  "$runs_root/benchmark_isolated_suite.py"
# CPU-only CLI plan validation; reject invalid geometry, object list and
# unapproved N8192 timing before making any CUDA context or run directory.
if [[ "$case_name" == "isolated" || "$case_name" == "n4096_isolated" ]]; then
  .venv/bin/python -u "$runs_root/benchmark_isolated_suite.py" \
    --case "$case_name" --output-dir /tmp/msa_stage_a_plan_only \
    --plan-only "$@"
fi
run_git_sha="$(git rev-parse HEAD)"
echo "EXECUTION_GIT_SHA=$run_git_sha"

# 只检测这一次新建的目录，绝不重新提交历史 raw-run。
before_list="$(mktemp)"
after_list="$(mktemp)"
cleanup() {
  rm -f -- "$before_list" "$after_list"
}
trap cleanup EXIT
find "$runs_root" -maxdepth 1 -type d -name "stage_a_*_${case_name}_*" -print | sort > "$before_list"

echo "[2/5] Run GPU experiment: $case_name"
set +e
bash "$runs_root/run_stage_a.sh" "$case_name" "$@"
run_exit=$?
set -e

find "$runs_root" -maxdepth 1 -type d -name "stage_a_*_${case_name}_*" -print | sort > "$after_list"
mapfile -t new_runs < <(comm -13 "$before_list" "$after_list")
if [[ "${#new_runs[@]}" -ne 1 ]]; then
  echo "ERROR: 预期恰好一个新 run 目录，实际 ${#new_runs[@]}；未执行任何 git add/commit。" >&2
  printf '候选目录: %s\n' "${new_runs[@]}" >&2
  exit 1
fi
run_dir="${new_runs[0]}"
printf 'execution_git_sha=%s\nrun_exit_code=%s\n' "$run_git_sha" "$run_exit" > "$run_dir/auto_archive_info.txt"
sha256sum "$runs_root/run_stage_a_and_push.sh" > "$run_dir/auto_archive_runner_sha256.txt"

# 失败运行可以缺 results/ 或 environment_after，但必须保留命令和真实退出状态。
for required in command.txt exit_code.txt source_sha256.txt stdout_stderr.log; do
  if [[ ! -f "$run_dir/$required" ]]; then
    echo "ERROR: $run_dir/$required 不存在；本地现场保留，不推送不完整证据。" >&2
    exit 1
  fi
done
recorded_exit="$(tr -d '[:space:]' < "$run_dir/exit_code.txt")"
if [[ "$recorded_exit" != "$run_exit" ]]; then
  echo "ERROR: 真实运行退出码 $run_exit 与证据退出码 $recorded_exit 不一致" >&2
  exit 1
fi
if [[ "$run_exit" -eq 0 ]]; then
  for required in results/correctness.json results/manifest.json; do
    if [[ ! -f "$run_dir/$required" ]]; then
      echo "ERROR: 成功运行缺失 $required；拒绝当作 PASS 归档。" >&2
      exit 1
    fi
  done
fi

# 只扫描新生成的日志/结果元信息。source_snapshot 都是已提交的受保护源码，
# 其中包含本脚本自身的正则字面量（如 password=），扫描会误报。
# grep 的 IO 错误不能被当作“无敏感信息”。
echo "[3/5] Verify evidence / credential scan"
scan_exit=0
grep -RIEq --binary-files=without-match --exclude-dir=source_snapshot \
  '(api[_-]?key|access[_-]?token|secret[_-]?key|authorization:|password=|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' \
  "$run_dir" || scan_exit=$?
if [[ "$scan_exit" -eq 0 ]]; then
  echo "ERROR: 本次目录疑似包含凭据；拒绝推送，请人工检查本地证据。" >&2
  exit 1
elif [[ "$scan_exit" -ne 1 ]]; then
  echo "ERROR: 凭据扫描未完成 (grep exit=$scan_exit)，拒绝推送。" >&2
  exit 1
fi

# 运行后再 pull 一次；远端有其他文档提交时仍可 FF，同步后只提交本次目录。
echo "[4/5] Fetch/fast-forward, commit only this run, push"
git fetch origin "refs/heads/${branch}:refs/remotes/origin/${branch}"
git merge --ff-only "refs/remotes/origin/${branch}"
if ! git diff --quiet -- "${protected_sources[@]}" \
   || ! git diff --cached --quiet -- "${protected_sources[@]}"; then
  echo "ERROR: 运行后测量源码出现本地未提交修改；保留 run 目录，拒绝归档。" >&2
  exit 1
fi
git add -- "$run_dir"
status_label="PASS"
if [[ "$run_exit" -ne 0 ]]; then
  status_label="FAIL_exit_${run_exit}"
fi
git commit --only -m "test(p3-c04): archive ${case_name} ${status_label} $(basename "$run_dir")" -- "$run_dir"
git push origin "$branch"

echo "[5/5] Verify remote"
git fetch origin "$branch"
local_sha="$(git rev-parse HEAD)"
remote_sha="$(git rev-parse "origin/$branch")"
if [[ "$local_sha" != "$remote_sha" ]]; then
  echo "ERROR: push 后远端 HEAD 不等于本地 HEAD；run 保留本地。" >&2
  exit 1
fi
git cat-file -e "origin/$branch:$run_dir/exit_code.txt"
printf 'RUN_DIR=%s\nRUN_STATUS=%s\nARCHIVE_COMMIT=%s\n' "$run_dir" "$status_label" "$local_sha"
exit "$run_exit"
