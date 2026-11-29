#!/usr/bin/env bash
# Learner 本地执行。--push 仅提交本次原始 run（成功或失败），不修改核心源码。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
cd "$root"
branch=learn/phase3
base=runs/p3_c05_s05_prefetch_performance
push=0
if [[ "${1:-}" == --push ]]; then push=1; shift; fi
for arg in "$@"; do
  case "$arg" in --out-dir|--out-dir=*|--plan-only) echo "ERROR: 参数由 runner 管理: $arg"; exit 2;; esac
done
pwd
git rev-parse --show-toplevel
git branch --show-current
git status --short --branch
git worktree list
[[ -d .git ]] || { echo "ERROR: 非原始 checkout；停止"; exit 2; }
[[ "$(git branch --show-current)" == "$branch" ]] || { echo "ERROR: 必须在 $branch"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "ERROR: 工作树不干净，先人工处理"; exit 2; }
[[ -x .venv/bin/python ]] || { echo "ERROR: 缺少 .venv/bin/python"; exit 2; }
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo "ERROR: 指定单个 GPU index/UUID"; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
git fetch origin "$branch"
sha="$(git rev-parse HEAD)"
[[ "$sha" == "$(git rev-parse "origin/$branch")" ]] || { echo "ERROR: 本地/远端不一致"; exit 2; }
protected=(
 "$base/benchmark_prefetch.py" "$base/run_prefetch.sh"
 runs/p3_c05_s03_reuse_performance/benchmark_reuse.py
 runs/p3_c05_gluon_sparse_main/check_prefetch_pair.py
 runs/p3_c05_gluon_sparse_main/sweep_prefetch_resources.py
 runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py
 runs/p3_c05_gluon_sparse_main/sparse_main_gluon_k_prefetch.py
 runs/p3_c05_gluon_sparse_main/sparse_main_gluon_kv_prefetch.py
 runs/p3_c04_sparse_main_learner/sparse_main_experiment.py
 runs/p3_c04_s05_performance/cache_control.py src/msa_lab pyproject.toml uv.lock
)
run_dir="$(mktemp -d "$base/run_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")"
printf 'execution_git_sha=%s\nCUDA_VISIBLE_DEVICES=%s\nCUDA_DEVICE_ORDER=%s\n' "$sha" "$CUDA_VISIBLE_DEVICES" "$CUDA_DEVICE_ORDER" > "$run_dir/execution.txt"
printf '%q ' .venv/bin/python -u "$base/benchmark_prefetch.py" --out-dir "$run_dir" "$@" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
git ls-files -z -- "${protected[@]}" | xargs -0 sha256sum > "$run_dir/source_sha256.txt"
{
 nvidia-smi -L
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,driver_version,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,memory.used --format=csv
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
} > "$run_dir/device_before.txt" 2>&1 || true
echo "RUN_DIR=$run_dir"
# 严格顺序；首个错误即停止，保存日志/exit code。
set +e
(
 set -e
 bash -n "$base/run_prefetch.sh"
 .venv/bin/python -m py_compile "$base/benchmark_prefetch.py"
 .venv/bin/python "$base/benchmark_prefetch.py" --plan-only "$@"
 .venv/bin/python -u "$base/benchmark_prefetch.py" --out-dir "$run_dir" "$@"
) 2>&1 | tee "$run_dir/stdout_stderr.log"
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
[[ "$tee_exit" == 0 ]] || { echo "ERROR: 日志写入失败；保留本地现场"; exit 1; }
if [[ "$push" == 1 ]]; then
 [[ "$(git branch --show-current)" == "$branch" && "$(git rev-parse HEAD)" == "$sha" ]] || { echo "ERROR: 实验期间分支/版本变化"; exit 1; }
 [[ -z "$(git status --porcelain -- "${protected[@]}")" ]] || { echo "ERROR: 实验源码变化；停止归档"; exit 1; }
 sha256sum --check --quiet "$run_dir/source_sha256.txt" || { echo "ERROR: 源码 hash 变化；停止归档"; exit 1; }
 git diff --cached --quiet || { echo "ERROR: 存在其他 staged 内容；停止归档"; exit 1; }
 if [[ "$run_exit" == 0 ]]; then
  # 核验每个被执行的 case 完整性；成功仅表示采集成功，未作性能判断。
  .venv/bin/python - "$run_dir" <<'PY'
import csv, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
m = json.loads((root/"manifest.json").read_text())
assert m["status"] == "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
cases = m["args"]["cases"]
with (root/"summary.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(cases)*3
assert {(r["case"],r["variant"]) for r in rows} == {(c,v) for c in cases for v in ("high","k_only","kv")}
for case in cases:
    p = root/case
    for name in ("manifest.json","resources.json","correctness.json","samples.csv","blocks.json","cycles.json"):
        assert (p/name).stat().st_size > 0, (case,name)
    assert json.loads((p/"manifest.json").read_text())["status"] == "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
    with (p/"samples.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == 18*m["args"]["samples"], case
PY
 fi
 scan_status=0
 grep -RIEq --binary-files=without-match '(api[_-]?key|access[_-]?token|secret[_-]?key|authorization:|password=|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' "$run_dir" || scan_status=$?
 [[ "$scan_status" == 1 ]] || { echo "ERROR: 凭据扫描异常；先人工审查"; exit 1; }
 git fetch origin "$branch"
 [[ "$(git rev-parse "origin/$branch")" == "$sha" ]] || { echo "ERROR: 远端已前进；保留本地现场，禁止覆盖"; exit 1; }
 git add -- "$run_dir"
 git commit --only -m "test(p3-c05): archive prefetch timing exit=$run_exit $(basename "$run_dir")" -- "$run_dir"
 git push origin "$branch"
 git fetch origin "$branch"
 git cat-file -e "origin/$branch:$run_dir/exit_code.txt"
 git diff --exit-code HEAD "origin/$branch" -- "$run_dir"
 echo "ARCHIVE_COMMIT=$(git rev-parse HEAD)"
 echo "REMOTE_RUN_VERIFIED=$run_dir"
fi
exit "$run_exit"
