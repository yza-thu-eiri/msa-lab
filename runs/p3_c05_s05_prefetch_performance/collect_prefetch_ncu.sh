#!/usr/bin/env bash
# 机械采集：固定既有合法输入与 Cubin；不分析、不修改 Kernel。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
branch=learn/phase3
base=runs/p3_c05_s05_prefetch_performance
reference="$base/run_20261129T065506Z_yOJSDxqK"
push=0
if [[ "${1:-}" == --push ]]; then push=1; shift; fi
remaining=0
if [[ "${1:-}" == --remaining ]]; then remaining=1; shift; fi
[[ "$#" == 0 ]] || { echo "ERROR: usage [--push] [--remaining]"; exit 2; }
expected=15
if [[ "$remaining" == 1 ]]; then expected=4; fi
pwd; git branch --show-current; git status --short --branch; git worktree list
[[ -d .git && "$(git branch --show-current)" == "$branch" ]] || { echo "ERROR: checkout/branch"; exit 2; }
[[ -z "$(git status --porcelain)" ]] || { echo "ERROR: dirty checkout"; exit 2; }
[[ -x .venv/bin/python && -s "$reference/summary.csv" ]] || { echo "ERROR: missing environment/reference"; exit 2; }
command -v ncu >/dev/null
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo "ERROR: select one GPU"; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
git fetch origin "$branch"
sha="$(git rev-parse HEAD)"
[[ "$sha" == "$(git rev-parse "origin/$branch")" ]] || { echo "ERROR: sync first"; exit 2; }
run="$(mktemp -d "$base/ncu_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")"
printf '%s\n' "$sha" > "$run/git_head.txt"
printf '%s\n' "$reference" > "$run/reference.txt"
git ls-files -z -- "$base/benchmark_prefetch.py" "$base/collect_prefetch_ncu.sh" "$reference" runs/p3_c05_s03_reuse_performance/benchmark_reuse.py runs/p3_c05_gluon_sparse_main runs/p3_c04_sparse_main_learner/sparse_main_experiment.py src/msa_lab pyproject.toml uv.lock | xargs -0 sha256sum > "$run/source_sha256.txt"
cat > "$run/profile_one.py" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "runs/p3_c05_s05_prefetch_performance"))
from benchmark_prefetch import fixture_for, make_launcher, tensor_digest
import torch
import triton
from check_prefetch_pair import VARIANTS

case, variant, reference = sys.argv[1:4]
reference = Path(reference)
assert triton.__version__ == "3.6.0"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability() == (8, 6)
assert "A4000" in torch.cuda.get_device_name()
torch.backends.cuda.matmul.allow_tf32 = False
module = VARIANTS[variant]
c04 = VARIANTS["high"]._c04_module()
fixture, hist = fixture_for(c04, case, torch)
m = json.loads((reference / case / "manifest.json").read_text())
r = json.loads((reference / case / "resources.json").read_text())[variant]
assert m["status"] == "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
assert hist == m["count_histogram"]
hashes = {n: tensor_digest(getattr(fixture, n)) for n in
          ("q", "k", "v", "block_ids", "valid_count")}
assert hashes == m["input_sha256"], "input identity mismatch"
assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == r["source_sha256"]
print(json.dumps(dict(case=case, variant=variant, input_sha256=hashes, count_histogram=hist)), flush=True)
with torch.no_grad():
    o = torch.empty_like(fixture.q)
    lse = torch.empty(fixture.q.shape[:-1], device=fixture.q.device, dtype=torch.float32)
    launch, grid = make_launcher(module, variant, fixture, o, lse)
    assert list(grid) == r["grid"]
    compiled = launch()
    torch.cuda.synchronize()
    digest = hashlib.sha256(compiled.asm["cubin"]).hexdigest()
    assert digest == r["cubin_sha256"], "Cubin identity mismatch"
    assert int(compiled.n_regs) == r["registers_per_thread"]
    assert int(compiled.n_spills) == r["spills"]
    assert int(compiled.metadata.shared) == r["shared_bytes"]
    print(json.dumps(dict(cubin_sha256=digest, reference_match=True)), flush=True)
    for _ in range(9):
        launch()
    torch.cuda.synchronize()
    o.fill_(float("nan")); lse.fill_(float("nan"))
    # 仅第11次匹配的 kernel 由 NCU 采集。
    compiled = launch()
    torch.cuda.synchronize()
    assert hashlib.sha256(compiled.asm["cubin"]).hexdigest() == digest
    assert bool(torch.isfinite(o).all()) and bool(torch.isfinite(lse).all())
    print("profile_target_completed=True", flush=True)
PY
sections=(SpeedOfLight SpeedOfLight_RooflineChart ComputeWorkloadAnalysis InstructionStats SchedulerStats WarpStateStats MemoryWorkloadAnalysis MemoryWorkloadAnalysis_Chart MemoryWorkloadAnalysis_Tables LaunchStats Occupancy SourceCounters)
printf '%s\n' "${sections[@]}" > "$run/selected_sections.txt"
device_snapshot() {
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,driver_version,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,pstate,memory.used --format=csv
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
}
device_snapshot > "$run/device_before.txt" 2>&1 || true
echo "RUN_DIR=$run"
set +e
(
 set -e
 bash -n "$base/collect_prefetch_ncu.sh"
 # CPU 语法预检，不在 run 中生成 pycache。
 .venv/bin/python - "$run/profile_one.py" <<'PY'
import ast, pathlib, sys
ast.parse(pathlib.Path(sys.argv[1]).read_text())
PY
 ncu --version > "$run/ncu_version.txt"
 ncu --list-sections > "$run/ncu_sections.txt"
 section_args=()
 for section in "${sections[@]}"; do
   grep -Eq "^[[:space:]]*${section}[[:space:]]" "$run/ncu_sections.txt"
   section_args+=(--section "$section")
 done
 for case in n256_c1 n256_c2 n256_c8 n4096_c2 n4096_c8; do
   for variant in high k_only kv; do
     if [[ "$remaining" == 1 ]]; then
       case "$case:$variant" in
         n4096_c2:kv|n4096_c8:*) ;;
         *) continue ;;
       esac
     fi
     stem="$run/${case}_${variant}"
     device_snapshot > "${stem}_device_before.txt" 2>&1 || true
     cmd=(ncu --kernel-name-base function --kernel-name 'regex:sparse_main_gluon_kernel' --launch-skip 10 --launch-count 1 --replay-mode kernel --clock-control none --cache-control all --import-source yes "${section_args[@]}" --export "$stem" .venv/bin/python -u "$run/profile_one.py" "$case" "$variant" "$reference")
     printf '%q ' "${cmd[@]}" > "${stem}_command.txt"; printf '\n' >> "${stem}_command.txt"
     echo "COLLECT $case $variant"
     # 保存每个目标的原始日志与失败状态；首个失败停止。
     rc=0
     "${cmd[@]}" > "${stem}.log" 2>&1 || rc=$?
     printf '%s\n' "$rc" > "${stem}_exit_code.txt"
     cat "${stem}.log"
     [[ "$rc" == 0 ]]
     grep -q 'profile_target_completed=True' "${stem}.log"
     test -s "${stem}.ncu-rep"
     ncu --import "${stem}.ncu-rep" --page raw --csv > "${stem}_raw.csv" 2> "${stem}_raw.stderr"
     ncu --import "${stem}.ncu-rep" --page source --print-source sass > "${stem}_sass.txt" 2> "${stem}_sass.stderr"
     test -s "${stem}_raw.csv"
     test -s "${stem}_sass.txt"
     device_snapshot > "${stem}_device_after.txt" 2>&1 || true
   done
 done
 [[ "$(find "$run" -maxdepth 1 -name '*.ncu-rep' | wc -l)" == "$expected" ]]
 echo "COLLECTION_COMPLETE=$expected"
) 2>&1 | tee "$run/stdout_stderr.log"
statuses=("${PIPESTATUS[@]}")
set -e
rc="${statuses[0]}"; tee_rc="${statuses[1]}"
printf '%s\n' "$rc" > "$run/exit_code.txt"
printf '%s\n' "$tee_rc" > "$run/tee_exit_code.txt"
device_snapshot > "$run/device_after.txt" 2>&1 || true
echo "RUN_DIR=$run EXIT=$rc"
[[ "$tee_rc" == 0 ]] || { echo "ERROR: log write failed"; exit 1; }
if [[ "$push" == 1 ]]; then
 [[ "$(git branch --show-current)" == "$branch" && "$(git rev-parse HEAD)" == "$sha" ]]
 sha256sum --check --quiet "$run/source_sha256.txt"
 git diff --cached --quiet
 scan=0
 grep -RIEq --binary-files=without-match '(api[_-]?key|access[_-]?token|secret[_-]?key|authorization:|password=|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' "$run" || scan=$?
 [[ "$scan" == 1 ]] || { echo "ERROR: review credential scan"; exit 1; }
 git fetch origin "$branch"
 [[ "$(git rev-parse "origin/$branch")" == "$sha" ]] || { echo "ERROR: remote advanced; keep local run"; exit 1; }
 git add -- "$run"
 git commit --only -m "test(p3-c05): archive prefetch NCU exit=$rc $(basename "$run")" -- "$run"
 git push origin "$branch"
 git fetch origin "$branch"
 git cat-file -e "origin/$branch:$run/exit_code.txt"
 git diff --exit-code HEAD "origin/$branch" -- "$run"
 echo "ARCHIVE_COMMIT=$(git rev-parse HEAD)"
 echo "REMOTE_RUN_VERIFIED=$run"
fi
exit "$rc"
