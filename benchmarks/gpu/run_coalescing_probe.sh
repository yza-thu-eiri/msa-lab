#!/usr/bin/env bash
set -euo pipefail

# 每次运行创建独立目录；可用环境变量缩小问题规模，但默认值对应正式实验。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
python_bin=${PYTHON_BIN:-"$repo_root/.venv/bin/python"}
tiles=${TILES:-32768}
warmup=${WARMUP:-10}
samples=${SAMPLES:-30}
output_root=${OUTPUT_ROOT:-"$repo_root/runs/p3_c01_coalescing"}
run_id=$(date +%Y%m%d_%H%M%S)_$$
run_dir="$output_root/$run_id"
probe="$repo_root/benchmarks/gpu/coalescing_probe.py"

mkdir -p "$run_dir"
ln -sfn "$run_id" "$output_root/latest"

status_file="$run_dir/status.txt"
printf 'state=RUNNING\nstarted_at=%s\n' "$(date --iso-8601=seconds)" > "$status_file"

finish() {
    exit_code=$?
    trap - EXIT
    printf 'state=%s\nexit_code=%s\nfinished_at=%s\n' \
        "$([ "$exit_code" -eq 0 ] && printf COMPLETE || printf FAILED)" \
        "$exit_code" \
        "$(date --iso-8601=seconds)" > "$status_file"
    printf 'raw_run_dir=%s\n' "$run_dir"
    exit "$exit_code"
}
trap finish EXIT

cd "$repo_root"

metrics='l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum'

event_cmd=(
    "$python_bin" "$probe"
    --tiles "$tiles" --warmup "$warmup" --samples "$samples"
)

make_ncu_command() {
    local mode=$1
    local kernel="load_${mode}"
    ncu_command=(
        ncu
        --target-processes application-only
        --kernel-name-base function
        --kernel-name "regex:^${kernel}$"
        --launch-count 1
        --cache-control all
        --metrics "$metrics"
        "$python_bin" "$probe"
        --mode "$mode" --tiles "$tiles" --warmup 0 --samples 1
    )
}

{
    printf '#!/usr/bin/env bash\n'
    printf '# 展开后的真实命令；从仓库根目录执行。\n'
    printf '%q ' "${event_cmd[@]}"
    printf '\n'
    for mode in contiguous stride32; do
        make_ncu_command "$mode"
        printf '%q ' "${ncu_command[@]}"
        printf '\n'
    done
} > "$run_dir/commands.sh"

{
    printf 'captured_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'repo_root=%s\n' "$repo_root"
    printf 'git_branch=%s\n' "$(git branch --show-current)"
    printf 'git_commit=%s\n' "$(git rev-parse HEAD)"
    printf 'git_status_begin\n'
    git status --short
    printf 'git_status_end\n'
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader
    ncu --version
    "$python_bin" -c 'import cuda.bindings, torch; print("cuda.bindings", cuda.bindings.__version__); print("torch", torch.__version__); print("torch CUDA runtime", torch.version.cuda)'
} 2>&1 | tee "$run_dir/environment.log"

printf 'RUN event timing -> %s\n' "$run_dir/event.log"
"${event_cmd[@]}" 2>&1 | tee "$run_dir/event.log"

for mode in contiguous stride32; do
    make_ncu_command "$mode"
    log_file="$run_dir/ncu_${mode}.log"
    printf 'RUN ncu %s -> %s\n' "$mode" "$log_file"
    "${ncu_command[@]}" 2>&1 | tee "$log_file"
done
